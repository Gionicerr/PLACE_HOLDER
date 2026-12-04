"""Audit the published cleanA artifacts offline; no training or model generation.

Run from the repository root with the usual project dependencies installed:
    python experiments/audit_clean_a.py --output /path/outside/results/A123-clean.json
Optional --remote-tree accepts a GitHub recursive-tree JSON snapshot for byte
comparison. This checks saved evidence, not a new inference run or report NA.
"""
import argparse
import hashlib
import json
import math
import re
import struct
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from jinja2 import Environment
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from protocol import CONFIG, DATA, chat_prompt, score, user_prompt
from train import encode_example

PACKAGE = ROOT / "results/A123-clean"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
WEIGHT_SHA = "d38f9403bf2a75013baac30a29ec345bdff9d2e51d14d430dfd5974742a9e01b"
NUMBER = r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)"
FINAL = re.compile(r"####[ \t]+(" + NUMBER + r")")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    # Unicode U+2028 may occur inside a JSON string; only physical newlines
    # delimit JSONL records, unlike str.splitlines().
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def blob_sha(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def canonical_sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def independent_score(text, reference):
    lines = text.strip().splitlines()
    if not lines or any(line.lstrip().startswith("####") for line in lines[:-1]):
        return None, False
    found = FINAL.fullmatch(lines[-1].strip())
    if not found:
        return None, False
    answer = Decimal(found[1].replace(",", ""))
    return format(answer, "f"), answer == Decimal(reference.replace(",", ""))


def check_predictions(path, sources):
    records = rows(path)
    require(len(records) == len(sources), f"Prediction count: {path}")
    require(len({r['prompt_id'] for r in records}) == len(records), "Duplicate prediction ID")
    correct = valid = 0
    for row, source in zip(records, sources):
        require(row["prompt_id"] == source["id"], "Prediction ID/order")
        require(row["prompt"] == user_prompt(source["question"]), "Prediction prompt")
        require(row["reference_answer"] == source["reference_answer"], "Prediction reference")
        value, ok = independent_score(row["response"], source["reference_answer"])
        require((value, ok) == score(row["response"], source["reference_answer"]), "Scorer disagreement")
        require((value, ok) == (row["extracted_answer"], row["is_correct"]), "Saved score differs")
        correct += ok
        valid += value is not None
    n = len(records)
    return {"n": n, "correct": correct, "accuracy": correct/n,
            "invalid": n-valid, "invalid_format_rate": (n-valid)/n}, records


class SavedTokenizer:
    """Use the saved Rust tokenizer and Jinja template without loading a model."""
    def __init__(self, adapter):
        self.tokenizer = Tokenizer.from_file(str(adapter / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.template = Environment().from_string((adapter / "chat_template.jinja").read_text(encoding="utf-8"))

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        require(not tokenize, "Only text rendering is used by this audit")
        return self.template.render(messages=messages, add_generation_prompt=add_generation_prompt)

    def __call__(self, text, add_special_tokens=False, max_length=None, truncation=False, return_offsets_mapping=False):
        encoded = self.tokenizer.encode(text, add_special_tokens=add_special_tokens)
        limit = max_length if truncation else None
        result = {"input_ids": encoded.ids[:limit], "attention_mask": encoded.attention_mask[:limit]}
        if return_offsets_mapping:
            result["offset_mapping"] = encoded.offsets[:limit]
        return result


def check_weights(adapter):
    path = adapter / "adapter_model.safetensors"
    require(sha(path) == WEIGHT_SHA, "Unexpected adapter weights")
    content = path.read_bytes()
    header_size = struct.unpack("<Q", content[:8])[0]
    header = json.loads(content[8:8+header_size])
    tensors = {name: item for name, item in header.items() if name != "__metadata__"}
    require(len(tensors) == 336, "Tensor count")
    spans, params, names = [], 0, set()
    # Qwen2.5-0.5B: 24 layers, hidden 896, KV projection 128, MLP 4864.
    shapes = {"self_attn.q_proj": (896, 896), "self_attn.k_proj": (896, 128),
              "self_attn.v_proj": (896, 128), "self_attn.o_proj": (896, 896),
              "mlp.gate_proj": (896, 4864), "mlp.up_proj": (896, 4864),
              "mlp.down_proj": (4864, 896)}
    for layer in range(24):
        for module, (dim_in, dim_out) in shapes.items():
            for kind, expected in [("A", [8, dim_in]), ("B", [dim_out, 8])]:
                name = f"base_model.model.model.layers.{layer}.{module}.lora_{kind}.weight"
                names.add(name)
                require(name in tensors, f"Missing tensor {name}")
                info = tensors[name]
                require(info["shape"] == expected and info["dtype"] == "F32", f"Tensor shape/dtype {name}")
                begin, end = info["data_offsets"]
                count = math.prod(expected)
                require(end-begin == count*4, "Tensor byte count")
                values = np.frombuffer(content, dtype="<f4", count=count, offset=8+header_size+begin)
                require(np.isfinite(values).all(), f"Nonfinite tensor {name}")
                require(np.any(values != 0), f"All-zero tensor {name}")
                spans.append((begin, end))
                params += count
    require(names == set(tensors), "Unexpected adapter tensors")
    spans.sort()
    require(spans[0][0] == 0 and all(a[1] == b[0] for a, b in zip(spans, spans[1:])), "Tensor gaps/overlaps")
    require(spans[-1][1] == len(content)-8-header_size, "Unaccounted tensor bytes")
    return {"sha256": WEIGHT_SHA, "bytes": len(content), "tensors": len(tensors),
            "parameters": params, "all_finite": True, "all_tensors_nonzero": True,
            "shapes_and_data_offsets_valid": True}


def audit(remote_path):
    manifest = read(PACKAGE / "artifacts_manifest.json")
    actual_paths = {p.relative_to(PACKAGE).as_posix() for p in PACKAGE.rglob("*") if p.is_file()}
    expected_paths = {e["path"] for e in manifest["files"]} | {"artifacts_manifest.json"}
    require(actual_paths == expected_paths, "Published package file set differs")
    require(len(manifest["files"]) == manifest["files_count"], "Manifest file count")
    for entry in manifest["files"]:
        path = PACKAGE / entry["path"]
        require(path.stat().st_size == entry["bytes"] and sha(path) == entry["sha256"], f"Manifest SHA: {entry['path']}")
        require(blob_sha(path.read_bytes()) == entry["git_blob_sha1"], f"Manifest Git SHA: {entry['path']}")
    require(sum(e["bytes"] for e in manifest["files"]) == manifest["bytes"], "Manifest byte total")
    receipt = read(PACKAGE / "training_complete.json")
    require(len(receipt) == 15, "Training receipt count")
    for name, expected in receipt.items():
        require(sha(PACKAGE / "training" / name) == expected, f"Training receipt: {name}")

    sources = {}
    with ZipFile(DATA) as archive:
        require(archive.testzip() is None, "Dataset archive CRC")
        for split, expected in CONFIG["data"].items():
            data = archive.read(split + ".jsonl")
            require(hashlib.sha256(data).hexdigest() == expected["sha256"], f"Split SHA {split}")
            sources[split] = [json.loads(line) for line in data.splitlines()]
            require(len(sources[split]) == expected["count"], f"Split count {split}")
    all_sources = [r for split in sources.values() for r in split]
    require(len({r["id"] for r in all_sources}) == len(all_sources), "Overlapping split IDs")
    require(len({" ".join(r["question"].lower().split()) for r in all_sources}) == len(all_sources), "Exact normalized question overlap")

    adapter = PACKAGE / "training/adapter"
    tokenizer = SavedTokenizer(adapter)
    for source in all_sources:
        require(tokenizer.apply_chat_template([{"role":"user", "content":user_prompt(source["question"])}], add_generation_prompt=True) == chat_prompt(source["question"]), "Chat template differs from protocol")
    raw = rows(ROOT / "data/teachers/full/teacher_A.jsonl")
    require(len(raw) == len(sources["train"]), "Teacher population")
    selected = []
    for row, source in zip(raw, sources["train"]):
        require(row["prompt_id"] == source["id"] and row["teacher_id"] == "A", "Teacher ID/order")
        require(row["prompt"] == user_prompt(source["question"]) and row["question"] == source["question"], "Teacher prompt/question")
        require(row["reference_answer"] == source["reference_answer"], "Teacher reference")
        if row["finish_reason"] == "stop" and independent_score(row["response"], source["reference_answer"])[1]:
            selected.append({"prompt_id":source["id"], "prompt":row["prompt"], "response":row["response"],
                             "source_teacher":"A", "reference_answer":source["reference_answer"],
                             "response_tokens_student":len(tokenizer(row["response"])["input_ids"])})
    require(len(selected) == 355 and selected == rows(PACKAGE / "train.jsonl"), "Exact A-only filtered training reconstruction")
    validation = [{"prompt_id":r["id"], "prompt":user_prompt(r["question"]), "response":"#### " + r["reference_answer"]} for r in sources["validation"]]
    require(validation == rows(PACKAGE / "validation.jsonl"), "Validation training targets")
    lengths, label_counts = [], []
    for row in selected + validation:
        prefix = tokenizer.apply_chat_template([{"role":"user", "content":row["prompt"]}], add_generation_prompt=True)
        full = tokenizer.apply_chat_template([{"role":"user", "content":row["prompt"]}, {"role":"assistant", "content":row["response"]}])
        encoded = tokenizer.tokenizer.encode(full, add_special_tokens=False)
        lengths.append(len(encoded.ids))
        result = encode_example(tokenizer, row["prompt"], row["response"], 512)
        require(len(encoded.ids) <= 512 and result["input_ids"] == encoded.ids, "Truncated sequence")
        active = [i for i, label in enumerate(result["labels"]) if label != -100]
        require(active and all(encoded.offsets[i][0] >= len(prefix) for i in active), "Prompt leaked into training loss")
        require(any(encoded.ids[i] == tokenizer.tokenizer.token_to_id("<|im_end|>") for i in active), "Missing assistant end-of-turn target")
        label_counts.append(len(active))

    config = read(PACKAGE / "training/run_config.json")
    expected = {"model":MODEL, "revision":REVISION, "resolved_checkpoint_revision":REVISION,
                "seed":123, "epochs":3, "learning_rate":0.0001, "max_length":512,
                "batch_size":2, "gradient_accumulation_steps":8, "lora_rank":8, "lora_alpha":16,
                "world_size":1, "gpu":"Tesla T4", "bf16":False}
    require(all(config.get(k) == v for k,v in expected.items()), "Training configuration")
    adapter_config = read(adapter / "adapter_config.json")
    require(all(adapter_config.get(k) == v for k,v in {"base_model_name_or_path":MODEL,"revision":REVISION,"r":8,"lora_alpha":16,"lora_dropout":0.0,"peft_type":"LORA","bias":"none"}.items()), "Adapter config")
    state = read(PACKAGE / "training/trainer_state.json")
    require(state["global_step"] == state["max_steps"] == 69 and state["epoch"] == 3, "Training completion")
    loss_logs = [r for r in state["log_history"] if "loss" in r]
    require([r["step"] for r in loss_logs] == list(range(1,70)), "Missing optimizer step logs")
    require(all(math.isfinite(v) for r in state["log_history"] for v in r.values() if isinstance(v,(int,float))), "Nonfinite logged metrics")
    training = read(PACKAGE / "training/run_results.json")
    require(training == read(PACKAGE / "training/all_results.json"), "Training result file disagreement")
    require(training["train_samples"] == 355 and training["validation_samples"] == 150, "Training sizes")
    weights = check_weights(adapter)

    measured = {}
    run = read(PACKAGE / "run_manifest.json")
    for key,name in [("script_sha256","experiments/evaluate_clean_a.py"),("evaluator_sha256","experiments/improve_student.py"),("protocol_sha256","protocol.py")]:
        require(sha(ROOT/name) == run[key], f"Evaluation source identity {name}")
    require(run["adapter"]["weight_sha256"] == WEIGHT_SHA, "Evaluation adapter identity")
    for split in ("validation","test"):
        prefix = PACKAGE / "evaluation" / split
        metric, _ = check_predictions(prefix / "cleanA.predictions.jsonl", sources[split])
        require(metric == read(prefix / "cleanA.metrics.json"), "Saved aggregate metrics")
        identity = read(prefix / "cleanA.identity.json")
        require(identity["adapter_sha256"] == WEIGHT_SHA and identity["source_sha256"] == CONFIG["data"][split]["sha256"], "Prediction identity")
        require(identity["max_new_tokens"] == 192 and identity["batch_size"] == 8 and identity["do_sample"] is False, "Decoding protocol")
        if split == "test":
            require(identity["run_manifest_sha256"] == canonical_sha(run), "Test manifest chain")
        measured[split] = metric
    require(measured["test"] == read(PACKAGE / "metrics.json")["test"] == read(PACKAGE / "status.json")["test"], "Final summary disagreement")
    original, old_rows = check_predictions(ROOT / "results/A123/full/student.predictions.jsonl", sources["test"])
    _, new_rows = check_predictions(PACKAGE / "evaluation/test/cleanA.predictions.jsonl", sources["test"])
    transitions = Counter((old["is_correct"], new["is_correct"]) for old,new in zip(old_rows,new_rows))

    github = None
    if remote_path:
        tree = read(remote_path)
        require(not tree["truncated"], "Incomplete GitHub tree")
        remote = {e["path"]:e for e in tree["tree"] if e["type"] == "blob"}
        tracked = subprocess.check_output(["git","ls-files","-z"], cwd=ROOT).decode().split("\0")
        tracked = [p for p in tracked if p]
        issues = []
        for path in tracked:
            if path not in remote or blob_sha((ROOT/path).read_bytes()) != remote[path]["sha"]:
                issues.append(path)
        package_issues = ["results/A123-clean/" + p for p in actual_paths if "results/A123-clean/"+p not in remote or blob_sha((PACKAGE/p).read_bytes()) != remote["results/A123-clean/"+p]["sha"]]
        github = {"observed_commit":tree["sha"],"tracked_files_checked":len(tracked),"github_blob_count":len(remote),
                  "local_vs_remote_differences":issues,"github_only_paths":sorted(set(remote)-set(tracked)),
                  "cleanA_package_files":len(actual_paths),"cleanA_differences":package_issues}
        require(not issues and not package_issues, "Local and GitHub artifact bytes differ")

    return {"audit_result":"PASS", "audited_utc":datetime.now(timezone.utc).isoformat(),
            "audit_script_sha256":sha(Path(__file__)),
            "audit_environment":{"python":sys.version,"packages":{p:version(p) for p in ("numpy","tokenizers","Jinja2")}},
            "scope":"Offline integrity, tensor, training-data and saved-prediction audit; no model generation or retraining",
            "artifact_manifest_files_verified":len(actual_paths),"training_receipt_files_verified":len(receipt),
            "splits":{"counts":{k:len(v) for k,v in sources.items()},"sha256_verified":True,"IDs_and_exact_normalized_questions_disjoint":True},
            "training_data":{"examples":355,"teacher_counts":{"A":355},"exact_reconstruction":True,"all_responses_unchanged":True,
                             "filter":"Teacher A; finish_reason=stop; strict final number matches TRAIN reference", "TRAIN_reference_used_for_filtering":True},
            "tokenization":{"chat_prompts_checked":len(all_sources),"training_and_validation_sequences":len(lengths),"longest_tokens":max(lengths),
                            "truncated_sequences":0,"assistant_only_loss_mask_verified":True,"assistant_end_token_supervised":True,"minimum_target_tokens":min(label_counts)},
            "training":{"configuration":expected,"steps":69,"logged_steps":len(loss_logs),"train_time_seconds":training["train_time_seconds"],
                        "peak_allocated_bytes":training["peak_cuda_memory_allocated_bytes"]},
            "weights":weights,"recomputed":measured,"original_A123_test":original,
            "paired_strict_correctness":{"both_correct":transitions[(True,True)],"newly_correct":transitions[(False,True)],
                                         "regressed":transitions[(True,False)],"both_not_correct":transitions[(False,False)]},
            "github":github,
            "report_eligibility":{"same_training_protocol_as_original_A123":False,"can_replace_original_without_changing_design":False,
                                  "appropriate_scope":"Separate A-only improvement experiment; alternatively explicitly change the research design for all comparison groups"},
            "limitations":["No fresh forward pass or generated answers in this audit.","Report NA and LLM adjudications were not reproduced; their code and labels were not supplied.",
                           "Correct final TRAIN numbers do not certify every intermediate reasoning step.","The test split was previously used; this is not a new holdout.",
                           "cleanA changes dataset filtering/size, epochs and learning rate together; their separate causal effects are not established."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--remote-tree", type=Path)
    args = parser.parse_args()
    require(not args.output.resolve().is_relative_to(PACKAGE.resolve()), "Keep the original artifact package unchanged")
    report = audit(args.remote_tree)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps({"audit":report["audit_result"],"train":355,"test":report["recomputed"]["test"],"github":report["github"]},ensure_ascii=True))


if __name__ == "__main__":
    main()
