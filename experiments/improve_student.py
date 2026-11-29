"""Separate, validation-selected Student experiment on verified TRAIN responses.

Uses the unchanged team trainer and strict evaluator. Test is opened only after
selection.json is committed. This is not a replacement for the original A123.
"""
import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from protocol import (CONFIG, DATA, chat_prompt, read_json, read_jsonl, read_split,
                      save_json, save_jsonl, score, user_prompt)

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
PLAN = {"model": MODEL, "revision": REVISION, "seed": 123, "epochs": 3,
        "learning_rate": 0.0001, "rank": 8, "alpha": 16,
        "micro_batch_size": 2, "gradient_accumulation_steps": 8,
        "generation_max_new_tokens": 192, "eval_batch_size": 8,
        "selection_rule": "maximum validation correct; minimum invalid; fixed model order"}
ORDER = ("baseline", "originalA123", "cleanA", "verifiedMix")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def fixed_json(path, data):
    """Never silently reuse cached work after its inputs or policy changed."""
    if path.exists() and read_json(path) != data:
        raise ValueError(f"Existing manifest differs: {path}; use a new output folder")
    if not path.exists():
        save_json(path, data)


def build_candidates(sources, teacher_rows, response_length):
    """Check original TRAIN identities and recompute correctness, ignoring flags."""
    by_teacher = {}
    source_ids = {s["id"] for s in sources}
    if len(source_ids) != len(sources):
        raise ValueError("Duplicate source IDs")
    for teacher in "ABC":
        rows = teacher_rows[teacher]
        index = {r["prompt_id"]: r for r in rows}
        if len(index) != len(rows) or set(index) != source_ids:
            raise ValueError(f"Teacher {teacher} does not match TRAIN IDs")
        by_teacher[teacher] = index
    selected = {"cleanA": [], "verifiedMix": []}
    audit = {t: {"strict_correct_complete": 0, "excluded_length": 0,
                 "excluded_wrong_or_invalid": 0} for t in "ABC"}
    for source in sources:
        choices = []
        for teacher in "ABC":
            row = by_teacher[teacher][source["id"]]
            if (row["question"] != source["question"] or
                row["reference_answer"] != source["reference_answer"] or
                row["prompt"] != user_prompt(source["question"]) or
                row["teacher_id"] != teacher):
                raise ValueError(f"Teacher/source mismatch: {teacher}/{source['id']}")
            if row["finish_reason"] != "stop":
                audit[teacher]["excluded_length"] += 1
                continue
            if not score(row["response"], source["reference_answer"])[1]:
                audit[teacher]["excluded_wrong_or_invalid"] += 1
                continue
            audit[teacher]["strict_correct_complete"] += 1
            candidate = {"prompt_id": source["id"], "prompt": row["prompt"],
                         "response": row["response"], "source_teacher": teacher,
                         "reference_answer": source["reference_answer"],
                         "response_tokens_student": response_length(row["response"])}
            choices.append(candidate)
            if teacher == "A":
                selected["cleanA"].append(candidate)
        if choices:
            selected["verifiedMix"].append(min(
                choices, key=lambda r: (r["response_tokens_student"], r["source_teacher"])))
    if any(not rows for rows in selected.values()):
        raise ValueError("No eligible training examples")
    return selected, audit


def complete_length(tokenizer, row):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": row["prompt"]},
         {"role": "assistant", "content": row["response"]}],
        tokenize=False, add_generation_prompt=False)
    return len(tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"])


def required_max_length(tokenizer, rows):
    # Include the assistant end-of-turn token. No right-truncated targets.
    longest = max(complete_length(tokenizer, row) for row in rows)
    if longest > 2048:
        raise ValueError(f"Unexpectedly long complete example: {longest}")
    return max(512, ((longest + 63) // 64) * 64), longest


def summary(rows):
    n = len(rows)
    correct = sum(r["is_correct"] for r in rows)
    invalid = sum(r["extracted_answer"] is None for r in rows)
    return {"n": n, "correct": correct, "accuracy": correct/n,
            "invalid": invalid, "invalid_format_rate": invalid/n}


def choose(validation_metrics):
    if not validation_metrics or any(m["n"] <= 0 for m in validation_metrics.values()):
        raise ValueError("Empty validation results")
    if len({m["n"] for m in validation_metrics.values()}) != 1:
        raise ValueError("Validation populations differ")
    return min(validation_metrics, key=lambda name: (
        -validation_metrics[name]["correct"], validation_metrics[name]["invalid"], ORDER.index(name)))


def prepare(args, tokenizer):
    train = read_split(args.data, "train", "full")
    validation = read_split(args.data, "validation", "full")
    raw = {t: read_jsonl(args.teachers / f"teacher_{t}.jsonl") for t in "ABC"}
    candidates, audit = build_candidates(train, raw, lambda text: len(
        tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]))
    val_rows = [{"prompt_id": r["id"], "prompt": user_prompt(r["question"]),
                 "response": "#### " + r["reference_answer"]} for r in validation]
    limits = {name: required_max_length(tokenizer, [*rows, *val_rows])
              for name, rows in candidates.items()}
    manifest = {"plan": PLAN, "script_sha256": sha(__file__), "trainer_sha256": sha(REPO / "train.py"),
                "protocol_sha256": sha(REPO / "protocol.py"), "source_splits": CONFIG["data"],
                "raw_sha256": {t: sha(args.teachers / f"teacher_{t}.jsonl") for t in "ABC"},
                "candidate_sha256": {name: digest(rows) for name, rows in candidates.items()},
                "sft_file_sha256": {name: hashlib.sha256("".join(
                    json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows
                ).encode("utf-8")).hexdigest() for name, rows in candidates.items()},
                "max_length": {name: length for name, (length, _) in limits.items()},
                "longest_complete_sequence": {name: length for name, (_, length) in limits.items()},
                "training_samples": {name: len(rows) for name, rows in candidates.items()},
                "train_reference_used_for_filtering": True,
                "test_used_for_training_or_selection": False,
                "audit": audit}
    fixed_json(args.output / "input_manifest.json", manifest)
    for name, rows in candidates.items():
        path = args.output / name / "train.jsonl"
        if path.exists() and read_jsonl(path) != rows:
            raise ValueError(f"Training cache differs: {path}")
        if not path.exists():
            save_jsonl(path, rows)
    save_jsonl(args.output / "validation.jsonl", val_rows)
    print(json.dumps({"phase": "prepared", "samples": manifest["training_samples"],
                      "max_length": manifest["max_length"], "audit": audit}), flush=True)
    return manifest, validation


def artifact_hashes(folder):
    return {p.relative_to(folder).as_posix(): sha(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def train_candidate(args, name, manifest):
    dest = args.output / name
    trained = dest / "training"
    receipt = dest / "training_complete.json"
    if trained.exists():
        if not receipt.exists() or read_json(receipt) != artifact_hashes(trained):
            raise ValueError(f"Incomplete or changed training artifacts: {trained}")
        return trained / "adapter"
    with TemporaryDirectory(prefix="training-", dir=dest) as scratch:
        work = Path(scratch) / "result"
        command = [sys.executable, "-u", str(REPO / "train.py"),
                   "--train-file", str(dest / "train.jsonl"),
                   "--validation-file", str(args.output / "validation.jsonl"),
                   "--output-dir", str(work), "--model", MODEL, "--revision", REVISION,
                   "--seed", "123", "--epochs", "3", "--learning-rate", "0.0001",
                   "--lora-rank", "8", "--lora-alpha", "16", "--batch-size", "2",
                   "--gradient-accumulation-steps", "8", "--max-length", str(manifest["max_length"][name])]
        env = {**os.environ, "OMP_NUM_THREADS": str(args.threads), "MKL_NUM_THREADS": str(args.threads)}
        if args.device == "cpu":
            command.append("--cpu")
        with (dest / "training.log").open("a", encoding="utf-8") as log:
            log.write("\n" + json.dumps({"started_utc": datetime.now(timezone.utc).isoformat(), "command": command}) + "\n")
            log.flush()
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        for file in ("adapter/adapter_model.safetensors", "adapter/adapter_config.json",
                     "trainer_state.json", "run_results.json", "run_config.json"):
            if not (work / file).is_file():
                raise FileNotFoundError(file)
        work.rename(trained)
        save_json(receipt, artifact_hashes(trained))
    return trained / "adapter"


def evaluate(args, name, split, sources, adapter, tokenizer, run_hash):
    import torch
    from transformers import AutoModelForCausalLM, GenerationConfig
    from peft import PeftModel

    dest = args.output / "evaluation" / split
    path = dest / f"{name}.predictions.jsonl"
    identity = {"run_manifest_sha256": run_hash, "model": name,
                "adapter_sha256": sha(adapter / "adapter_model.safetensors") if adapter else None,
                "split": split, "source_sha256": CONFIG["data"][split]["sha256"],
                "max_new_tokens": 192, "batch_size": 8, "do_sample": False}
    fixed_json(dest / f"{name}.identity.json", identity)
    if path.exists():
        rows = read_jsonl(path)
        if len(rows) != len(sources):
            raise ValueError(f"Incomplete predictions: {path}")
        for row, source in zip(rows, sources):
            if (row["prompt_id"] != source["id"] or row["reference_answer"] != source["reference_answer"]
                or row["prompt"] != user_prompt(source["question"]) or
                score(row["response"], source["reference_answer"]) != (row["extracted_answer"], row["is_correct"])):
                raise ValueError(f"Changed cached prediction: {path}")
        return summary(rows)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, use_safetensors=True).to(args.device)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    tokenizer.padding_side = "left"
    generation = GenerationConfig(do_sample=False, max_new_tokens=192,
                                  pad_token_id=tokenizer.pad_token_id,
                                  eos_token_id=model.generation_config.eos_token_id)
    rows = []
    try:
        with torch.inference_mode():
            for start in range(0, len(sources), 8):
                batch = sources[start:start+8]
                inputs = tokenizer([chat_prompt(r["question"]) for r in batch], padding=True,
                                   add_special_tokens=False, return_tensors="pt").to(args.device)
                generated = model.generate(**inputs, generation_config=generation)[:, inputs.input_ids.shape[1]:]
                responses = tokenizer.batch_decode(generated, skip_special_tokens=True)
                for source, response in zip(batch, responses):
                    response = response.strip()
                    extracted, correct = score(response, source["reference_answer"])
                    rows.append({"prompt_id": source["id"], "prompt": user_prompt(source["question"]),
                                 "reference_answer": source["reference_answer"], "response": response,
                                 "extracted_answer": extracted, "is_correct": correct})
                print(f"{split}/{name} {len(rows)}/{len(sources)}", flush=True)
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    save_jsonl(path, rows)
    measured = summary(rows)
    save_json(dest / f"{name}.metrics.json", measured)
    print(json.dumps({"split": split, "model": name, **measured}), flush=True)
    return measured


def run(args):
    import torch
    from transformers import AutoTokenizer, set_seed

    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    set_seed(123)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.apply_chat_template([{"role": "user", "content": user_prompt("check")}],
            tokenize=False, add_generation_prompt=True) != chat_prompt("check"):
        raise ValueError("Tokenizer chat template differs from team protocol")
    manifest, validation = prepare(args, tokenizer)
    if args.stage == "prepare":
        return
    original = args.original_adapter.resolve() if args.original_adapter else None
    run_manifest = {"input_manifest_sha256": digest(manifest), "device": args.device,
                    "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
                    "threads": args.threads, "python": sys.version,
                    "versions": {p: version(p) for p in ("torch", "transformers", "peft", "accelerate", "huggingface-hub", "safetensors")},
                    "original_adapter_sha256": sha(original / "adapter_model.safetensors") if original else None}
    fixed_json(args.output / "run_manifest.json", run_manifest)
    run_hash = digest(run_manifest)
    def status(phase, **extra):
        save_json(args.output / "status.json", {"phase": phase, "utc": datetime.now(timezone.utc).isoformat(), **extra})
        print(json.dumps({"phase": phase, **extra}), flush=True)
    adapters = {"baseline": None}
    if original:
        adapters["originalA123"] = original
    for name in ("cleanA", "verifiedMix"):
        status("training", model=name)
        adapters[name] = train_candidate(args, name, manifest)
    validation_metrics = {}
    for name, adapter in adapters.items():
        status("validation", model=name)
        validation_metrics[name] = evaluate(args, name, "validation", validation, adapter, tokenizer, run_hash)
    selected = choose(validation_metrics)
    selection = {"selected_model": selected, "selected_adapter": str(adapters[selected]) if adapters[selected] else None,
                 "rule": PLAN["selection_rule"], "validation": validation_metrics,
                 "input_manifest_sha256": digest(manifest), "run_manifest_sha256": run_hash,
                 "test_used_for_selection": False}
    # This durable record precedes the first read of the test split.
    fixed_json(args.output / "selection.json", selection)
    status("test", selected_model=selected)
    test = read_split(args.data, "test", "full")
    baseline = evaluate(args, "baseline", "test", test, None, tokenizer, run_hash)
    student = baseline if selected == "baseline" else evaluate(
        args, selected, "test", test, adapters[selected], tokenizer, run_hash)
    metrics = {"selected_model": selected, "validation": validation_metrics,
               "baseline": baseline, "student": student,
               "delta_pp": 100*(student["accuracy"]-baseline["accuracy"]),
               "original_A123_test_accuracy_for_context_only": 0.235,
               "test_not_used_for_selection": True}
    save_json(args.output / "metrics.json", metrics)
    status("completed", selected_model=selected, student=student)
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--teachers", type=Path, default=REPO / "data/teachers/full")
    parser.add_argument("--output", type=Path, default=REPO / "runs/improvement123")
    parser.add_argument("--original-adapter", type=Path)
    parser.add_argument("--stage", choices=("prepare", "run"), default="run")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads <= 0:
        parser.error("--threads must be positive")
    args.data, args.teachers, args.output = args.data.resolve(), args.teachers.resolve(), args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    from filelock import FileLock
    with FileLock(str(args.output / "run.lock"), timeout=0):
        run(args)


if __name__ == "__main__":
    main()
