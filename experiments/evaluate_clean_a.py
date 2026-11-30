"""Evaluate the existing Teacher-A-only cleanA adapter once on the fixed test set.

This wrapper never trains or selects models and delegates inference and scoring
to the unchanged evaluator used by the original improvement experiment.
"""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from experiments.improve_student import MODEL, REVISION, digest, evaluate, fixed_json, sha
from protocol import CONFIG, DATA, chat_prompt, read_json, read_split, save_json, user_prompt

CLEAN_A_SHA256 = "d38f9403bf2a75013baac30a29ec345bdff9d2e51d14d430dfd5974742a9e01b"


def verify_adapter(adapter):
    """Reject another candidate or changed training artifacts before inference."""
    weight = adapter / "adapter_model.safetensors"
    if sha(weight) != CLEAN_A_SHA256:
        raise ValueError("Expected the published Teacher-A-only cleanA adapter")
    config = read_json(adapter / "adapter_config.json")
    expected = {"base_model_name_or_path": MODEL, "revision": REVISION,
                "r": 8, "lora_alpha": 16, "peft_type": "LORA"}
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError("Adapter configuration differs from the trained cleanA model")
    receipt_path = adapter.parent.parent / "training_complete.json"
    receipt = read_json(receipt_path)
    if len(receipt) != 15:
        raise ValueError("Expected the complete 15-file cleanA training receipt")
    for relative, expected_sha in receipt.items():
        target = (adapter.parent / relative).resolve()
        if not target.is_relative_to(adapter.parent) or sha(target) != expected_sha:
            raise ValueError(f"Changed training artifact: {relative}")
    return {"weight_sha256": CLEAN_A_SHA256,
            "config_sha256": sha(adapter / "adapter_config.json"),
            "training_receipt_sha256": sha(receipt_path), "receipt_files_verified": 15}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path,
                        default=REPO / "results/improvement123/cleanA/training/adapter")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=REPO / "runs/cleanA123-test")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--verify-only", action="store_true",
                        help="Verify the exact saved adapter and receipt without inference or reading test")
    args = parser.parse_args()
    if args.threads <= 0:
        parser.error("--threads must be positive")
    args.adapter, args.data, args.output = args.adapter.resolve(), args.data.resolve(), args.output.resolve()
    frozen = REPO / "results/improvement123"
    source_run = args.adapter.parent.parent
    if (args.output.is_relative_to(frozen) or frozen.is_relative_to(args.output)
            or args.output.is_relative_to(source_run) or source_run.is_relative_to(args.output)):
        parser.error("Use a separate output directory outside the existing experiment")
    adapter_identity = verify_adapter(args.adapter)
    if args.verify_only:
        print(f"Verified cleanA: {adapter_identity}")
        return

    import torch
    from filelock import FileLock
    from transformers import AutoTokenizer, set_seed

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
    manifest = {
        "purpose": "Fixed Teacher-A-only cleanA test evaluation requested after the mixed-teacher experiment",
        "model": MODEL, "revision": REVISION, "candidate": "cleanA", "seed": 123,
        "adapter": adapter_identity, "training_performed": False, "candidate_selection_performed": False,
        "mixed_teacher_evaluation_performed": False, "test_previously_used": True,
        "test_source": CONFIG["data"]["test"],
        "generation": {"max_new_tokens": 192, "batch_size": 8, "do_sample": False},
        "script_sha256": sha(__file__), "evaluator_sha256": sha(REPO / "experiments/improve_student.py"),
        "protocol_sha256": sha(REPO / "protocol.py"),
        "device": args.device, "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "threads": args.threads, "python": sys.version,
        "versions": {p: version(p) for p in ("torch", "transformers", "peft", "accelerate", "huggingface-hub", "safetensors")},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / "run.lock"), timeout=0):
        fixed_json(args.output / "run_manifest.json", manifest)
        run_hash = digest(manifest)
        save_json(args.output / "status.json", {"phase": "test", "model": "cleanA",
                                                "utc": datetime.now(timezone.utc).isoformat()})
        sources = read_split(args.data, "test", "full")
        measured = evaluate(args, "cleanA", "test", sources, args.adapter, tokenizer, run_hash)
        # Persist the summary also when the shared evaluator reused verified predictions.
        save_json(args.output / "evaluation/test/cleanA.metrics.json", measured)
        save_json(args.output / "metrics.json", {"model": "cleanA", "teacher": "A",
                  "test": measured, "run_manifest_sha256": run_hash,
                  "training_performed": False, "test_previously_used": True})
        save_json(args.output / "status.json", {"phase": "completed", "model": "cleanA",
                  "utc": datetime.now(timezone.utc).isoformat(), "test": measured})
        print(measured)


if __name__ == "__main__":
    main()
