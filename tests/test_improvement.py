import unittest
from argparse import Namespace
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from experiments.improve_student import build_candidates, choose, required_max_length, train_candidate
from protocol import user_prompt


def fixture():
    sources = [{"id": "train_0", "question": "Two plus two?", "reference_answer": "4"},
               {"id": "train_1", "question": "Three plus three?", "reference_answer": "6"}]
    rows = {t: [{"prompt_id": s["id"], "question": s["question"],
                 "prompt": user_prompt(s["question"]), "reference_answer": s["reference_answer"],
                 "teacher_id": t, "response": "Work.\n#### " + s["reference_answer"],
                 "finish_reason": "stop", "is_correct": True} for s in sources] for t in "ABC"}
    return sources, rows


class ImprovementTests(unittest.TestCase):
    def test_trainer_subprocess_artifact_receipt_and_resume(self):
        def fake_trainer(command, **kwargs):
            self.assertTrue(kwargs["check"])
            output = Path(command[command.index("--output-dir") + 1])
            for relative in ("adapter/adapter_model.safetensors", "adapter/adapter_config.json",
                             "trainer_state.json", "run_results.json", "run_config.json"):
                file = output / relative
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text("fixture", encoding="utf-8")

        with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            output = Path(tmp)
            (output / "cleanA").mkdir()
            args = Namespace(output=output, device="cpu", threads=2)
            manifest = {"max_length": {"cleanA": 640}}
            with patch("experiments.improve_student.subprocess.run", side_effect=fake_trainer) as runner:
                adapter = train_candidate(args, "cleanA", manifest)
                self.assertTrue((adapter / "adapter_model.safetensors").exists())
                self.assertTrue((output / "cleanA/training_complete.json").exists())
                self.assertIn("--cpu", runner.call_args.args[0])
                self.assertEqual(train_candidate(args, "cleanA", manifest), adapter)
                runner.assert_called_once()
                (adapter / "adapter_model.safetensors").write_text("changed", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "changed training artifacts"):
                    train_candidate(args, "cleanA", manifest)

    def test_recompute_correctness_and_drop_truncated_targets(self):
        sources, rows = fixture()
        rows["A"][0]["response"] = "Wrong arithmetic.\n#### 5"
        rows["B"][0]["response"] = "#### 4 apples"
        rows["C"][0]["finish_reason"] = "length"
        selected, _ = build_candidates(sources, rows, len)
        self.assertEqual([r["prompt_id"] for r in selected["verifiedMix"]], ["train_1"])
        self.assertEqual([r["prompt_id"] for r in selected["cleanA"]], ["train_1"])

    def test_shortest_complete_response_and_source_provenance(self):
        sources, rows = fixture()
        rows["A"][0]["response"] = "A long calculation.\n#### 4"
        rows["C"][0]["response"] = "2+2=4\n#### 4"
        selected, _ = build_candidates(sources, rows, len)
        self.assertEqual(selected["verifiedMix"][0]["source_teacher"], "B")
        self.assertEqual(selected["verifiedMix"][0]["response"], rows["B"][0]["response"])
        altered = deepcopy(rows)
        altered["C"][0]["prompt_id"] = "test_0"
        with self.assertRaises(ValueError):
            build_candidates(sources, altered, len)
        altered = deepcopy(rows)
        altered["C"][0]["reference_answer"] = "99"
        with self.assertRaises(ValueError):
            build_candidates(sources, altered, len)

    def test_selection_only_uses_validation_counts_and_deterministic_tie_break(self):
        metrics = {"baseline": {"n":150, "correct":10, "invalid":1},
                   "originalA123": {"n":150, "correct":40, "invalid":60},
                   "cleanA": {"n":150, "correct":70, "invalid":20},
                   "verifiedMix": {"n":150, "correct":70, "invalid":10}}
        self.assertEqual(choose(metrics), "verifiedMix")
        metrics["verifiedMix"]["invalid"] = 20
        self.assertEqual(choose(metrics), "cleanA")
        metrics["cleanA"]["n"] = 149
        with self.assertRaises(ValueError):
            choose(metrics)

    def test_sequence_limit_includes_complete_answer_and_end_marker(self):
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return messages[0]["content"] + messages[1]["content"] + "<EOS>"
            def __call__(self, text, **kwargs):
                assert kwargs["truncation"] is False
                return {"input_ids": list(text)}
        limit, actual = required_max_length(Tokenizer(), [{"prompt":"p"*500, "response":"r"*100}])
        self.assertEqual(actual, 605)
        self.assertEqual(limit, 640)
        with self.assertRaises(ValueError):
            required_max_length(Tokenizer(), [{"prompt":"p"*2048, "response":"x"}])


if __name__ == "__main__":
    unittest.main()
