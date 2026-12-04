"""Checks that the audit rejects misleading saved predictions and parses JSONL."""
import json
from pathlib import Path
import tempfile
import unittest

from experiments.audit_clean_a import check_predictions, independent_score, rows
from protocol import user_prompt


class CleanAAuditTests(unittest.TestCase):
    def test_strict_format_distinguishes_correct_number_from_valid_answer(self):
        cases = [
            ("Calculation\n#### 1,200", "1200", ("1200", True)),
            ("#### -0.5", "-.5", ("-0.5", True)),
            ("The answer is 42", "42", (None, False)),
            ("####42", "42", (None, False)),
            ("#### 42 kg", "42", (None, False)),
            ("#### 41\n#### 42", "42", (None, False)),
            ("#### 41", "42", ("41", False)),
        ]
        for text, reference, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(independent_score(text, reference), expected)

    def test_jsonl_keeps_unicode_line_separator_inside_a_string(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            expected = [{"text": "question\u2028continued"}, {"text": "next"}]
            path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in expected)+"\n", encoding="utf-8")
            self.assertEqual(rows(path), expected)

    def test_rejects_tampered_saved_correctness_identity_and_duplicates(self):
        source = {"id":"test_0000", "question":"What is six times seven?", "reference_answer":"42"}
        valid = {"prompt_id":source["id"], "prompt":user_prompt(source["question"]),
                 "reference_answer":"42", "response":"#### 41", "extracted_answer":"41", "is_correct":False}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prediction.jsonl"
            def save(records):
                path.write_text("".join(json.dumps(r)+"\n" for r in records),encoding="utf-8")
            save([valid])
            metrics, _ = check_predictions(path,[source])
            self.assertEqual(metrics["correct"],0)
            for change in ({"is_correct":True},{"prompt_id":"test_0001"},{"reference_answer":"41"},{"prompt":"another task"}):
                with self.subTest(change=change):
                    save([{**valid,**change}])
                    with self.assertRaises(ValueError):
                        check_predictions(path,[source])
            save([valid,valid])
            with self.assertRaises(ValueError):
                check_predictions(path,[source,source])


if __name__ == "__main__":
    unittest.main()
