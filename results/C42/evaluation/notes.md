# C42 — Evaluation results

Teacher: C
Seed: 42
Student: Qwen/Qwen2.5-0.5B-Instruct
Test examples: 200

## Final metrics

The values in this section are taken from the corrected final project report,
Table 2, page 4. NA is the primary numerical-accuracy metric.

| Metric | Baseline | Student C42 |
|---|---:|---:|
| Strict accuracy (SA) | 0.0% | 35.5% |
| Format compliance (FC) | 0.5% | 77.0% |
| Numerical accuracy before contextual review (NA0) | 10.0% | 39.5% |
| Numerical accuracy after contextual review (NA) | 13.0% | 39.5% |
| Without established final number (U) | 71.5% | 8.0% |
| Last-number evaluation (L) | 14.0% | 39.5% |

Correct answers under the primary NA metric:
- Baseline: 26/200
- Student C42: 79/200

Strictly correct answers (SA):
- Baseline: 0/200
- Student C42: 71/200

Student C42 improvement over baseline by NA: +26.5 percentage points.

## Original prediction files

`baseline.predictions.jsonl` and `student.predictions.jsonl` are retained
unchanged. Their `is_correct` fields represent the original automatic/strict
evaluation: 0 correct baseline predictions and 71 correct Student predictions.
They do not encode the later contextual-review labels and therefore must not
be used to reconstruct the corrected NA values.

## Re-evaluation method and limitations

The final report (section 7, page 4) describes a project-wide repeated
evaluation of 4,400 saved responses. A relaxed parser first extracted an
explicitly stated number, then an unambiguous concluding statement or
equality, normalized the number, and compared it with the reference. A
language model then reviewed anonymized records without access to the
reference answer or model identity. Only an unambiguous value answering the
question was accepted; model calculations were not corrected.

Across the project, 1,398 records were reviewed by the language model:
892 unresolved cases, 65 other baseline cases, 180 randomly sampled
recognized cases (20 per model except baseline), and 261 previously
unchecked last-line/phrase extractions. The report states that 115 numbers
were recovered, 126 extractions rejected, and 80 binary evaluations changed.
The remaining 3,002 records retained their automatic result.

The report notes that contextual review is not independent human annotation.
The corrected aggregate metrics are reproduced here from the final report;
the original per-example JSONL files do not contain all corrected labels,
so these aggregate values cannot be independently regenerated from their
existing `is_correct` fields alone.

## Files

- `baseline.predictions.jsonl` — original baseline predictions (unchanged)
- `student.predictions.jsonl` — original Student predictions (unchanged)
- `metrics.json` — aggregate metrics from the corrected final report
- `notes.md` — evaluation definitions, method, and limitations

## Generation settings

- Maximum new tokens: 192
- Greedy decoding (`do_sample: false`)
- Batch size: 8

Original evaluation runtimes recorded in the existing metrics file:
- Baseline: 186.99 seconds
- Student C42: 258.49 seconds

These runtimes are retained as run metadata; the corrected report's aggregate
metric table does not provide a new runtime measurement.
