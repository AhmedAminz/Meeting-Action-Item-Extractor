# Evaluation Harness

The evaluation harness scores model and baseline predictions against curated gold annotations across component-level and end-to-end metrics.

## Components

- **`src/eval/matching.py`**: Normalizes text, computes bag-of-tokens F1 (`token_f1`), computes evidence `utterance_id` Jaccard similarity, and aligns predicted action items to gold items 1-to-1 (`greedy_match_items`, default `min_score=0.20`).
  - Similarity uses `0.7 * evidence_jaccard + 0.3 * token_f1` when evidence utterance IDs overlap, falling back to `0.5 * token_f1` otherwise.
  - Extra predictions overlapping an already-matched gold item are tracked as `duplicate_predictions`.
- **`src/eval/metrics.py`**: Computes corpus-level metrics (`evaluate_corpus`) and temporal benchmark metrics (`evaluate_deadline_cases`).
- **`scripts/evaluate.py`**: CLI runner supporting directory (`--pred-dir`) or JSONL (`--pred-jsonl`) predictions, split filtering (`--split val|test`), `--deadline-eval`, JSON report export (`--out-json`), and Pydantic schema validation (`schema_valid_rate`).
- **`tests/test_eval_harness.py`**: `unittest` suite covering perfect matching, hard-negative confusion, duplicate predictions, empty predictions, and `deadline_eval.json`.

---

## Metrics Reported

| Group | Metrics | Notes |
|---|---|---|
| **Action Detection (Binary)** | Precision, Recall, F1 | Positive pool = `COMMITTED` + `PROPOSED` |
| **3-Class Classification** | Per-class P/R/F1, Macro F1, Confusion Matrix | Tracks `COMMITTED`, `PROPOSED`, `NON_ACTION`; unmatched gold `NON_ACTION` items count as correctly rejected |
| **Task Extraction** | Token F1, Exact Match | Computed over matched positive pairs after punctuation/case normalization |
| **Assignee Identification** | Participant Micro F1, Set Exact Match, `type` Accuracy | Compares `participant_ids` sets (or normalized `roles` if `participant_ids` is empty) and `INDIVIDUAL`/`GROUP`/`UNKNOWN` |
| **Deadline Extraction** | Detection F1, `raw_text` Token F1, `normalized_date` Exact Match (`all` / `dated`) | `all` checks both `status` and `normalized_date`; `dated` evaluates items with a non-null gold `normalized_date` |
| **Evidence Grounding** | Utterance Precision, Recall, F1 | Micro over `utterance_id` sets on matched positive pairs |
| **End-to-End** | Relaxed F1, Strict F1 | Relaxed requires matching `action_status`, `task_text` Token F1 `>= 0.8`, exact `assignee` set, and exact `deadline` match; Strict requires `task_text` Exact Match |
| **Errors & Schema** | `missed_actions`, `false_detections`, `duplicate_predictions`, `schema_valid_rate` | Validates each prediction file/line against `MeetingAnnotationFile` |

---

## Usage

```bash
# Run unit tests
PYTHONPATH=. python3 -m unittest discover -s tests -v

# Evaluate directory predictions on the val split
PYTHONPATH=. python3 scripts/evaluate.py --split val --pred-dir annotation/dataset/ai_proposed

# Evaluate JSONL predictions and save metrics JSON
PYTHONPATH=. python3 scripts/evaluate.py \
  --split val \
  --pred-jsonl outputs/val_preds.jsonl \
  --out-json outputs/val_metrics.json

# Include the curated deadline benchmark
PYTHONPATH=. python3 scripts/evaluate.py \
  --split val \
  --pred-dir outputs/val_preds \
  --deadline-eval annotation/dataset/gold/deadline_eval.json \
  --pred-deadline outputs/deadline_preds
```
