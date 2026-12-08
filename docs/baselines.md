# Baseline Models & Benchmarks

All baselines are evaluated using the shared evaluation harness (`scripts/evaluate.py`, `src/eval/`) on the **`val` split (`20` gold meetings, `57` actions)** and **`annotation/dataset/gold/deadline_eval.json` (`10` cases)**.

---

## B0 — Rule Heuristic + Deterministic Slot/Date Extractor

### Implementation
- **`src/extractors/date_normalizer.py`**: Deterministic temporal phrase extractor and ISO `YYYY-MM-DD` date normalizer (`dateparser` + regex rules). Handles same-day meeting windows (`in thirty minutes`, `after lunch`, `by the next meeting`), relative weekdays/weeks (`by Thursday`, `in two weeks`, `tomorrow morning`), calendar dates, open-ended unnormalizable phrases (`as soon as possible` → `null`), missing meeting dates (`null`), and decoy past/report dates (`from the February 18 sales report` → `UNKNOWN`).
- **`src/extractors/slot_extractor.py`**: Extracts cleaned `task_text`, `assignee` (role regexes, first-person speaker attribution, collective pronouns), and `deadline` (scanning the utterance and `[-3, +3]` context turns).
- **`src/baselines/rule_baseline.py`**: Regex-based utterance classifier (`COMMITTED`, `PROPOSED`, `NON_ACTION`) with a `<= 4`-turn deduplication window per `(status, assignee)`.
- **`scripts/run_baseline_b0.py`**: Runs B0 on `val`/`test` and `deadline_eval.json`.

### Results (`val`, 20 Gold Meetings)

| Metric | B0 (`val`) |
|---|---:|
| Binary Action Detection (P / R / F1) | `0.0766 / 0.2807 / 0.1203` |
| 3-Class Macro F1 | `0.2945` (`COMMITTED=0.4776`, `PROPOSED=0.0000`, `NON_ACTION=0.4058`) |
| Task Token F1 / Exact Match | `0.4045 / 0.0000` |
| Assignee Micro F1 / Set EM / Type Acc | `0.6286 / 0.6250 / 0.6875` |
| Deadline Det F1 / NormEM (all / dated) | `0.3333 / 0.7500 / 0.2000` |
| Evidence Grounding (P / R / F1) | `1.0000 / 0.3265 / 0.4923` |
| End-to-End Relaxed F1 | `0.0000` |
| Errors (`missed / false_det / dups`) | `41 / 193 / 2` |

**Deadline Eval Benchmark (`10` cases):** `DetP=1.0000`, `DetR=1.0000`, `DetF1=1.0000`, `NormEM(all/dated)=1.0000 / 1.0000`.

### Key Takeaway
The deterministic date normalizer is accurate when given clean temporal utterances (`1.0000` on `deadline_eval.json`), whereas surface keyword/modal rules produce `193` false positives across full AMI transcripts (`F1=0.1203`), establishing a clear need for supervised context-aware models.
