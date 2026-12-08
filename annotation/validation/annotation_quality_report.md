# Annotation & Dataset Quality Report

## 1. Summary of Prepared Artifacts

| Dataset Layer | Location | Meetings | Records | Validation Status |
|---|---|---:|---:|---|
| Curated AMI Gold Set | `annotation/dataset/gold/*.json` | 48 | 178 | Transcript-grounded (`train`: 7, `val`: 20/20, `test`: 21/21); schema- & transcript-validated (`validate_annotations.py`) |
| Pilot Working Set | `annotation/pilot/claude_proposals/` | 7 | 46 | Schema- & transcript-validated (`TS3005a`, `IS1003b`, `ES2007c`, `ES2002a`–`d`) |
| Full AMI Silver Proposals | `annotation/dataset/ai_proposed/` | 139 | 315 | Generated from AMI `<actions>` + `summlink` + unlinked `sug`/`off` hard negatives; schema- & transcript-validated |
| Curated Deadline Eval Set | `annotation/dataset/gold/deadline_eval.json` | 10 cases | 10 | Curated temporal evaluation cases covering relative, explicit, inferred, open-ended, missing-date, and decoy dates; schema-validated |
| Series-Grouped Splits | `data/processed/splits.json` | 139 | — | Zero meeting-series leakage (`train`: 98, `val`: 20, `test`: 21) |
| LED Seq2Seq Dataset | `data/processed/led_dataset/{train,val,test}.jsonl` | 139 | — | Generated & reproducible via `scripts/prepare_led_dataset.py` (`gold_curated` + `silver_ami`) |

---

## 2. Label Distributions

### Curated AMI Gold Set (`annotation/dataset/gold/`, 48 meetings, 178 records)
- **Action Status:** `COMMITTED`: 115, `NON_ACTION`: 43, `PROPOSED`: 20.
- **Split Coverage:** `train`: 7 meetings, `val`: 20/20 (`100%`), `test`: 21/21 (`100%`).

### AMI Silver Proposals (`annotation/dataset/ai_proposed/`, 139 meetings, 315 records)
- **Action Status:** `COMMITTED`: 256, `NON_ACTION`: 59 (`0` `PROPOSED` in heuristic silver, `23` meetings have `0` silver records).
- **Assignee Type:** `INDIVIDUAL`: 164, `GROUP`: 25, `UNKNOWN`: 126.
- **Deadline Status:** `INFERRED`: 12, `EXPLICIT`: 1, `UNKNOWN`: 302.

---

## 3. Split Integrity & Sequence Length Statistics (`led_dataset/`)

Splits are grouped strictly by meeting series (`36` unique series total):
- **`train` (`98` meetings):** `gold_curated`: 7, `silver_ami`: 91 | input words min/median/max = `1,452 / 9,172 / 20,011`.
- **`val` (`20` meetings):** `gold_curated`: 20 (`100%`), `silver_ami`: 0 | input words min/median/max = `3,533 / 8,506 / 16,736`.
- **`test` (`21` meetings):** `gold_curated`: 21 (`100%`), `silver_ami`: 0 | input words min/median/max = `3,576 / 10,195 / 15,196`.

---

## 4. Known Dataset Characteristics & Phase 4 Implications

1. **Train Silver vs. Eval Gold:** `val` (`20/20`) and `test` (`21/21`) are `100%` curated gold, while `91` of `98` `train` meetings use silver AMI proposals (`needs_review: true`). Heuristic silver omits unlinked commitments (such as PM `"minutes"`/`"report"` tasks) and does not label `PROPOSED` suggestions.
2. **AMI Domain Gaps:**
   - **Proper-name `PERSON` entities:** Sparse in AMI action items (`IB4003`, `IS1003b`, `IS1008`, `IS1009c`, `ES2007c`, `ES2002` contain spoken names, while many scenario meetings rely on role titles).
   - **Calendar deadlines:** Most AMI deadlines are same-day intra-session bounds (`"in thirty minutes"`, `"by the next meeting"`), making [`deadline_eval.json`](../dataset/gold/deadline_eval.json) necessary for evaluating calendar date extraction and normalization.
3. **LED Context Length:** While median transcripts (`~8.5k–10.2k` words) fit within `allenai/led-large-16384`'s `16,384`-token limit, upper-tail meetings (`15k–20k` words) exceed `16,384` subword tokens and require truncation or chunking in Phase 4.
