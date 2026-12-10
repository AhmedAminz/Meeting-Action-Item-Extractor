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

---

## B1 — Classical ML (Utterance-Window TF-IDF + Logistic Regression / Linear SVM)

### Implementation
- **`src/baselines/classical_ml.py`** (`ClassicalActionDetector`, `extract_training_examples`):
  - Trained on **`77,581` utterances across `98` `train` meetings** (`7` curated gold + `91` silver AMI), skipping trivial 1-word backchannels inside multi-utterance evidence.
  - **Features:** `TfidfVectorizer(ngram_range=(1, 2), max_features=20000)` on the target utterance + `TfidfVectorizer(ngram_range=(1, 1), max_features=10000)` on a `[-2, +2]` utterance context window + 4 structural features (`rel_pos`, `word_len`, `is_pm`, `has_q`).
  - **Classifiers:** `LogisticRegression(class_weight="balanced")` at default threshold (`logreg_default`), tuned threshold `0.75` (`logreg_thr075`), and `LinearSVC(C=0.5, class_weight="balanced")` (`linear_svm`), paired with `src/extractors/slot_extractor.py` and `<= 4`-turn deduplication.
- **`scripts/run_baseline_b1.py`**: Trains all 3 B1 configurations, saves `.pkl` checkpoints and predictions to `outputs/b1/`, and evaluates on `val` and `deadline_eval.json`.

### Results Comparison (`val`, 20 Gold Meetings, 57 Actions)

| Model | Binary P / R / F1 | 3-Class Macro F1 | COMMITTED F1 | PROPOSED F1 | Task Token F1 | Assignee Micro F1 / Set EM | Deadline Det F1 / NormEM (dated) | Errors (`miss / fp / dup`) |
|---|---|---:|---:|---:|---:|---|---|---|
| **AMI Silver (`ai_proposed`)** | `0.9500 / 0.6667 / 0.7835` | `0.4625` | `0.8222` | `0.0000` | `0.4554` | `0.7660 / 0.7632` | `0.1000 / 0.0556` | `19 / 2 / 1` |
| **B0 (Rule Heuristic)** | `0.0766 / 0.2807 / 0.1203` | `0.2945` | `0.4776` | `0.0000` | `0.4045` | `0.6286 / 0.6250` | `0.3333 / 0.2000` | `41 / 193 / 2` |
| **B1 (`logreg_default`)** | `0.2975 / 0.6316 / 0.4045` | `0.4381` | `0.7727` | `0.0000` | `0.4238` | `0.4731 / 0.2500` | `0.4211 / 0.2500` | `21 / 85 / 11` |
| **B1 (`logreg_thr075`)** | `0.4127 / 0.4561 / 0.4333` | `0.3513` | `0.6329` | `0.0000` | `0.3843` | `0.3636 / 0.3462` | `0.3333 / 0.2222` | `31 / 37 / 5` |
| **B1 (`linear_svm`)** | `0.5455 / 0.2105 / 0.3038` | `0.2549` | `0.3810` | `0.0000` | `0.4763` | `0.4000 / 0.3333` | `0.0000 / 0.0000` | `45 / 10 / 1` |

**`deadline_eval.json` (`10` cases):** All three B1 models scored `0.0000` (explained below).

### Key Takeaways & Error Analysis
1. **Supervised TF-IDF beats B0 by >3.5× on Binary F1 (`0.4333` vs `0.1203`):** `logreg_thr075` cuts false positives from `193` (B0) down to `37`, while `logreg_default` achieves `0.6316` recall (`0.7727` `COMMITTED` F1).
2. **`PROPOSED` remains `0.0000` across all B1 models:** Only `7` of `98` `train` meetings carry `PROPOSED` labels (`91` silver meetings have `0`), leaving sparse lexical models unable to separate `PROPOSED` from `COMMITTED`/`NON_ACTION`.
3. **Why B1 scored `0.0000` on `deadline_eval.json`:** `deadline_eval.json` consists of `1–3` utterance out-of-domain snippets (`rel_pos = 0.0`), whereas AMI `train` commitments cluster near `rel_pos > 0.8`—causing the TF-IDF + `rel_pos` classifier to reject every short snippet.
4. **End-to-End Relaxed F1 is `0.0000`:** Utterance-level classifiers + rule slot extraction (`Task Token F1 <= 0.4763`, `Assignee Set EM <= 0.3462`) cannot synthesize multi-turn tasks or cross-utterance coreference, motivating contextualized encoders (B2) and seq2seq (`LED`).

---

## B2 — Step 1: `allenai/longformer-base-4096` P2000 VRAM Feasibility

Tested on **NVIDIA Quadro P2000 (`3.93 GiB` VRAM)** using [`scripts/check_longformer_vram.py`](../scripts/check_longformer_vram.py) (1 forward + backward + AdamW step, `batch_size=1`, `gradient_checkpointing=True`):

| `seq_len` | Mode | `grad_ckpt` | Status | Peak VRAM (GiB) | Trainable Params |
|---:|---|---|---|---:|---:|
| `1024` | `full_fp32` | `True` | `OOM` | `2.563` | `~149M` |
| `2048` | `full_fp32` | `True` | `OOM` | `2.544` | `~149M` |
| `4096` | `full_fp32` | `True` | `OOM` | `2.530` | `~149M` |
| **`1024`** | **`lora` (`r=8`, `q/k/v`)** | **`True`** | **`OK`** | **`2.048`** | **`444,675`** |
| `2048` | `lora` (`r=8`, `q/k/v`) | `True` | `OOM` | `2.542` | `444,675` |
| `4096` | `lora` (`r=8`, `q/k/v`) | `True` | `OOM` | `2.487` | `444,675` |

### Verified Configuration for B2 Training
- **Feasible setting:** `allenai/longformer-base-4096` + **LoRA (`r=8`, `q/k/v`)** + `gradient_checkpointing=True` + **`max_length=1024`** (`batch_size=1`, `2.048 GiB` peak VRAM).
- Full FP32 fine-tuning and `seq_len >= 2048` exceed the Quadro P2000's available memory.

---

## B2 — Step 2: Chunked Longformer Dataset Construction

Implemented [`src/baselines/longformer_data.py`](../src/baselines/longformer_data.py) and two scenario preparation scripts (`[UTT]` marker per turn, `global_attention_mask=1` on `[CLS]` and `[UTT]`, no `rel_pos` feature, `neg_chunk_ratio=2.0` on `train`, full chunks on `val`):

| Scenario | Script | `max_length` | `stride_utts` | `train` Chunks (`raw -> kept`) | `train` Utterances (`COMM / PROP`) | `val` Chunks / Utterances |
|---|---|---:|---:|---|---:|---|
| **Local P2000** | [`scripts/prepare_b2_local_p2000.py`](../scripts/prepare_b2_local_p2000.py) | `1024` | `4` | `1,152 -> 318` | `21,955` (`317 / 25`) | `240` / `17,356` |
| **Colab GPU** | [`scripts/prepare_b2_colab.py`](../scripts/prepare_b2_colab.py) | `4096` | `8` | `310 -> 279` | `71,064` (`307 / 25`) | `67` / `16,852` |

---

## B2 — Step 3: Longformer Classifier Training & Evaluation

### Implementation
- **`src/baselines/longformer_classifier.py`**: `LongformerUtteranceClassifier` (`allenai/longformer-base-4096` + linear `hidden_size -> 3` head on `[UTT]` token positions, optional LoRA + `gradient_checkpointing`, class-weighted `CrossEntropyLoss`, FP16 `autocast` support, chunk-overlap probability averaging, `<= 4`-turn deduplication, and `slot_extractor.py` assembly).
- **Local P2000 script:** [`scripts/train_b2_local_p2000.py`](../scripts/train_b2_local_p2000.py) (`max_length=1024`, LoRA `r=8`, FP32, `grad_ckpt=True`, `epochs=3`, `lr=1e-4`, `grad_accum=8`).
- **Colab script:** [`scripts/train_b2_colab.py`](../scripts/train_b2_colab.py) (`max_length=4096`, FP16, `grad_ckpt=True`, full fine-tuning by default or `--lora`, `epochs=5`, `lr=2e-5`, `grad_accum=4`).

### Local Quadro P2000 Results (`max_length=1024`, LoRA, 3 Epochs)
- **Training curve:** Epoch 1 `loss=0.7367` → Epoch 2 `loss=0.2943` → Epoch 3 `loss=0.2862` (`val_bin_F1=0.0000` at `argmax`).
- **Threshold sweep on `val` (`20` Gold Meetings, `57` Actions):**
  - `argmax` / `thr >= 0.25`: `0` matched actions (`P=0.0000`, `R=0.0000`, `F1=0.0000`)
  - `thr=0.20`: `58` predicted, `2` matched (`P=0.0345`, `R=0.0351`, `F1=0.0348`, `Task TokenF1=0.1360`, `Assignee SetEM=0.5000`)
- **`deadline_eval.json` (`10` cases):**
  - `argmax`: `DetF1=0.8889`, `NormEM(all/dated)=0.8333 / 0.6667`
  - `thr_050`: `DetF1=0.9333`, `NormEM(all/dated)=0.8889 / 0.8000`
  - **`thr_065`:** **`DetF1=1.0000`**, **`NormEM(all/dated)=1.0000 / 1.0000`**

### Diagnosis & Post-Run Improvements
1. **Why `deadline_eval.json` jumped from `0.0000` (B1) to `1.0000` (B2 `thr_065`):** Removing `rel_pos` eliminated the end-of-meeting shortcut so short out-of-domain snippets are no longer rejected.
2. **Why `B2 Local (1024, LoRA)` underfit `val`:**
   - Under LoRA, the newly added `[UTT]` embedding remained frozen while `grad_accum=8` on `318` chunks produced only `39` optimizer steps/epoch (`117` total).
   - `best_f1` tie-breaking (`>`) kept Epoch 1 weights instead of Epoch 3 (`loss=0.2862`), and `sqrt` class weights (`max_weight=12.0`) left `NON_ACTION` (`98.4%`) dominating `COMMITTED` (`1.4%`).
   - Updated `longformer_classifier.py` (`>=` checkpoint update, stronger `(N / 3c)^0.80` class weights up to `30.0`, wider `[0.25..0.75]` sweep) and `train_b2_colab.py` (`epochs=5`, `grad_accum=4`, full fine-tuning where `[UTT]` embeddings are trainable) for the Colab run.

### Colab GPU Results (`max_length=4096`, Full FT, FP16, 5 Epochs)
- **Training curve:** Epoch 1 `loss=0.5120` → Epoch 2 `loss=0.3725` → Epoch 3 `loss=0.3431` → Epoch 4 `loss=0.3262` → Epoch 5 `loss=0.3083`.
- **`val` Binary F1 (`argmax` by epoch):** `0.0000 → 0.1707 → 0.2430 → 0.1488 → 0.2414` (best checkpoint saved at Epoch 3).
- **Best `val` operating point (`argmax`):** `Binary P/R/F1 = 0.2600 / 0.2281 / 0.2430` (`13/57` matched, `44` missed, `37` false detections, `4` duplicates), `3-Class Macro F1 = 0.2257` (`COMMITTED=0.3582`, `PROPOSED=0.0000`), `Task Token F1 = 0.3737`, `Assignee Micro F1 = 0.4848`.
- **`deadline_eval.json` (`10` cases):** `argmax` scored `DetF1=0.8571`, `NormEM(dated)=0.7500`; `thr_050` scored **`DetF1=0.9333`**, **`NormEM(dated)=0.8000`**.

### B2 Comparison (`b2_local` vs. `b2_colab` vs. `B1`)
1. **`b2_colab` outperformed `b2_local` by ~7× on `val` (`0.2430` vs. `0.0348`):** Full fine-tuning at `4096` tokens (with trainable `[UTT]` embeddings and stronger class weighting) learned real action discrimination on AMI, whereas `b2_local` collapsed under frozen `[UTT]` + LoRA.
2. **Generalization on `deadline_eval.json`:** Both `B2` models (`0.8571–1.0000`) beat `B1` (`0.0000`) because removing `rel_pos` forced Longformer to rely on linguistic cues rather than meeting position.
3. **Why `b2_colab` (`0.2430`) still trails `B1` (`0.4333`) on AMI `val`:** `B1` used `rel_pos` (AMI commitments cluster near the end of meetings), whereas `b2_colab` processed `71,064` utterances across `279` chunks (`~70` steps/epoch) where `99.5%` of `[UTT]` tokens are `NON_ACTION`, motivating sequence-to-sequence generation (`allenai/led-large-16384`) in Phase 4.
