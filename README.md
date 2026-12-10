# Meeting Action Item Extraction System

NLP pipeline for processing meeting transcripts to detect actionable commitments and extract structured action-item records (`task`, `assignee`, `deadline`, and supporting `evidence`), distinguishing `COMMITTED` commitments from `PROPOSED` suggestions and `NON_ACTION` hard negatives.

## Current Project Status

- **Phase 1 — Dataset Investigation (`ami_manual_1.6.2`):** Completed. AMI `<actions>` summaries and `summlink` alignments are used as silver candidate signals rather than standalone ground truth.
- **Phase 2 — Annotation Framework:** Completed. Finalized JSON Schema ([`annotation/schema/annotation_schema.json`](annotation/schema/annotation_schema.json)), standalone annotation guidelines ([`annotation/guidelines/annotation_guidelines.md`](annotation/guidelines/annotation_guidelines.md)), and automated validator ([`scripts/validate_annotations.py`](scripts/validate_annotations.py)).
- **Phase 3 — Dataset Construction:** Completed.
  - **Curated Gold Set (`annotation/dataset/gold/`):** `48` AMI meetings (`178` records: `115 COMMITTED`, `20 PROPOSED`, `43 NON_ACTION`), providing `100%` curated coverage for `val` (`20/20`) and `test` (`21/21`), plus `7` `train` meetings.
  - **Deadline Evaluation Benchmark (`annotation/dataset/gold/deadline_eval.json`):** `10` curated cases covering explicit, relative, inferred, unnormalizable, missing-date, and decoy temporal expressions.
  - **Full AMI Silver Proposals (`annotation/dataset/ai_proposed/`):** `139` meetings (`315` records) derived from AMI `<actions>`, `summlink`, role-to-speaker resolution, and mined `NON_ACTION` hard negatives.
  - **Series-Grouped Splits (`data/processed/splits.json`):** `36` meeting series grouped without series-level leakage (`train: 98`, `val: 20`, `test: 21`).
  - **Seq2Seq Dataset (`data/processed/led_dataset/`):** Reproducible `{train,val,test}.jsonl` ready for `allenai/led-large-16384` experiments.
- **Evaluation Harness (`src/eval/`, `scripts/evaluate.py`):** Completed. See [`docs/evaluation.md`](docs/evaluation.md).
- **Phases 4–6 (`allenai/led-large-16384` modeling, Evaluation, FastAPI/Streamlit app):** Planned; not yet implemented.

## Repository Structure

```text
Meeting-Action-Item-Extractor/
├── annotation/
│   ├── guidelines/
│   │   ├── annotation_guidelines.md     # Standalone annotation specification
│   │   └── GUIDELINES_v2_notes.md       # Incremental decision notes
│   ├── schema/
│   │   └── annotation_schema.json       # JSON Schema (Draft 2020-12)
│   ├── pilot/
│   │   ├── claude_proposals/            # Pilot working annotations (ES2002, TS3005a, IS1003b, ES2007c)
│   │   ├── human_annotations/
│   │   └── reviewed_annotations/
│   ├── dataset/
│   │   ├── ai_proposed/                 # 139 silver AMI proposal JSONs
│   │   ├── human_reviewed/
│   │   └── gold/                        # 48 curated AMI gold JSONs + deadline_eval.json
│   └── validation/
│       └── annotation_quality_report.md # Dataset statistics and known limitations
├── data/
│   ├── LICENCE_AMI.txt                  # CC BY 4.0 license for AMI manual annotations
│   ├── raw/                             # External ami_manual_1.6.2 location (gitignored)
│   └── processed/
│       ├── index.csv                    # Per-meeting utterance and AMI summary counts
│       ├── splits.json                  # Leakage-free series-grouped train/val/test splits
│       ├── transcripts/                 # Normalized utterance JSONs (gitignored)
│       ├── candidates/                  # AMI <actions> + summlink JSONs (gitignored)
│       └── led_dataset/                 # Seq2Seq JSONL files (gitignored)
├── docs/
│   ├── baselines.md                     # Baseline designs and benchmark results (B0, B1, ...)
│   └── evaluation.md                    # Evaluation harness methodology and CLI usage
├── scripts/
│   ├── build_ami_prep.py                # Extracts transcripts, dialogue acts, and silver candidates
│   ├── build_dataset_splits.py          # Generates series-grouped train/val/test splits
│   ├── generate_silver_proposals.py     # Builds schema-valid silver proposals across all 139 meetings
│   ├── validate_annotations.py          # Pydantic schema + transcript cross-check validator
│   ├── prepare_led_dataset.py           # Exports LED-ready train/val/test JSONL splits
│   ├── evaluate.py                      # Evaluates predictions against curated gold splits
│   ├── run_baseline_b0.py               # Runs and evaluates rule baseline B0
│   ├── run_baseline_b1.py               # Trains and evaluates TF-IDF + LogReg/LinearSVM (B1)
│   ├── check_longformer_vram.py         # P2000 VRAM smoke test for longformer-base-4096
│   ├── prepare_b2_local_p2000.py        # Builds 1024-token Longformer chunks for local P2000
│   ├── prepare_b2_colab.py              # Builds 4096-token Longformer chunks for Colab GPU
│   ├── train_b2_local_p2000.py          # Trains/evaluates B2 Longformer (1024, LoRA) on P2000
│   └── train_b2_colab.py                # Trains/evaluates B2 Longformer (4096, FP16) on Colab
├── src/
│   ├── baselines/                       # Baseline detectors (B0, B1, B2 Longformer)
│   ├── eval/                            # Matching and component/end-to-end metric modules
│   └── extractors/                      # Deterministic slot and temporal normalizers
├── tests/
│   ├── test_classical_ml.py             # Unit tests for Baseline B1
│   ├── test_date_normalizer.py          # Unit tests for date normalization and B0
│   ├── test_eval_harness.py             # Unit tests for evaluation harness
│   ├── test_longformer_classifier.py    # Unit tests for B2 Longformer classifier
│   └── test_longformer_data.py          # Unit tests for B2 Longformer chunking
├── pyproject.toml
└── README.md
```

## Data Pipeline Commands

```bash
# 1. Extract normalized transcripts and AMI silver candidates from ami_manual_1.6.2
python3 scripts/build_ami_prep.py /path/to/ami_manual_1.6.2 data/processed

# 2. Build leakage-free series-grouped splits
python3 scripts/build_dataset_splits.py --meetings-xml /path/to/ami_manual_1.6.2/corpusResources/meetings.xml

# 3. Generate silver proposals across all 139 meetings
python3 scripts/generate_silver_proposals.py

# 4. Validate annotation files against schema and transcripts
python3 scripts/validate_annotations.py annotation/dataset/gold/[EIT]*.json
python3 scripts/validate_annotations.py annotation/dataset/ai_proposed

# 5. Export LED-ready seq2seq JSONL files (prefers gold > pilot > silver)
PYTHONPATH=. python3 scripts/prepare_led_dataset.py
```

## Planned Technology Stack (Not Yet Implemented)

- **Core / Modeling:** Python, PyTorch, Hugging Face Transformers (`allenai/led-large-16384`), PEFT / QLoRA (feasibility to be verified experimentally)
- **Validation & API / UI:** Pydantic, FastAPI, Streamlit, Python date-parsing utilities
