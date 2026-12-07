# Meeting Action Item Extraction System

NLP pipeline for processing meeting transcripts to detect actionable commitments and extract structured action-item records (`task`, `assignee`, `deadline`, and supporting `evidence`), distinguishing `COMMITTED` commitments from `PROPOSED` suggestions and `NON_ACTION` discussion.

## Current Project Status

- **Phase 1 — Dataset Investigation (`ami_manual_1.6.2`):** Completed. Existing AMI `<actions>` summaries and `summlink` alignments are treated strictly as silver candidates, not gold ground truth.
- **Phase 2 — Annotation Framework:** In progress (next objective: finalize `annotation_schema.json`, full annotation guidelines, and manually annotate 3 pilot meetings from scratch).
- **Phases 3–6 (Dataset Construction, `allenai/led-large-16384` modeling, Evaluation, FastAPI/Streamlit app):** Planned; not yet implemented.

## Repository Structure

```text
Meeting-Action-Item-Extractor/
├── annotation/
│   ├── guidelines/          # Annotation rules and guidelines
│   ├── schema/              # JSON Schema for structured action-item records
│   ├── pilot/
│   │   ├── human_annotations/     # From-scratch manual pilot annotations
│   │   ├── claude_proposals/      # Archived/AI pre-annotations (kept separate from gold)
│   │   └── reviewed_annotations/  # Human-reviewed pilot outputs
│   ├── dataset/
│   │   ├── ai_proposed/           # AI-assisted pre-annotations (never treated as gold)
│   │   ├── human_reviewed/        # Reviewed records prior to final validation
│   │   └── gold/                  # Final verified dataset
│   └── validation/          # Consistency and quality reports
├── data/
│   ├── LICENCE_AMI.txt      # CC BY 4.0 license for AMI manual annotations
│   ├── raw/                 # External ami_manual_1.6.2 location (gitignored)
│   └── processed/           # Prepared transcripts/candidates (gitignored) + index.csv
├── scripts/
│   └── build_ami_prep.py    # Extracts transcripts, dialogue acts, and silver candidates
├── pyproject.toml
└── README.md
```

## Data Preparation Script

To regenerate `data/processed/transcripts/`, `data/processed/candidates/`, and `data/processed/index.csv` from local `ami_manual_1.6.2` XML files:

```bash
python3 scripts/build_ami_prep.py /path/to/ami_manual_1.6.2 data/processed
```

## Planned Technology Stack (Not Yet Implemented)

- **Core / Modeling:** Python, PyTorch, Hugging Face Transformers (`allenai/led-large-16384`), PEFT / QLoRA (feasibility to be verified experimentally)
- **Validation & API / UI:** Pydantic, FastAPI, Streamlit, Python date-parsing utilities
