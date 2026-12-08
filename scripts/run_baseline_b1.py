"""Train and evaluate Baseline B1 (TF-IDF + Logistic Regression & Linear SVM)."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

from scripts.evaluate import format_report, load_annotations_dir
from src.baselines.classical_ml import ClassicalActionDetector, extract_training_examples
from src.eval.metrics import evaluate_corpus, evaluate_deadline_cases


def load_train_data(
    train_ids: list[str],
    transcripts_dir: Path,
    gold_dir: Path,
    silver_dir: Path,
) -> tuple[dict[str, dict], dict[str, dict]]:
    """Load train transcripts and best available annotations (gold > silver)."""
    transcripts: dict[str, dict] = {}
    annotations: dict[str, dict] = {}
    for mid in train_ids:
        tpath = transcripts_dir / f"{mid}.json"
        if not tpath.exists():
            continue
        transcripts[mid] = json.loads(tpath.read_text(encoding="utf-8"))
        gpath = gold_dir / f"{mid}.json"
        spath = silver_dir / f"{mid}.json"
        if gpath.exists():
            annotations[mid] = json.loads(gpath.read_text(encoding="utf-8"))
        elif spath.exists():
            annotations[mid] = json.loads(spath.read_text(encoding="utf-8"))
    return transcripts, annotations


def run_deadline_eval(detector: ClassicalActionDetector, dl_path: Path) -> dict | None:
    if not dl_path.exists():
        return None
    dl_doc = json.loads(dl_path.read_text(encoding="utf-8"))
    dl_preds = {}
    for case in dl_doc["cases"]:
        synth = {
            "meeting_id": case["meeting_id"],
            "date": case["meeting_date"],
            "utterances": [
                {
                    "utterance_id": u["utterance_id"],
                    "speaker": u["speaker"],
                    "participant": u["speaker"],
                    "role": u.get("role"),
                    "da_id": None,
                    "text": u["text"],
                }
                for u in case["utterances"]
            ],
        }
        dl_preds[case["meeting_id"]] = detector.predict_meeting(synth)
    return evaluate_deadline_cases(dl_doc, dl_preds)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate Baseline B1 models.")
    parser.add_argument("--splits-file", type=Path, default=Path("data/processed/splits.json"))
    parser.add_argument("--transcripts-dir", type=Path, default=Path("data/processed/transcripts"))
    parser.add_argument("--gold-dir", type=Path, default=Path("annotation/dataset/gold"))
    parser.add_argument("--silver-dir", type=Path, default=Path("annotation/dataset/ai_proposed"))
    parser.add_argument("--deadline-eval", type=Path, default=Path("annotation/dataset/gold/deadline_eval.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/b1"))
    args = parser.parse_args(argv)

    splits = json.loads(args.splits_file.read_text(encoding="utf-8"))["splits"]
    train_t, train_a = load_train_data(splits["train"], args.transcripts_dir, args.gold_dir, args.silver_dir)
    records, labels = extract_training_examples(train_t, train_a)
    print(f"Training examples: {len(records)} utterances across {len(train_t)} meetings")

    val_ids = set(splits["val"])
    val_gold, _, _ = load_annotations_dir(args.gold_dir, allowed_ids=val_ids)
    val_t = {mid: json.loads((args.transcripts_dir / f"{mid}.json").read_text(encoding="utf-8")) for mid in val_ids}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}

    configs = [
        ("logreg_default", "logreg", 1.0, None),
        ("logreg_thr075", "logreg", 1.0, 0.75),
        ("linear_svm", "svm", 0.5, None),
    ]

    trained_logreg: ClassicalActionDetector | None = None
    for name, mtype, c_val, thr in configs:
        if mtype == "logreg" and thr is not None and trained_logreg is not None:
            model = ClassicalActionDetector(model_type="logreg", c_param=c_val, pos_threshold=thr)
            model.target_vec = trained_logreg.target_vec
            model.ctx_vec = trained_logreg.ctx_vec
            model.clf = trained_logreg.clf
        else:
            model = ClassicalActionDetector(model_type=mtype, c_param=c_val, pos_threshold=thr).fit(records, labels)
            if mtype == "logreg" and thr is None:
                trained_logreg = model

        pred_dir = args.out_dir / name / "val"
        pred_dir.mkdir(parents=True, exist_ok=True)
        val_preds = {}
        for mid in sorted(val_gold):
            pred = model.predict_meeting(val_t[mid])
            val_preds[mid] = pred
            (pred_dir / f"{mid}.json").write_text(json.dumps(pred, indent=2) + "\n", encoding="utf-8")

        report = evaluate_corpus(val_gold, val_preds)
        dl_rep = run_deadline_eval(model, args.deadline_eval)
        if dl_rep is not None:
            report["deadline_benchmark"] = dl_rep
        summary[name] = report

        with (args.out_dir / f"{name}.pkl").open("wb") as fh:
            pickle.dump(model, fh)

        print(f"\n=== Baseline B1: {name} (val) ===")
        print(format_report(report))
        if dl_rep is not None:
            print(
                f"Deadline Eval ({dl_rep['cases']} cases): "
                f"DetF1={dl_rep['deadline_extraction']['detection']['f1']:.4f} | "
                f"NormEM(all/dated)={dl_rep['deadline_extraction']['normalized_date_exact_match_all']:.4f}/"
                f"{dl_rep['deadline_extraction']['normalized_date_exact_match_dated']:.4f}"
            )

    (args.out_dir / "metrics_val.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
