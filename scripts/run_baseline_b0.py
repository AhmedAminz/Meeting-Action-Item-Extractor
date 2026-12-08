"""Run Baseline B0 on val/test splits and deadline_eval.json, then evaluate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.baselines.rule_baseline import predict_meeting_b0
from src.eval.metrics import evaluate_corpus, evaluate_deadline_cases
from scripts.evaluate import format_report, load_annotations_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run and evaluate Baseline B0.")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--splits-file", type=Path, default=Path("data/processed/splits.json"))
    parser.add_argument("--transcripts-dir", type=Path, default=Path("data/processed/transcripts"))
    parser.add_argument("--gold-dir", type=Path, default=Path("annotation/dataset/gold"))
    parser.add_argument("--deadline-eval", type=Path, default=Path("annotation/dataset/gold/deadline_eval.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/b0"))
    args = parser.parse_args(argv)

    splits = json.loads(args.splits_file.read_text(encoding="utf-8"))["splits"]
    mids = set(splits[args.split])
    gold_docs, _, _ = load_annotations_dir(args.gold_dir, allowed_ids=mids)

    pred_dir = args.out_dir / args.split
    pred_dir.mkdir(parents=True, exist_ok=True)
    pred_docs: dict[str, dict] = {}
    for mid in sorted(gold_docs):
        transcript = json.loads((args.transcripts_dir / f"{mid}.json").read_text(encoding="utf-8"))
        pred = predict_meeting_b0(transcript)
        pred_docs[mid] = pred
        (pred_dir / f"{mid}.json").write_text(json.dumps(pred, indent=2) + "\n", encoding="utf-8")

    report = evaluate_corpus(gold_docs, pred_docs)
    print(f"=== Baseline B0 ({args.split}) ===")
    print(format_report(report))

    if args.deadline_eval.exists():
        dl_doc = json.loads(args.deadline_eval.read_text(encoding="utf-8"))
        dl_preds = {}
        for case in dl_doc["cases"]:
            synthetic_transcript = {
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
            dl_preds[case["meeting_id"]] = predict_meeting_b0(synthetic_transcript)
        dl_report = evaluate_deadline_cases(dl_doc, dl_preds)
        report["deadline_benchmark"] = dl_report
        print(
            f"Deadline Eval ({dl_report['cases']} cases): "
            f"DetP={dl_report['deadline_extraction']['detection']['precision']:.4f} "
            f"DetR={dl_report['deadline_extraction']['detection']['recall']:.4f} "
            f"DetF1={dl_report['deadline_extraction']['detection']['f1']:.4f} | "
            f"NormEM(all/dated)={dl_report['deadline_extraction']['normalized_date_exact_match_all']:.4f}/"
            f"{dl_report['deadline_extraction']['normalized_date_exact_match_dated']:.4f}"
        )

    (args.out_dir / f"metrics_{args.split}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
