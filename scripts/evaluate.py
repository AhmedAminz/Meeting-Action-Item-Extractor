"""CLI evaluation harness for meeting action-item extraction models and baselines."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from scripts.validate_annotations import MeetingAnnotationFile
from src.eval.metrics import evaluate_corpus, evaluate_deadline_cases


def load_annotations_dir(directory: Path, allowed_ids: set[str] | None = None) -> tuple[dict[str, dict], int, int]:
    """Load meeting JSON files from a directory and track schema-valid count."""
    docs: dict[str, dict] = {}
    total = 0
    schema_valid = 0
    for path in sorted(directory.glob("*.json")):
        if path.name == "deadline_eval.json":
            continue
        mid = path.stem
        if allowed_ids is not None and mid not in allowed_ids:
            continue
        total += 1
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            MeetingAnnotationFile.model_validate(payload)
            schema_valid += 1
        except (OSError, json.JSONDecodeError, ValidationError):
            payload = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"meeting_id": mid, "annotations": []}
        docs[mid] = payload
    return docs, schema_valid, total


def load_jsonl_predictions(jsonl_path: Path, allowed_ids: set[str] | None = None) -> tuple[dict[str, dict], int, int]:
    """Load predictions from a JSONL file (one meeting per line)."""
    docs: dict[str, dict] = {}
    total = 0
    schema_valid = 0
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        mid = row["meeting_id"]
        if allowed_ids is not None and mid not in allowed_ids:
            continue
        total += 1
        pred_obj = row.get("prediction", row)
        if isinstance(pred_obj, str):
            try:
                pred_obj = json.loads(pred_obj)
            except json.JSONDecodeError:
                pred_obj = {"meeting_id": mid, "annotations": []}
        if "meeting_id" not in pred_obj:
            pred_obj = {"meeting_id": mid, "annotations": pred_obj.get("annotations", [])}
        try:
            MeetingAnnotationFile.model_validate(pred_obj)
            schema_valid += 1
        except ValidationError:
            pass
        docs[mid] = pred_obj
    return docs, schema_valid, total


def format_report(report: dict) -> str:
    """Render a compact human-readable summary of evaluation metrics."""
    c = report["counts"]
    b = report["action_detection_binary"]
    m = report["classification_3class"]
    t = report["task_extraction"]
    a = report["assignee_identification"]
    d = report["deadline_extraction"]
    ev = report["evidence_grounding"]
    e2e = report["end_to_end"]
    err = report["errors"]
    lines = [
        f"Meetings: {c['meetings']} | Gold actions: {c['gold_actions']} | Pred actions: {c['pred_actions']} | Matched: {c['matched_actions']}",
        f"Binary Action Detection : P={b['precision']:.4f}  R={b['recall']:.4f}  F1={b['f1']:.4f}",
        f"3-Class Macro F1        : {m['macro_f1']:.4f} (COMMITTED={m['per_class']['COMMITTED']['f1']:.4f}, PROPOSED={m['per_class']['PROPOSED']['f1']:.4f}, NON_ACTION={m['per_class']['NON_ACTION']['f1']:.4f})",
        f"Task Extraction         : TokenF1={t['token_f1']:.4f}  ExactMatch={t['exact_match']:.4f}",
        f"Assignee Identification : MicroF1={a['participant_micro']['f1']:.4f}  SetEM={a['set_exact_match']:.4f}  TypeAcc={a['type_accuracy']:.4f}",
        f"Deadline Extraction     : DetF1={d['detection']['f1']:.4f}  RawF1={d['raw_text_token_f1']:.4f}  NormEM(all/dated)={d['normalized_date_exact_match_all']:.4f}/{d['normalized_date_exact_match_dated']:.4f}",
        f"Evidence Grounding      : P={ev['precision']:.4f}  R={ev['recall']:.4f}  F1={ev['f1']:.4f}",
        f"End-to-End              : RelaxedF1={e2e['relaxed_f1']:.4f}  StrictF1={e2e['strict_f1']:.4f}",
        f"Errors                  : missed={err['missed_actions']}  false_det={err['false_detections']}  duplicates={err['duplicate_predictions']}",
    ]
    if "schema_valid_rate" in report:
        lines.append(f"Schema Valid Rate       : {report['schema_valid_rate']:.4f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate action-item predictions against gold annotations.")
    parser.add_argument("--gold-dir", type=Path, default=Path("annotation/dataset/gold"))
    parser.add_argument("--pred-dir", type=Path, default=None, help="Directory with predicted <meeting_id>.json files.")
    parser.add_argument("--pred-jsonl", type=Path, default=None, help="JSONL file with predicted meeting records.")
    parser.add_argument("--split", choices=["train", "val", "test"], default=None)
    parser.add_argument("--splits-file", type=Path, default=Path("data/processed/splits.json"))
    parser.add_argument("--deadline-eval", type=Path, default=None, help="Optional deadline_eval.json path.")
    parser.add_argument("--pred-deadline", type=Path, default=None, help="Optional predictions dir/jsonl for deadline_eval.")
    parser.add_argument("--min-match-score", type=float, default=0.20)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.pred_dir is None and args.pred_jsonl is None:
        print("Provide either --pred-dir or --pred-jsonl.", file=sys.stderr)
        return 2

    allowed_ids: set[str] | None = None
    if args.split is not None:
        splits_data = json.loads(args.splits_file.read_text(encoding="utf-8"))
        allowed_ids = set(splits_data["splits"][args.split])

    gold_docs, _, _ = load_annotations_dir(args.gold_dir, allowed_ids=allowed_ids)
    eval_ids = set(gold_docs.keys())
    if args.pred_dir is not None:
        pred_docs, valid_n, total_n = load_annotations_dir(args.pred_dir, allowed_ids=eval_ids)
    else:
        pred_docs, valid_n, total_n = load_jsonl_predictions(args.pred_jsonl, allowed_ids=eval_ids)

    report = evaluate_corpus(gold_docs, pred_docs, min_match_score=args.min_match_score)
    report["schema_valid_rate"] = round(valid_n / total_n, 4) if total_n else 0.0
    print(format_report(report))

    if args.deadline_eval and args.pred_deadline:
        dl_doc = json.loads(args.deadline_eval.read_text(encoding="utf-8"))
        if args.pred_deadline.is_dir():
            dl_preds, _, _ = load_annotations_dir(args.pred_deadline)
        else:
            dl_preds, _, _ = load_jsonl_predictions(args.pred_deadline)
        dl_report = evaluate_deadline_cases(dl_doc, dl_preds, min_match_score=args.min_match_score)
        report["deadline_benchmark"] = dl_report
        print(
            f"Deadline Eval ({dl_report['cases']} cases): "
            f"DetF1={dl_report['deadline_extraction']['detection']['f1']:.4f}  "
            f"NormEM(dated)={dl_report['deadline_extraction']['normalized_date_exact_match_dated']:.4f}"
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
