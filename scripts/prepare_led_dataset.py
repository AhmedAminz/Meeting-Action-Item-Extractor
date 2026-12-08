"""Build LED-ready train/val/test JSONL files from transcripts, annotations, and splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.build_dataset_splits import extract_series_id
from scripts.generate_silver_proposals import parse_ami_iso_date


def format_transcript(transcript: dict) -> str:
    """Format a meeting transcript with speaker tags, roles, and utterance IDs."""
    iso_date = parse_ami_iso_date(transcript.get("date")) or "UNKNOWN"
    header = f"[MEETING {transcript['meeting_id']} | DATE {iso_date}]"
    lines = [header]
    for u in transcript.get("utterances", []):
        text = (u.get("text") or "").strip()
        if not text:
            continue
        lines.append(f"[{u['utterance_id']} | {u['speaker']} | {u['role']}] {text}")
    return "\n".join(lines)


def load_annotation_sources(gold_dir: Path, pilot_dir: Path, silver_dir: Path) -> dict[str, tuple[str, dict]]:
    """Load annotations with precedence: gold > pilot > silver."""
    sources: dict[str, tuple[str, dict]] = {}
    for path in sorted(silver_dir.glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        sources[doc["meeting_id"]] = ("silver_ami", doc)

    for path in sorted(pilot_dir.rglob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        sources[doc["meeting_id"]] = ("pilot_agent_curated", doc)

    for path in sorted(gold_dir.glob("*.json")):
        if path.name == "deadline_eval.json":
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        sources[doc["meeting_id"]] = ("gold_curated", doc)
    return sources


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare LED seq2seq JSONL splits.")
    parser.add_argument("--splits", type=Path, default=Path("data/processed/splits.json"))
    parser.add_argument("--transcripts-dir", type=Path, default=Path("data/processed/transcripts"))
    parser.add_argument("--gold-dir", type=Path, default=Path("annotation/dataset/gold"))
    parser.add_argument("--pilot-dir", type=Path, default=Path("annotation/pilot/claude_proposals"))
    parser.add_argument("--silver-dir", type=Path, default=Path("annotation/dataset/ai_proposed"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/led_dataset"))
    args = parser.parse_args(argv)

    splits_data = json.loads(args.splits.read_text(encoding="utf-8"))
    sources = load_annotation_sources(args.gold_dir, args.pilot_dir, args.silver_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    counts = {}
    for split_name, meeting_ids in splits_data["splits"].items():
        out_path = args.out_dir / f"{split_name}.jsonl"
        n = 0
        with out_path.open("w", encoding="utf-8") as fh:
            for mid in meeting_ids:
                tpath = args.transcripts_dir / f"{mid}.json"
                if not tpath.exists() or mid not in sources:
                    continue
                transcript = json.loads(tpath.read_text(encoding="utf-8"))
                source_type, ann_doc = sources[mid]
                input_text = format_transcript(transcript)
                target_obj = {"meeting_id": mid, "annotations": ann_doc["annotations"]}
                record = {
                    "meeting_id": mid,
                    "series_id": extract_series_id(mid),
                    "split": split_name,
                    "meeting_date": parse_ami_iso_date(transcript.get("date")),
                    "source_type": source_type,
                    "num_annotations": len(ann_doc["annotations"]),
                    "input_word_count": len(input_text.split()),
                    "input_text": input_text,
                    "target_json": json.dumps(target_obj, ensure_ascii=False),
                }
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                n += 1
        counts[split_name] = n

    print(f"Prepared LED JSONL splits in {args.out_dir}: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
