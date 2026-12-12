"""Build leakage-free, meeting-series-grouped train/val/test splits for AMI."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

SEEN_TO_SPLIT = {
    "training": "train",
    "development": "val",
    "evaluation": "test",
}


def extract_series_id(meeting_id: str) -> str:
    """Map session ID (e.g. ES2002a -> ES2002, IB4003 -> IB4003) to its series."""
    if len(meeting_id) >= 2 and meeting_id[-1].isalpha() and meeting_id[-2].isdigit():
        return meeting_id[:-1]
    return meeting_id


def load_seen_types(meetings_xml: Path | None) -> dict[str, str | None]:
    """Load official AMI seen_type attributes keyed by observation ID."""
    if meetings_xml is None or not meetings_xml.exists():
        return {}
    root = ET.parse(meetings_xml).getroot()
    return {m.get("observation"): m.get("seen_type") for m in root.iter("meeting") if m.get("observation")}


def fallback_split(series_id: str) -> str:
    """Deterministic hash-based 80/10/10 series split when seen_type is unavailable."""
    bucket = int(hashlib.md5(series_id.encode("utf-8")).hexdigest(), 16) % 10
    if bucket < 8:
        return "train"
    return "val" if bucket == 8 else "test"


def build_splits(
    index_csv: Path,
    meetings_xml: Path | None,
    heldout_test_series: set[str] | None = None,
) -> dict:
    """Group meetings by series and assign each series to a single split."""
    seen_map = load_seen_types(meetings_xml)
    heldout_test_series = heldout_test_series or set()
    rows = list(csv.DictReader(index_csv.open(encoding="utf-8")))

    series_meetings: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        mid = row["meeting_id"]
        sid = extract_series_id(mid)
        series_meetings[sid].append(row)

    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    series_map: dict[str, dict] = {}
    meeting_to_split: dict[str, str] = {}

    for sid, mrows in sorted(series_meetings.items()):
        seen_vals = {seen_map.get(r["meeting_id"]) for r in mrows}
        non_null_seen = [v for v in seen_vals if v is not None]
        if sid in heldout_test_series:
            split = "test"
            reason = "heldout_human_verified_test"
        elif len(non_null_seen) == 1 and non_null_seen[0] in SEEN_TO_SPLIT:
            split = SEEN_TO_SPLIT[non_null_seen[0]]
            reason = f"ami_seen_type:{non_null_seen[0]}"
        elif meetings_xml is not None and meetings_xml.exists() and not non_null_seen:
            split = "test"
            reason = "ami_seen_type:unassigned_heldout"
        else:
            split = fallback_split(sid)
            reason = "deterministic_series_hash"

        mids = sorted(r["meeting_id"] for r in mrows)
        splits[split].extend(mids)
        for mid in mids:
            meeting_to_split[mid] = split
        series_map[sid] = {
            "split": split,
            "reason": reason,
            "meetings": mids,
            "utterances": sum(int(r["utterances"]) for r in mrows),
            "ami_action_sentences": sum(int(r["ami_action_sentences"]) for r in mrows),
        }

    for k in splits:
        splits[k].sort()

    return {
        "strategy": "series_grouped_no_leakage",
        "counts": {k: len(v) for k, v in splits.items()},
        "splits": splits,
        "meeting_to_split": meeting_to_split,
        "series": series_map,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build series-grouped dataset splits.")
    parser.add_argument("--index-csv", type=Path, default=Path("data/processed/index.csv"))
    parser.add_argument("--meetings-xml", type=Path, default=None)
    parser.add_argument("--test-manifest", type=Path, default=Path("human-verified-for-test/TEST_SPLIT.json"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/splits.json"))
    args = parser.parse_args(argv)

    heldout: set[str] = set()
    if args.test_manifest.exists():
        heldout = set(json.loads(args.test_manifest.read_text(encoding="utf-8")).get("series", []))

    payload = build_splits(args.index_csv, args.meetings_xml, heldout_test_series=heldout)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}: {payload['counts']} (heldout={sorted(heldout)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
