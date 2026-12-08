"""Generate schema-valid silver (AI-proposed) action-item JSONs from AMI candidates."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROLE_FULL_NAMES = {
    "PM": "Project Manager",
    "ID": "Industrial Designer",
    "UI": "User Interface Designer",
    "ME": "Marketing Expert",
}

ROLE_PATTERNS = [
    (re.compile(r"\bindustrial\s+designer\b", re.I), "ID"),
    (re.compile(r"\b(?:user\s+)?interface\s+(?:designer|specialist)\b", re.I), "UI"),
    (re.compile(r"\bmarketing\s+(?:expert|executive|manager)\b", re.I), "ME"),
    (re.compile(r"\bproject\s+manager\b", re.I), "PM"),
]

SAME_DAY_DEADLINE_RE = re.compile(
    r"\b(by the next meeting|for the next meeting|in thirty minutes|in \d+ minutes|after lunch|inbetween now and then)\b",
    re.I,
)
OPEN_DEADLINE_RE = re.compile(
    r"\b(as soon as possible|later on in the process|later on)\b",
    re.I,
)
HARD_NEG_RE = re.compile(
    r"\b(draw your favourite animal|whiteboard|plug me in|next slide|let's use|we should make it|could be more)\b",
    re.I,
)


def parse_ami_iso_date(raw_date: str | None) -> str | None:
    """Convert AMI DD-MM-YY or DD-MM-YYYY date string to ISO YYYY-MM-DD."""
    if not raw_date:
        return None
    parts = raw_date.strip().split("-")
    if len(parts) != 3:
        return None
    day, month, year = parts
    if len(year) == 2:
        year = f"20{year}"
    if len(year) == 4 and len(month) == 2 and len(day) == 2:
        return f"{year}-{month}-{day}"
    return None


def resolve_role_speakers(summary: str, linked_utts: list[dict], speaker_info: dict[str, dict]) -> dict:
    """Resolve assignee fields conservatively from role mentions or utterance speaker."""
    matched_roles: list[str] = []
    for pat, code in ROLE_PATTERNS:
        if pat.search(summary) and code not in matched_roles:
            matched_roles.append(code)

    pids: list[str] = []
    gids: list[str] = []
    roles: list[str] = []
    status = "EXPLICIT"

    if matched_roles:
        for code in matched_roles:
            for spk, info in sorted(speaker_info.items()):
                if info["role"] == code and spk not in pids:
                    pids.append(spk)
                    gids.append(info["participant"])
                    roles.append(ROLE_FULL_NAMES.get(code, code))
    elif linked_utts and re.match(r"^\s*(?:I'll|I will|I'm going to|I gonna)\b", linked_utts[0]["text"], re.I):
        spk = linked_utts[0]["speaker"]
        info = speaker_info.get(spk)
        if info:
            pids = [spk]
            gids = [info["participant"]]
            roles = [ROLE_FULL_NAMES.get(info["role"], info["role"])]
            status = "INFERRED"

    if not pids:
        return {
            "participant_ids": [],
            "global_ids": [],
            "roles": [],
            "names": [],
            "type": "UNKNOWN",
            "status": "UNKNOWN",
        }

    return {
        "participant_ids": pids,
        "global_ids": gids,
        "roles": roles,
        "names": [],
        "type": "INDIVIDUAL" if len(pids) == 1 else "GROUP",
        "status": status,
    }


def extract_deadline(summary: str, linked_utts: list[dict], iso_date: str | None) -> dict:
    """Extract conservative deadline phrase from linked utterances or summary."""
    combined = " ".join([summary] + [u["text"] for u in linked_utts])
    m_same = SAME_DAY_DEADLINE_RE.search(combined)
    if m_same:
        return {
            "raw_text": m_same.group(1),
            "normalized_date": iso_date,
            "status": "INFERRED",
        }
    m_open = OPEN_DEADLINE_RE.search(combined)
    if m_open:
        return {
            "raw_text": m_open.group(1),
            "normalized_date": None,
            "status": "EXPLICIT",
        }
    return {"raw_text": None, "normalized_date": None, "status": "UNKNOWN"}


def build_silver_for_meeting(transcript_path: Path, candidates_path: Path) -> dict:
    """Construct schema-valid silver proposals for a single meeting."""
    transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    candidates = json.loads(candidates_path.read_text(encoding="utf-8"))
    mid = transcript["meeting_id"]
    iso_date = parse_ami_iso_date(transcript.get("date"))
    utts = transcript.get("utterances", [])
    by_id = {u["utterance_id"]: u for u in utts}
    idx_by_id = {u["utterance_id"]: i for i, u in enumerate(utts)}

    speaker_info: dict[str, dict] = {}
    for u in utts:
        speaker_info.setdefault(u["speaker"], {"participant": u["participant"], "role": u["role"]})

    annotations: list[dict] = []
    used_uids: set[str] = set()
    counter = 1

    for cand in candidates:
        linked_ids = [uid for uid in cand.get("linked_utterances", []) if uid in by_id]
        if not linked_ids:
            continue
        linked_ids = sorted(set(linked_ids), key=lambda x: idx_by_id[x])
        linked_utts = [by_id[uid] for uid in linked_ids]
        used_uids.update(linked_ids)

        # Include immediate acceptance turn if next utterance is an assent/understanding from another speaker.
        last_idx = idx_by_id[linked_ids[-1]]
        ev_ids = list(linked_ids)
        if last_idx + 1 < len(utts):
            nxt = utts[last_idx + 1]
            if nxt["da"] in {"ass", "und"} and nxt["speaker"] != by_id[linked_ids[-1]]["speaker"]:
                ev_ids.append(nxt["utterance_id"])
                used_uids.add(nxt["utterance_id"])

        summary = (cand.get("summary") or "").strip().rstrip(".")
        if not summary:
            continue

        assignee = resolve_role_speakers(summary, linked_utts, speaker_info)
        deadline = extract_deadline(summary, linked_utts, iso_date)
        annotations.append(
            {
                "action_id": f"A{counter:03d}",
                "action_status": "COMMITTED",
                "task_text": summary,
                "assignee": assignee,
                "deadline": deadline,
                "evidence": [
                    {
                        "utterance_id": uid,
                        "speaker_id": by_id[uid]["speaker"],
                        "da_id": by_id[uid]["da_id"],
                    }
                    for uid in ev_ids
                ],
                "uncertainty_notes": "Silver proposal derived from AMI <actions> + summlink; requires human review.",
                "needs_review": True,
            }
        )
        counter += 1

    # Mine up to 2 unlinked hard-negative NON_ACTION candidates for contrastive coverage.
    neg_added = 0
    for u in utts:
        if neg_added >= 2:
            break
        if u["utterance_id"] in used_uids:
            continue
        if u["da"] in {"sug", "off"} and HARD_NEG_RE.search(u["text"]) and len(u["text"].split()) >= 5:
            annotations.append(
                {
                    "action_id": f"A{counter:03d}",
                    "action_status": "NON_ACTION",
                    "task_text": u["text"].strip(),
                    "assignee": {
                        "participant_ids": [],
                        "global_ids": [],
                        "roles": [],
                        "names": [],
                        "type": "UNKNOWN",
                        "status": "UNKNOWN",
                    },
                    "deadline": {"raw_text": None, "normalized_date": None, "status": "UNKNOWN"},
                    "evidence": [
                        {
                            "utterance_id": u["utterance_id"],
                            "speaker_id": u["speaker"],
                            "da_id": u["da_id"],
                        }
                    ],
                    "uncertainty_notes": "Hard negative silver candidate mined from unlinked sug/off turn.",
                    "needs_review": True,
                }
            )
            counter += 1
            neg_added += 1

    return {"meeting_id": mid, "annotations": annotations}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate silver proposals across all processed AMI meetings.")
    parser.add_argument("--transcripts-dir", type=Path, default=Path("data/processed/transcripts"))
    parser.add_argument("--candidates-dir", type=Path, default=Path("data/processed/candidates"))
    parser.add_argument("--out-dir", type=Path, default=Path("annotation/dataset/ai_proposed"))
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    built = 0
    total_records = 0
    for tpath in sorted(args.transcripts_dir.glob("*.json")):
        cpath = args.candidates_dir / tpath.name
        if not cpath.exists():
            continue
        doc = build_silver_for_meeting(tpath, cpath)
        (args.out_dir / tpath.name).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        built += 1
        total_records += len(doc["annotations"])

    print(f"Generated {built} silver proposal files ({total_records} total records) in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
