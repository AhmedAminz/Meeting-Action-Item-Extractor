"""Baseline B0: Rule/heuristic action-item detector paired with deterministic slot extraction."""

from __future__ import annotations

import re

from src.extractors.slot_extractor import extract_slots

COMMITTED_RE = re.compile(
    r"\b("
    r"I'll|I will|I'm gonna|I'm going to|I'd better|"
    r"(?:you|you're|we're|we are)\s+(?:gonna|going to)\s+(?:be\s+)?(?:work|working|look|looking|prepare|write|fill|do)|"
    r"(?:will|has to|have to|is going to|is supposed to|should)\s+(?:work|look|prepare|write|fill|research|come up|present|put|send|take a look|finish|complete)|"
    r"write (?:up )?(?:the |some )?(?:minutes|final report|end report|report)|"
    r"put (?:the )?minutes|send (?:you )?the minutes|"
    r"fill (?:in|out) (?:the |your )?(?:final )?questionnaire"
    r")\b",
    re.I,
)

PROPOSED_RE = re.compile(
    r"\b("
    r"maybe (?:we|you) (?:could|should|can)|"
    r"we (?:could|might) (?:try|look|consider|ask|produce)|"
    r"I suggest|"
    r"I could (?:check|speak|recommend|coordinate)|"
    r"pending some more research|"
    r"something (?:to|you may have to) (?:look into|think about|consider)"
    r")\b",
    re.I,
)

NEGATIVE_FILTER_RE = re.compile(
    r"\b("
    r"draw your favourite animal|whiteboard|plug me in|next slide|previous slide|"
    r"stay here|leave the microphones|get my bus|drinks|celebrate|"
    r"if we (?:choose|use|go for)|in the email|personal coach|specific instructions will be sent"
    r")\b",
    re.I,
)


def classify_utterance_b0(text: str) -> str:
    """Classify a single utterance into COMMITTED, PROPOSED, or NON_ACTION."""
    if not text or len(text.split()) < 4:
        return "NON_ACTION"
    if NEGATIVE_FILTER_RE.search(text):
        return "NON_ACTION"
    if PROPOSED_RE.search(text):
        return "PROPOSED"
    if COMMITTED_RE.search(text):
        return "COMMITTED"
    return "NON_ACTION"


def predict_meeting_b0(transcript: dict) -> dict:
    """Run Baseline B0 end-to-end on a normalized meeting transcript."""
    utts = transcript.get("utterances", [])
    meeting_date = transcript.get("date")
    speaker_map: dict[str, dict] = {}
    for u in utts:
        speaker_map.setdefault(
            u["speaker"],
            {"participant": u.get("participant", u["speaker"]), "role": u.get("role")},
        )

    annotations: list[dict] = []
    last_emit_idx: dict[tuple[str, tuple[str, ...]], int] = {}
    counter = 1

    for idx, u in enumerate(utts):
        status = classify_utterance_b0(u.get("text", ""))
        if status == "NON_ACTION":
            continue

        lo = max(0, idx - 3)
        hi = min(len(utts), idx + 4)
        ctx = [utts[j] for j in range(lo, hi) if j != idx]
        slots = extract_slots(u, ctx, speaker_map, meeting_date)

        dedup_key = (status, tuple(sorted(slots["assignee"]["participant_ids"])))
        if dedup_key in last_emit_idx and (idx - last_emit_idx[dedup_key]) <= 4:
            continue
        last_emit_idx[dedup_key] = idx

        annotations.append(
            {
                "action_id": f"A{counter:03d}",
                "action_status": status,
                "task_text": slots["task_text"],
                "assignee": slots["assignee"],
                "deadline": slots["deadline"],
                "evidence": [
                    {
                        "utterance_id": u["utterance_id"],
                        "speaker_id": u["speaker"],
                        "da_id": u.get("da_id"),
                    }
                ],
                "uncertainty_notes": "Predicted by rule baseline B0.",
                "needs_review": False,
            }
        )
        counter += 1

    return {"meeting_id": transcript["meeting_id"], "annotations": annotations}
