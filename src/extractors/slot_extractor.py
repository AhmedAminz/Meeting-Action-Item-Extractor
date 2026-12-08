"""Rule-based slot extraction for task_text, assignee, and deadline."""

from __future__ import annotations

import re

from src.extractors.date_normalizer import extract_deadline

ROLE_FULL_NAMES = {
    "PM": "Project Manager",
    "ID": "Industrial Designer",
    "UI": "User Interface Designer",
    "ME": "Marketing Expert",
}

ROLE_REGEXES = [
    (re.compile(r"\b(?:industrial\s+designer|I_?D_?)\b", re.I), "ID"),
    (re.compile(r"\b(?:(?:user\s+)?interface\s+(?:designer|specialist)|U_?I_?D?_?)\b", re.I), "UI"),
    (re.compile(r"\b(?:marketing\s+(?:expert|executive|manager)|M_?E_?)\b", re.I), "ME"),
    (re.compile(r"\b(?:project\s+manager|P_?M_?)\b", re.I), "PM"),
]

FILLER_RE = re.compile(r"\b(um+|uh+|you know|sort of|kind of|actually|basically|right|okay)\b,?", re.I)
FIRST_PERSON_RE = re.compile(r"\b(I'll|I will|I'm gonna|I'm going to|I have to|I'd better|I guess I'll)\b", re.I)
GROUP_RE = re.compile(r"\b(we'll|we will|we're gonna|we have to|we need to|everyone|everybody|all of us|you guys|you two)\b", re.I)


def clean_task_text(text: str) -> str:
    """Remove spoken fillers and normalize whitespace without inventing content."""
    cleaned = FILLER_RE.sub("", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.-")
    if not cleaned:
        return text.strip()
    return cleaned[0].upper() + cleaned[1:]


def extract_assignee(
    utterance: dict,
    context_utts: list[dict],
    speaker_map: dict[str, dict],
) -> dict:
    """Infer assignee participants and roles from utterance and local context."""
    text = utterance.get("text", "")
    pids: list[str] = []
    gids: list[str] = []
    roles: list[str] = []
    status = "EXPLICIT"

    # 1. Explicit role mentions in utterance
    for pat, code in ROLE_REGEXES:
        if pat.search(text):
            for spk, info in sorted(speaker_map.items()):
                if info.get("role") == code and spk not in pids:
                    pids.append(spk)
                    gids.append(info["participant"])
                    roles.append(ROLE_FULL_NAMES.get(code, code))

    # 2. First-person commitment
    if not pids and FIRST_PERSON_RE.search(text):
        spk = utterance["speaker"]
        info = speaker_map.get(spk)
        if info:
            pids = [spk]
            gids = [info["participant"]]
            role = info.get("role")
            roles = [ROLE_FULL_NAMES[role]] if role in ROLE_FULL_NAMES else []

    # 3. Group / collective markers
    if not pids and GROUP_RE.search(text):
        if re.search(r"\byou two\b", text, re.I):
            for code in ("ID", "UI"):
                for spk, info in sorted(speaker_map.items()):
                    if info.get("role") == code and spk not in pids:
                        pids.append(spk)
                        gids.append(info["participant"])
                        roles.append(ROLE_FULL_NAMES[code])
            status = "INFERRED"
        else:
            for spk, info in sorted(speaker_map.items()):
                pids.append(spk)
                gids.append(info["participant"])
                role = info.get("role")
                if role in ROLE_FULL_NAMES:
                    roles.append(ROLE_FULL_NAMES[role])
            status = "INFERRED"

    # 4. Fallback: second-person ("you") addressed to previous/next speaker
    if not pids and re.search(r"\byou(?:'re| will| have to| should|'ll)\b", text, re.I):
        for ctx in context_utts:
            if ctx["speaker"] != utterance["speaker"]:
                spk = ctx["speaker"]
                info = speaker_map.get(spk)
                if info:
                    pids = [spk]
                    gids = [info["participant"]]
                    role = info.get("role")
                    roles = [ROLE_FULL_NAMES[role]] if role in ROLE_FULL_NAMES else []
                    status = "INFERRED"
                    break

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


def extract_slots(
    utterance: dict,
    context_utts: list[dict],
    speaker_map: dict[str, dict],
    meeting_date: str | None,
) -> dict:
    """Extract task_text, assignee, and deadline for an action utterance."""
    text = utterance.get("text", "")
    assignee = extract_assignee(utterance, context_utts, speaker_map)

    deadline = extract_deadline(text, meeting_date, inferred=False)
    if deadline["status"] == "UNKNOWN":
        for ctx in context_utts:
            cand = extract_deadline(ctx.get("text", ""), meeting_date, inferred=True)
            if cand["status"] != "UNKNOWN":
                deadline = cand
                break

    return {
        "task_text": clean_task_text(text),
        "assignee": assignee,
        "deadline": deadline,
    }
