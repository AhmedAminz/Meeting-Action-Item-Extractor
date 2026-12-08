"""Deterministic deadline phrase extraction and ISO date normalization."""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta

import dateparser

WEEKDAYS = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

SAME_DAY_RE = re.compile(
    r"\b("
    r"inbetween now and then|"
    r"in (?:the )?(?:next )?(?:about )?(?:a )?(?:half (?:an )?hour|thirty minutes|ten minutes|\d+ minutes)|"
    r"(?:after|before) lunch|"
    r"(?:by|for|before|at|with) (?:the )?next meeting|"
    r"at the conclusion of our meeting"
    r")\b",
    re.I,
)

OPEN_ENDED_RE = re.compile(
    r"\b("
    r"as soon as possible|asap|"
    r"sometime next (?:week|month)|"
    r"later on in the process|"
    r"once [a-z ]{3,30} is over"
    r")\b",
    re.I,
)

RELATIVE_DAYS_RE = re.compile(
    r"\b(tomorrow(?:\s+(?:morning|afternoon|evening))?|today|tonight|in (\d+|one|two|three|four) weeks?)\b",
    re.I,
)

WEEKDAY_RE = re.compile(
    r"\b((?:by|on|before|next|this)?\s*(?:end of day\s+)?(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday))\b",
    re.I,
)

CALENDAR_DATE_RE = re.compile(
    r"\b((?:by|on|before)\s+(?:\d{4}-\d{2}-\d{2}|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?))\b",
    re.I,
)

DECOY_CONTEXT_RE = re.compile(
    r"\b(from\s+the\s+|last\s+(?:week|month|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|ago)\b",
    re.I,
)

WORD_NUMS = {"one": 1, "two": 2, "three": 3, "four": 4}


def parse_meeting_date(raw_date: str | None) -> date | None:
    """Parse ISO (YYYY-MM-DD) or AMI (DD-MM-YY / DD-MM-YYYY) meeting date."""
    if not raw_date:
        return None
    s = raw_date.strip()
    try:
        return date.fromisoformat(s)
    except ValueError:
        pass
    parts = s.split("-")
    if len(parts) == 3:
        d, m, y = parts
        if len(y) == 2:
            y = f"20{y}"
        try:
            return date(int(y), int(m), int(d))
        except ValueError:
            return None
    return None


def _is_decoy_span(text: str, start: int) -> bool:
    prefix = text[max(0, start - 25) : start + 15]
    return bool(DECOY_CONTEXT_RE.search(prefix))


def extract_deadline(
    text: str,
    meeting_date: str | None,
    inferred: bool = False,
) -> dict:
    """Extract a deadline span and normalize to YYYY-MM-DD when grounded."""
    anchor = parse_meeting_date(meeting_date)
    status = "INFERRED" if inferred else "EXPLICIT"

    m_open = OPEN_ENDED_RE.search(text)
    if m_open:
        return {"raw_text": m_open.group(1), "normalized_date": None, "status": status}

    m_same = SAME_DAY_RE.search(text)
    if m_same:
        return {
            "raw_text": m_same.group(1),
            "normalized_date": anchor.isoformat() if anchor else None,
            "status": status,
        }

    m_cal = CALENDAR_DATE_RE.search(text)
    if m_cal and not _is_decoy_span(text, m_cal.start()):
        raw = m_cal.group(1)
        norm = None
        if anchor:
            stripped = re.sub(r"^(?:by|on|before)\s+", "", raw, flags=re.I)
            parsed = dateparser.parse(
                stripped,
                settings={
                    "RELATIVE_BASE": datetime(anchor.year, anchor.month, anchor.day),
                    "PREFER_DATES_FROM": "future",
                },
            )
            if parsed is not None:
                norm = parsed.date().isoformat()
        return {"raw_text": raw, "normalized_date": norm, "status": status}

    m_rel = RELATIVE_DAYS_RE.search(text)
    if m_rel and not _is_decoy_span(text, m_rel.start()):
        raw = m_rel.group(1)
        norm = None
        if anchor:
            low = raw.lower()
            if low.startswith("tomorrow") or low in {"today", "tonight"}:
                delta = 1 if low.startswith("tomorrow") else 0
                norm = (anchor + timedelta(days=delta)).isoformat()
            elif m_rel.group(2):
                n_str = m_rel.group(2).lower()
                n_weeks = WORD_NUMS.get(n_str) or int(n_str)
                norm = (anchor + timedelta(days=7 * n_weeks)).isoformat()
        return {"raw_text": raw, "normalized_date": norm, "status": status}

    m_wd = WEEKDAY_RE.search(text)
    if m_wd and not _is_decoy_span(text, m_wd.start()):
        raw = m_wd.group(1).strip()
        norm = None
        if anchor:
            wd_name = re.search(r"(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)", raw, re.I)
            if wd_name:
                target_wd = WEEKDAYS[wd_name.group(1).lower()]
                days_ahead = (target_wd - anchor.weekday()) % 7
                if days_ahead == 0 or re.search(r"\bnext\b", raw, re.I):
                    if days_ahead == 0:
                        days_ahead = 7
                norm = (anchor + timedelta(days=days_ahead)).isoformat()
        return {"raw_text": raw, "normalized_date": norm, "status": status}

    return {"raw_text": None, "normalized_date": None, "status": "UNKNOWN"}
