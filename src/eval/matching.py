"""Alignment and similarity helpers for matching predicted and gold action items."""

from __future__ import annotations

import re
import string
from collections import Counter

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def normalize_text(text: str | None) -> str:
    """Lowercase, strip punctuation, and collapse whitespace."""
    if not text:
        return ""
    cleaned = text.lower().translate(_PUNCT_TABLE)
    return re.sub(r"\s+", " ", cleaned).strip()


def token_f1(pred: str | None, gold: str | None) -> float:
    """Compute bag-of-tokens F1 between normalized strings."""
    p_toks = normalize_text(pred).split()
    g_toks = normalize_text(gold).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = sum((Counter(p_toks) & Counter(g_toks)).values())
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec = common / len(g_toks)
    return 2 * prec * rec / (prec + rec)


def evidence_ids(item: dict) -> set[str]:
    """Extract utterance_id set from an annotation record."""
    return {ev["utterance_id"] for ev in item.get("evidence", []) if ev.get("utterance_id")}


def set_jaccard(a: set[str], b: set[str]) -> float:
    """Compute Jaccard similarity between two string sets."""
    if not a and not b:
        return 0.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def pair_similarity(pred: dict, gold: dict) -> float:
    """Score similarity between a predicted record and a gold record."""
    ev_sim = set_jaccard(evidence_ids(pred), evidence_ids(gold))
    txt_sim = token_f1(pred.get("task_text"), gold.get("task_text"))
    if ev_sim > 0.0:
        return 0.7 * ev_sim + 0.3 * txt_sim
    return 0.5 * txt_sim


def greedy_match_items(
    preds: list[dict],
    golds: list[dict],
    min_score: float = 0.20,
) -> tuple[list[tuple[int, int, float]], list[int], list[int], int]:
    """Greedily match predicted items to gold items 1-to-1.

    Returns (matches, unmatched_pred_indices, unmatched_gold_indices, duplicate_preds).
    duplicate_preds counts extra predictions whose best gold overlap >= min_score
    even though that gold item was already claimed by a higher-scoring prediction.
    """
    candidates: list[tuple[float, int, int]] = []
    for pi, p in enumerate(preds):
        for gi, g in enumerate(golds):
            score = pair_similarity(p, g)
            if score >= min_score:
                candidates.append((score, pi, gi))

    candidates.sort(key=lambda x: x[0], reverse=True)
    used_p: set[int] = set()
    used_g: set[int] = set()
    matches: list[tuple[int, int, float]] = []

    for score, pi, gi in candidates:
        if pi in used_p or gi in used_g:
            continue
        used_p.add(pi)
        used_g.add(gi)
        matches.append((pi, gi, score))

    unmatched_p = [i for i in range(len(preds)) if i not in used_p]
    unmatched_g = [i for i in range(len(golds)) if i not in used_g]

    duplicate_preds = 0
    for pi in unmatched_p:
        if any(pair_similarity(preds[pi], golds[gi]) >= min_score for gi in used_g):
            duplicate_preds += 1

    return matches, unmatched_p, unmatched_g, duplicate_preds
