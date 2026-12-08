"""Component-level and end-to-end evaluation metrics for action-item extraction."""

from __future__ import annotations

from collections import Counter

from src.eval.matching import (
    evidence_ids,
    greedy_match_items,
    normalize_text,
    pair_similarity,
    token_f1,
)

ACTION_STATUSES = ("COMMITTED", "PROPOSED")
ALL_STATUSES = ("COMMITTED", "PROPOSED", "NON_ACTION")


def _prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _assignee_ids(item: dict) -> set[str]:
    asg = item.get("assignee") or {}
    pids = [str(x) for x in asg.get("participant_ids", []) if x]
    if pids:
        return set(pids)
    return {normalize_text(x) for x in asg.get("roles", []) if x}


def _deadline_norm(item: dict) -> str | None:
    dl = item.get("deadline") or {}
    return dl.get("normalized_date")


def _deadline_present(item: dict) -> bool:
    dl = item.get("deadline") or {}
    return dl.get("status") in {"EXPLICIT", "INFERRED"}


def _deadline_raw(item: dict) -> str | None:
    dl = item.get("deadline") or {}
    return dl.get("raw_text")


def evaluate_corpus(
    gold_by_meeting: dict[str, dict],
    pred_by_meeting: dict[str, dict],
    min_match_score: float = 0.20,
) -> dict:
    """Evaluate predictions against gold annotations across meetings."""
    pos_tp = pos_fp = pos_fn = 0
    duplicate_preds = 0
    missed_actions = 0
    false_detections = 0

    # 3-class confusion matrix: gold -> pred
    conf: dict[str, Counter[str]] = {g: Counter() for g in ALL_STATUSES}

    task_f1_scores: list[float] = []
    task_em_scores: list[float] = []
    asg_em_scores: list[float] = []
    asg_type_scores: list[float] = []
    asg_tp = asg_fp = asg_fn = 0
    ev_tp = ev_fp = ev_fn = 0

    dl_det_tp = dl_det_fp = dl_det_fn = 0
    dl_raw_f1_scores: list[float] = []
    dl_norm_em_all: list[float] = []
    dl_norm_em_dated: list[float] = []

    e2e_relaxed_hits = 0
    e2e_strict_hits = 0
    total_gold_pos = 0
    total_pred_pos = 0

    for mid, gold_doc in sorted(gold_by_meeting.items()):
        pred_doc = pred_by_meeting.get(mid, {"meeting_id": mid, "annotations": []})
        g_all = gold_doc.get("annotations", [])
        p_all = pred_doc.get("annotations", [])

        g_pos = [x for x in g_all if x.get("action_status") in ACTION_STATUSES]
        g_neg = [x for x in g_all if x.get("action_status") == "NON_ACTION"]
        p_pos = [x for x in p_all if x.get("action_status") in ACTION_STATUSES]

        total_gold_pos += len(g_pos)
        total_pred_pos += len(p_pos)

        matches, unm_p, unm_g, dups = greedy_match_items(p_pos, g_pos, min_score=min_match_score)
        pos_tp += len(matches)
        pos_fp += len(unm_p)
        pos_fn += len(unm_g)
        duplicate_preds += dups
        missed_actions += len(unm_g)
        false_detections += len(unm_p)

        # Confusion counts for matched positive pairs and unmatched gold positives.
        for pi, gi, _ in matches:
            p_item = p_pos[pi]
            g_item = g_pos[gi]
            conf[g_item["action_status"]][p_item["action_status"]] += 1

            t_f1 = token_f1(p_item.get("task_text"), g_item.get("task_text"))
            t_em = float(normalize_text(p_item.get("task_text")) == normalize_text(g_item.get("task_text")))
            task_f1_scores.append(t_f1)
            task_em_scores.append(t_em)

            p_asg = _assignee_ids(p_item)
            g_asg = _assignee_ids(g_item)
            asg_em = float(p_asg == g_asg)
            asg_em_scores.append(asg_em)
            asg_type_scores.append(
                float((p_item.get("assignee") or {}).get("type") == (g_item.get("assignee") or {}).get("type"))
            )
            asg_tp += len(p_asg & g_asg)
            asg_fp += len(p_asg - g_asg)
            asg_fn += len(g_asg - p_asg)

            p_ev = evidence_ids(p_item)
            g_ev = evidence_ids(g_item)
            ev_tp += len(p_ev & g_ev)
            ev_fp += len(p_ev - g_ev)
            ev_fn += len(g_ev - p_ev)

            p_dl_pres = _deadline_present(p_item)
            g_dl_pres = _deadline_present(g_item)
            if p_dl_pres and g_dl_pres:
                dl_det_tp += 1
            elif p_dl_pres and not g_dl_pres:
                dl_det_fp += 1
            elif not p_dl_pres and g_dl_pres:
                dl_det_fn += 1

            if g_dl_pres:
                dl_raw_f1_scores.append(token_f1(_deadline_raw(p_item), _deadline_raw(g_item)))
            dl_match = float(_deadline_norm(p_item) == _deadline_norm(g_item) and p_dl_pres == g_dl_pres)
            dl_norm_em_all.append(dl_match)
            if _deadline_norm(g_item) is not None:
                dl_norm_em_dated.append(float(_deadline_norm(p_item) == _deadline_norm(g_item)))

            status_ok = p_item.get("action_status") == g_item.get("action_status")
            if status_ok and t_f1 >= 0.8 and asg_em == 1.0 and dl_match == 1.0:
                e2e_relaxed_hits += 1
            if status_ok and t_em == 1.0 and asg_em == 1.0 and dl_match == 1.0:
                e2e_strict_hits += 1

        for gi in unm_g:
            conf[g_pos[gi]["action_status"]]["NON_ACTION"] += 1

        # Hard-negative NON_ACTION tracking: any unmatched positive prediction that overlaps a gold NON_ACTION
        # is a false positive against NON_ACTION; otherwise the hard negative was correctly rejected.
        unmatched_p_items = [p_pos[i] for i in unm_p]
        claimed_neg_preds: set[int] = set()
        for g_item in g_neg:
            best_pi = None
            best_sc = 0.0
            for idx, p_item in enumerate(unmatched_p_items):
                if idx in claimed_neg_preds:
                    continue
                sc = pair_similarity(p_item, g_item)
                if sc >= min_match_score and sc > best_sc:
                    best_sc = sc
                    best_pi = idx
            if best_pi is not None:
                claimed_neg_preds.add(best_pi)
                conf["NON_ACTION"][unmatched_p_items[best_pi]["action_status"]] += 1
            else:
                conf["NON_ACTION"]["NON_ACTION"] += 1

    # Per-class metrics from confusion matrix
    per_class: dict[str, dict[str, float | int]] = {}
    supported_classes: list[str] = []
    for cls in ALL_STATUSES:
        tp = conf[cls][cls]
        fp = sum(conf[g][cls] for g in ALL_STATUSES if g != cls)
        fn = sum(conf[cls][p] for p in ALL_STATUSES if p != cls)
        per_class[cls] = _prf(tp, fp, fn)
        if (tp + fn) > 0:
            supported_classes.append(cls)
    macro_f1 = (
        round(sum(per_class[c]["f1"] for c in supported_classes) / len(supported_classes), 4)
        if supported_classes
        else 0.0
    )

    matched_n = len(task_f1_scores)
    e2e_relaxed_prec = e2e_relaxed_hits / total_pred_pos if total_pred_pos else 0.0
    e2e_relaxed_rec = e2e_relaxed_hits / total_gold_pos if total_gold_pos else 0.0
    e2e_relaxed_f1 = (
        2 * e2e_relaxed_prec * e2e_relaxed_rec / (e2e_relaxed_prec + e2e_relaxed_rec)
        if (e2e_relaxed_prec + e2e_relaxed_rec)
        else 0.0
    )

    e2e_strict_prec = e2e_strict_hits / total_pred_pos if total_pred_pos else 0.0
    e2e_strict_rec = e2e_strict_hits / total_gold_pos if total_gold_pos else 0.0
    e2e_strict_f1 = (
        2 * e2e_strict_prec * e2e_strict_rec / (e2e_strict_prec + e2e_strict_rec)
        if (e2e_strict_prec + e2e_strict_rec)
        else 0.0
    )

    return {
        "counts": {
            "meetings": len(gold_by_meeting),
            "gold_actions": total_gold_pos,
            "pred_actions": total_pred_pos,
            "matched_actions": matched_n,
        },
        "action_detection_binary": _prf(pos_tp, pos_fp, pos_fn),
        "classification_3class": {
            "per_class": per_class,
            "macro_f1": macro_f1,
            "confusion_matrix": {g: {p: conf[g][p] for p in ALL_STATUSES} for g in ALL_STATUSES},
        },
        "task_extraction": {
            "token_f1": round(sum(task_f1_scores) / matched_n, 4) if matched_n else 0.0,
            "exact_match": round(sum(task_em_scores) / matched_n, 4) if matched_n else 0.0,
        },
        "assignee_identification": {
            "participant_micro": _prf(asg_tp, asg_fp, asg_fn),
            "set_exact_match": round(sum(asg_em_scores) / matched_n, 4) if matched_n else 0.0,
            "type_accuracy": round(sum(asg_type_scores) / matched_n, 4) if matched_n else 0.0,
        },
        "deadline_extraction": {
            "detection": _prf(dl_det_tp, dl_det_fp, dl_det_fn),
            "raw_text_token_f1": round(sum(dl_raw_f1_scores) / len(dl_raw_f1_scores), 4)
            if dl_raw_f1_scores
            else 0.0,
            "normalized_date_exact_match_all": round(sum(dl_norm_em_all) / len(dl_norm_em_all), 4)
            if dl_norm_em_all
            else 0.0,
            "normalized_date_exact_match_dated": round(sum(dl_norm_em_dated) / len(dl_norm_em_dated), 4)
            if dl_norm_em_dated
            else 0.0,
        },
        "evidence_grounding": _prf(ev_tp, ev_fp, ev_fn),
        "end_to_end": {
            "relaxed_f1": round(e2e_relaxed_f1, 4),
            "relaxed_precision": round(e2e_relaxed_prec, 4),
            "relaxed_recall": round(e2e_relaxed_rec, 4),
            "strict_f1": round(e2e_strict_f1, 4),
            "strict_precision": round(e2e_strict_prec, 4),
            "strict_recall": round(e2e_strict_rec, 4),
        },
        "errors": {
            "missed_actions": missed_actions,
            "false_detections": false_detections,
            "duplicate_predictions": duplicate_preds,
        },
    }


def evaluate_deadline_cases(
    deadline_eval_doc: dict,
    pred_by_meeting: dict[str, dict],
    min_match_score: float = 0.20,
) -> dict:
    """Evaluate deadline detection and normalization on curated deadline_eval.json."""
    gold_by_meeting = {
        case["meeting_id"]: {"meeting_id": case["meeting_id"], "annotations": case["annotations"]}
        for case in deadline_eval_doc.get("cases", [])
    }
    res = evaluate_corpus(gold_by_meeting, pred_by_meeting, min_match_score=min_match_score)
    return {
        "cases": len(gold_by_meeting),
        "action_detection_binary": res["action_detection_binary"],
        "deadline_extraction": res["deadline_extraction"],
    }
