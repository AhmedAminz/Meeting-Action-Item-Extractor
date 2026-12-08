"""Unit tests for the action-item evaluation harness."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.eval.metrics import evaluate_corpus, evaluate_deadline_cases


def _item(
    aid: str,
    status: str,
    task: str,
    pids: list[str],
    dl_raw: str | None = None,
    dl_norm: str | None = None,
    dl_status: str = "UNKNOWN",
    uids: list[str] | None = None,
) -> dict:
    return {
        "action_id": aid,
        "action_status": status,
        "task_text": task,
        "assignee": {
            "participant_ids": pids,
            "global_ids": pids,
            "roles": [],
            "names": [],
            "type": "INDIVIDUAL" if len(pids) == 1 else ("GROUP" if len(pids) >= 2 else "UNKNOWN"),
            "status": "EXPLICIT" if pids else "UNKNOWN",
        },
        "deadline": {"raw_text": dl_raw, "normalized_date": dl_norm, "status": dl_status},
        "evidence": [{"utterance_id": u, "speaker_id": "A", "da_id": None} for u in (uids or ["U0001"])],
        "uncertainty_notes": None,
        "needs_review": False,
    }


class TestEvalHarness(unittest.TestCase):
    def test_perfect_match_scores_one(self) -> None:
        gold = {
            "M1": {
                "meeting_id": "M1",
                "annotations": [
                    _item("A001", "COMMITTED", "Send the budget report", ["B"], "by Friday", "2025-03-07", "EXPLICIT", ["U0010", "U0011"]),
                    _item("A002", "PROPOSED", "Look into wireless range", ["D"], uids=["U0020"]),
                    _item("A003", "NON_ACTION", "Draw an animal on whiteboard", [], None, None, "UNKNOWN", ["U0003"]),
                ],
            }
        }
        res = evaluate_corpus(gold, gold)
        self.assertEqual(res["action_detection_binary"]["f1"], 1.0)
        self.assertEqual(res["classification_3class"]["macro_f1"], 1.0)
        self.assertEqual(res["task_extraction"]["exact_match"], 1.0)
        self.assertEqual(res["assignee_identification"]["set_exact_match"], 1.0)
        self.assertEqual(res["deadline_extraction"]["normalized_date_exact_match_dated"], 1.0)
        self.assertEqual(res["end_to_end"]["strict_f1"], 1.0)
        self.assertEqual(res["errors"], {"missed_actions": 0, "false_detections": 0, "duplicate_predictions": 0})

    def test_hard_negative_confusion_and_duplicates(self) -> None:
        gold = {
            "M1": {
                "meeting_id": "M1",
                "annotations": [
                    _item("A001", "COMMITTED", "Prepare design slides", ["C"], uids=["U0050"]),
                    _item("A002", "NON_ACTION", "Draw favourite animal", [], uids=["U0010"]),
                ],
            }
        }
        pred = {
            "M1": {
                "meeting_id": "M1",
                "annotations": [
                    _item("A001", "COMMITTED", "Prepare design slides", ["C"], uids=["U0050"]),
                    _item("A002", "COMMITTED", "Prepare design slides", ["C"], uids=["U0050"]),
                    _item("A003", "COMMITTED", "Draw favourite animal", ["B"], uids=["U0010"]),
                ],
            }
        }
        res = evaluate_corpus(gold, pred)
        self.assertEqual(res["errors"]["duplicate_predictions"], 1)
        self.assertEqual(res["errors"]["false_detections"], 2)
        self.assertEqual(res["classification_3class"]["confusion_matrix"]["NON_ACTION"]["COMMITTED"], 1)

    def test_empty_predictions(self) -> None:
        gold = {"M1": {"meeting_id": "M1", "annotations": [_item("A001", "PROPOSED", "Check costs", ["D"], uids=["U0020"])]}}
        res = evaluate_corpus(gold, {})
        self.assertEqual(res["action_detection_binary"]["f1"], 0.0)
        self.assertEqual(res["errors"]["missed_actions"], 1)

    def test_deadline_eval_self_check(self) -> None:
        dl_path = Path("annotation/dataset/gold/deadline_eval.json")
        if dl_path.exists():
            dl_doc = json.loads(dl_path.read_text(encoding="utf-8"))
            preds = {c["meeting_id"]: {"meeting_id": c["meeting_id"], "annotations": c["annotations"]} for c in dl_doc["cases"]}
            res = evaluate_deadline_cases(dl_doc, preds)
            self.assertEqual(res["cases"], 10)
            self.assertEqual(res["deadline_extraction"]["normalized_date_exact_match_dated"], 1.0)


if __name__ == "__main__":
    unittest.main()
