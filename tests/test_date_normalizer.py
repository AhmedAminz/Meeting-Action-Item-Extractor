"""Unit tests for deterministic date normalization and Baseline B0."""

from __future__ import annotations

import unittest

from src.baselines.rule_baseline import predict_meeting_b0
from src.extractors.date_normalizer import extract_deadline


class TestDateNormalizerAndB0(unittest.TestCase):
    def test_relative_and_decoy_dates(self) -> None:
        self.assertEqual(
            extract_deadline("Send the budget by Thursday", "2025-03-03")["normalized_date"],
            "2025-03-06",
        )
        self.assertEqual(
            extract_deadline("Run usability test in two weeks", "2025-03-03")["normalized_date"],
            "2025-03-17",
        )
        self.assertIsNone(
            extract_deadline("Order samples as soon as possible", "2025-03-03")["normalized_date"],
        )
        self.assertEqual(
            extract_deadline("Check numbers from the February 18 sales report", "2025-03-03")["status"],
            "UNKNOWN",
        )
        self.assertIsNone(
            extract_deadline("Send the CAD file by Friday", None)["normalized_date"],
        )

    def test_b0_meeting_prediction(self) -> None:
        transcript = {
            "meeting_id": "M_TEST",
            "date": "13-12-04",
            "utterances": [
                {"utterance_id": "U0001", "speaker": "A", "participant": "P1", "role": "PM", "da_id": None, "text": "I'll write up the minutes of this meeting."},
                {"utterance_id": "U0002", "speaker": "A", "participant": "P1", "role": "PM", "da_id": None, "text": "Draw your favourite animal on the whiteboard."},
            ],
        }
        pred = predict_meeting_b0(transcript)
        self.assertEqual(len(pred["annotations"]), 1)
        self.assertEqual(pred["annotations"][0]["action_status"], "COMMITTED")
        self.assertEqual(pred["annotations"][0]["assignee"]["participant_ids"], ["A"])


if __name__ == "__main__":
    unittest.main()
