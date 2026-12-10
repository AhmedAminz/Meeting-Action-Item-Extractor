"""Unit tests for B2 Longformer classifier assembly and class weighting."""

from __future__ import annotations

import unittest

from src.baselines.longformer_classifier import compute_class_weights, probs_to_meeting_annotation


class TestLongformerClassifier(unittest.TestCase):
    def test_class_weights_and_assembly(self) -> None:
        chunks = [
            {"labels": [0, 0, 0, 1, 1]},
            {"labels": [0, 0, 0, 2]},
        ]
        w = compute_class_weights(chunks)
        self.assertEqual(len(w), 3)
        self.assertGreater(float(w[2]), float(w[1]))

        transcript = {
            "meeting_id": "M_B2",
            "date": "2025-03-03",
            "utterances": [
                {"utterance_id": "U0001", "speaker": "A", "participant": "P1", "role": "PM", "da_id": None, "text": "Yeah."},
                {"utterance_id": "U0002", "speaker": "A", "participant": "P1", "role": "PM", "da_id": None, "text": "I will write the final report by Friday."},
                {"utterance_id": "U0003", "speaker": "B", "participant": "P2", "role": "ID", "da_id": None, "text": "Maybe we could look into wireless later."},
            ],
        }
        probs = {
            "U0001": [0.9, 0.05, 0.05],
            "U0002": [0.1, 0.85, 0.05],
            "U0003": [0.2, 0.10, 0.70],
        }
        doc = probs_to_meeting_annotation(transcript, probs, pos_threshold=0.60)
        self.assertEqual(len(doc["annotations"]), 2)
        self.assertEqual(doc["annotations"][0]["action_status"], "COMMITTED")
        self.assertEqual(doc["annotations"][0]["deadline"]["normalized_date"], "2025-03-07")
        self.assertEqual(doc["annotations"][1]["action_status"], "PROPOSED")


if __name__ == "__main__":
    unittest.main()
