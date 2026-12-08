"""Unit tests for Baseline B1 classical ML pipeline."""

from __future__ import annotations

import unittest

from src.baselines.classical_ml import ClassicalActionDetector, extract_training_examples


class TestClassicalMLBaseline(unittest.TestCase):
    def test_fit_and_predict_meeting(self) -> None:
        transcripts = {
            "M1": {
                "meeting_id": "M1",
                "date": "2025-03-03",
                "utterances": [
                    {"utterance_id": "U0001", "speaker": "A", "participant": "P1", "role": "PM", "da_id": None, "text": "Hello everyone, welcome to the meeting."},
                    {"utterance_id": "U0002", "speaker": "B", "participant": "P2", "role": "ID", "da_id": None, "text": "Yeah, good morning."},
                    {"utterance_id": "U0003", "speaker": "A", "participant": "P1", "role": "PM", "da_id": None, "text": "I will write up the meeting minutes and send them out."},
                    {"utterance_id": "U0004", "speaker": "B", "participant": "P2", "role": "ID", "da_id": None, "text": "Maybe we could explore wireless options later."},
                ],
            },
            "M2": {
                "meeting_id": "M2",
                "date": "2025-03-04",
                "utterances": [
                    {"utterance_id": "U0001", "speaker": "A", "participant": "P1", "role": "PM", "da_id": None, "text": "Let's review the slides quickly."},
                    {"utterance_id": "U0002", "speaker": "A", "participant": "P1", "role": "PM", "da_id": None, "text": "I will write the final report by Friday."},
                    {"utterance_id": "U0003", "speaker": "C", "participant": "P3", "role": "ME", "da_id": None, "text": "Maybe we could look into pricing."},
                ],
            },
        }
        annotations = {
            "M1": {
                "meeting_id": "M1",
                "annotations": [
                    {"action_status": "COMMITTED", "evidence": [{"utterance_id": "U0003"}]},
                    {"action_status": "PROPOSED", "evidence": [{"utterance_id": "U0004"}]},
                ],
            },
            "M2": {
                "meeting_id": "M2",
                "annotations": [
                    {"action_status": "COMMITTED", "evidence": [{"utterance_id": "U0002"}]},
                    {"action_status": "PROPOSED", "evidence": [{"utterance_id": "U0003"}]},
                ],
            },
        }
        recs, lbls = extract_training_examples(transcripts, annotations)
        self.assertEqual(len(recs), 7)
        clf = ClassicalActionDetector(model_type="logreg").fit(recs, lbls)
        pred = clf.predict_meeting(transcripts["M1"])
        self.assertEqual(pred["meeting_id"], "M1")
        self.assertTrue(len(pred["annotations"]) >= 1)


if __name__ == "__main__":
    unittest.main()
