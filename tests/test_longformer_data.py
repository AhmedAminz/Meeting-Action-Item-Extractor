"""Unit tests for Longformer chunked dataset construction."""

from __future__ import annotations

import unittest

from src.baselines.longformer_data import UTT_TOKEN, build_meeting_chunks, load_longformer_tokenizer


class TestLongformerData(unittest.TestCase):
    def test_chunk_packing_and_global_attention(self) -> None:
        tok = load_longformer_tokenizer(local_files_only=True)
        utt_id = tok.convert_tokens_to_ids(UTT_TOKEN)
        transcript = {
            "meeting_id": "M_LF",
            "date": "2025-03-03",
            "utterances": [
                {"utterance_id": f"U{i:04d}", "speaker": "A", "role": "PM", "text": f"Turn {i} discussing design work and minutes."}
                for i in range(1, 25)
            ],
        }
        ann = {
            "meeting_id": "M_LF",
            "annotations": [
                {"action_status": "COMMITTED", "evidence": [{"utterance_id": "U0010"}]},
                {"action_status": "PROPOSED", "evidence": [{"utterance_id": "U0020"}]},
            ],
        }
        chunks = build_meeting_chunks(transcript, tok, max_length=128, stride_utts=2, annotation_doc=ann)
        self.assertGreater(len(chunks), 1)
        for ch in chunks:
            self.assertLessEqual(len(ch["input_ids"]), 128)
            self.assertEqual(ch["global_attention_mask"][0], 1)
            self.assertEqual(len(ch["utt_positions"]), len(ch["utt_ids"]))
            self.assertEqual(len(ch["utt_positions"]), len(ch["labels"]))
            for pos in ch["utt_positions"]:
                self.assertEqual(ch["input_ids"][pos], utt_id)
                self.assertEqual(ch["global_attention_mask"][pos], 1)

        all_lbls = {uid: lbl for ch in chunks for uid, lbl in zip(ch["utt_ids"], ch["labels"])}
        self.assertEqual(all_lbls["U0010"], 1)
        self.assertEqual(all_lbls["U0020"], 2)


if __name__ == "__main__":
    unittest.main()
