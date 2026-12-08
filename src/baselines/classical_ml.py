"""Baseline B1: Utterance-window TF-IDF + Logistic Regression / Linear SVM."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from src.extractors.slot_extractor import extract_slots

BACKCHANNEL_RE = re.compile(r"^(?:yeah|yep|yes|okay|ok|right|sure|mm-?hmm|uh-huh|no|nope|alright)\.?$", re.I)


def build_utterance_record(utts: list[dict], idx: int) -> dict:
    """Build text, 2-turn context window, and structural features for utterance idx."""
    u = utts[idx]
    n = len(utts)
    ctx_parts = []
    for j in range(max(0, idx - 2), min(n, idx + 3)):
        if j == idx:
            continue
        t = (utts[j].get("text") or "").strip()
        if t:
            ctx_parts.append(t)

    text = (u.get("text") or "").strip()
    role = u.get("role") or ""
    return {
        "target_text": text,
        "context_text": " ".join(ctx_parts),
        "rel_pos": idx / max(1, n - 1),
        "word_len": min(len(text.split()), 60) / 60.0,
        "is_pm": 1.0 if role == "PM" else 0.0,
        "has_q": 1.0 if "?" in text else 0.0,
    }


def extract_training_examples(
    transcripts_by_id: dict[str, dict],
    annotations_by_id: dict[str, dict],
) -> tuple[list[dict], list[str]]:
    """Extract utterance-level labeled examples from transcripts and annotations."""
    features: list[dict] = []
    labels: list[str] = []

    for mid in sorted(transcripts_by_id):
        if mid not in annotations_by_id:
            continue
        utts = transcripts_by_id[mid].get("utterances", [])
        ann_items = annotations_by_id[mid].get("annotations", [])

        # Map utterance_id -> status, skipping short backchannels inside multi-utterance evidence
        uid_label: dict[str, str] = {}
        for item in ann_items:
            st = item["action_status"]
            if st not in {"COMMITTED", "PROPOSED"}:
                continue
            evs = item.get("evidence", [])
            for ev in evs:
                uid = ev["utterance_id"]
                uid_label.setdefault(uid, st)

        for idx, u in enumerate(utts):
            text = (u.get("text") or "").strip()
            if not text:
                continue
            uid = u["utterance_id"]
            lbl = uid_label.get(uid, "NON_ACTION")
            if lbl != "NON_ACTION" and BACKCHANNEL_RE.match(text):
                continue
            features.append(build_utterance_record(utts, idx))
            labels.append(lbl)

    return features, labels


@dataclass
class ClassicalActionDetector:
    """TF-IDF + structural feature classifier for utterance action status."""

    model_type: str = "logreg"
    c_param: float = 1.0
    pos_threshold: float | None = None

    def __post_init__(self) -> None:
        self.target_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True)
        self.ctx_vec = TfidfVectorizer(ngram_range=(1, 1), min_df=3, max_features=10000, sublinear_tf=True)
        if self.model_type == "logreg":
            self.clf = LogisticRegression(
                C=self.c_param,
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            )
        elif self.model_type == "svm":
            self.clf = LinearSVC(
                C=self.c_param,
                class_weight="balanced",
                random_state=42,
            )
        else:
            raise ValueError(f"Unsupported model_type: {self.model_type}")

    def _featurize(self, records: list[dict], fit: bool = False) -> csr_matrix:
        t_texts = [r["target_text"] for r in records]
        c_texts = [r["context_text"] for r in records]
        if fit:
            x_t = self.target_vec.fit_transform(t_texts)
            x_c = self.ctx_vec.fit_transform(c_texts)
        else:
            x_t = self.target_vec.transform(t_texts)
            x_c = self.ctx_vec.transform(c_texts)
        num = csr_matrix(
            np.array([[r["rel_pos"], r["word_len"], r["is_pm"], r["has_q"]] for r in records], dtype=np.float32)
        )
        return hstack([x_t, x_c, num]).tocsr()

    def fit(self, records: list[dict], labels: list[str]) -> ClassicalActionDetector:
        x = self._featurize(records, fit=True)
        self.clf.fit(x, labels)
        return self

    def predict_utterances(self, records: list[dict]) -> list[str]:
        if not records:
            return []
        x = self._featurize(records, fit=False)
        if self.model_type == "logreg" and self.pos_threshold is not None:
            probs = self.clf.predict_proba(x)
            classes = list(self.clf.classes_)
            non_idx = classes.index("NON_ACTION")
            preds: list[str] = []
            for row in probs:
                if 1.0 - row[non_idx] < self.pos_threshold:
                    preds.append("NON_ACTION")
                else:
                    best_pos = max(
                        (i for i in range(len(classes)) if i != non_idx),
                        key=lambda i: row[i],
                    )
                    preds.append(classes[best_pos])
            return preds
        return list(self.clf.predict(x))

    def predict_meeting(self, transcript: dict) -> dict:
        utts = transcript.get("utterances", [])
        meeting_date = transcript.get("date")
        speaker_map: dict[str, dict] = {}
        for u in utts:
            speaker_map.setdefault(
                u["speaker"],
                {"participant": u.get("participant", u["speaker"]), "role": u.get("role")},
            )

        non_empty_indices = [i for i, u in enumerate(utts) if (u.get("text") or "").strip()]
        records = [build_utterance_record(utts, i) for i in non_empty_indices]
        pred_labels = self.predict_utterances(records)

        annotations: list[dict] = []
        last_emit_idx: dict[tuple[str, tuple[str, ...]], int] = {}
        counter = 1

        for idx, status in zip(non_empty_indices, pred_labels):
            if status == "NON_ACTION":
                continue
            u = utts[idx]
            if len((u.get("text") or "").split()) < 4 or BACKCHANNEL_RE.match(u.get("text", "").strip()):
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
                    "uncertainty_notes": f"Predicted by B1 ({self.model_type}).",
                    "needs_review": False,
                }
            )
            counter += 1

        return {"meeting_id": transcript["meeting_id"], "annotations": annotations}
