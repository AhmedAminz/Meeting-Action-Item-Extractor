"""Chunked transcript dataset builder for Longformer utterance classification (B2)."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from transformers import AutoTokenizer, PreTrainedTokenizerBase

MODEL_ID = "allenai/longformer-base-4096"
UTT_TOKEN = "[UTT]"

LABEL_TO_ID = {"NON_ACTION": 0, "COMMITTED": 1, "PROPOSED": 2}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}

BACKCHANNEL_RE = re.compile(
    r"^(?:yeah|yep|yes|okay|ok|right|sure|mm-?hmm|uh-huh|no|nope|alright)\.?$",
    re.I,
)


def load_longformer_tokenizer(local_files_only: bool = False) -> PreTrainedTokenizerBase:
    """Load longformer-base-4096 tokenizer with the [UTT] special marker."""
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=local_files_only)
    if UTT_TOKEN not in tok.get_vocab():
        tok.add_special_tokens({"additional_special_tokens": [UTT_TOKEN]})
    return tok


def extract_utterance_labels(transcript: dict, annotation_doc: dict | None) -> dict[str, int]:
    """Map utterance_id -> label ID (0=NON_ACTION, 1=COMMITTED, 2=PROPOSED)."""
    if not annotation_doc:
        return {}
    by_id = {u["utterance_id"]: u for u in transcript.get("utterances", [])}
    labels: dict[str, int] = {}
    for item in annotation_doc.get("annotations", []):
        st = item.get("action_status")
        if st not in {"COMMITTED", "PROPOSED"}:
            continue
        for ev in item.get("evidence", []):
            uid = ev.get("utterance_id")
            if not uid or uid not in by_id:
                continue
            text = (by_id[uid].get("text") or "").strip()
            if BACKCHANNEL_RE.match(text):
                continue
            labels.setdefault(uid, LABEL_TO_ID[st])
    return labels


def build_meeting_chunks(
    transcript: dict,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 1024,
    stride_utts: int = 4,
    annotation_doc: dict | None = None,
) -> list[dict]:
    """Pack meeting utterances into overlapping Longformer chunks up to max_length."""
    utt_token_id = tokenizer.convert_tokens_to_ids(UTT_TOKEN)
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id

    uid_labels = extract_utterance_labels(transcript, annotation_doc)
    items: list[dict] = []
    for u in transcript.get("utterances", []):
        text = (u.get("text") or "").strip()
        if not text:
            continue
        role = u.get("role") or "PARTICIPANT"
        formatted = f"{UTT_TOKEN} [{u['speaker']} | {role}] {text}"
        toks = tokenizer.encode(formatted, add_special_tokens=False)
        # Truncate pathological single-utterance spikes so any utterance fits in a chunk
        max_utt_toks = max_length - 2
        if len(toks) > max_utt_toks:
            toks = toks[:max_utt_toks]
        items.append(
            {
                "utterance_id": u["utterance_id"],
                "tokens": toks,
                "label": uid_labels.get(u["utterance_id"], LABEL_TO_ID["NON_ACTION"]),
            }
        )

    if not items:
        return []

    chunks: list[dict] = []
    start = 0
    budget = max_length - 2  # reserve [CLS] and [SEP]

    while start < len(items):
        cur_tokens: list[int] = []
        end = start
        while end < len(items) and (len(cur_tokens) + len(items[end]["tokens"])) <= budget:
            cur_tokens.extend(items[end]["tokens"])
            end += 1

        if end == start:
            cur_tokens = items[start]["tokens"][:budget]
            end = start + 1

        input_ids = [cls_id] + cur_tokens + [sep_id]
        attention_mask = [1] * len(input_ids)
        global_attention_mask = [0] * len(input_ids)
        global_attention_mask[0] = 1

        utt_positions: list[int] = []
        for pos, tid in enumerate(input_ids):
            if tid == utt_token_id:
                utt_positions.append(pos)
                global_attention_mask[pos] = 1

        chunk_utts = items[start:end]
        utt_ids = [x["utterance_id"] for x in chunk_utts[: len(utt_positions)]]
        labels = [x["label"] for x in chunk_utts[: len(utt_positions)]]

        chunks.append(
            {
                "meeting_id": transcript["meeting_id"],
                "chunk_index": len(chunks),
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "global_attention_mask": global_attention_mask,
                "utt_positions": utt_positions,
                "utt_ids": utt_ids,
                "labels": labels,
                "has_positive": any(lbl != 0 for lbl in labels),
            }
        )

        if end >= len(items):
            break
        next_start = max(start + 1, end - stride_utts)
        start = next_start

    return chunks


def export_split_chunks(
    split_ids: list[str],
    transcripts_dir: Path,
    gold_dir: Path,
    silver_dir: Path,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    stride_utts: int,
    out_jsonl: Path,
    neg_chunk_ratio: float | None = None,
    seed: int = 42,
) -> dict:
    """Build and write chunked Longformer examples for a dataset split."""
    all_chunks: list[dict] = []
    for mid in split_ids:
        tpath = transcripts_dir / f"{mid}.json"
        if not tpath.exists():
            continue
        transcript = json.loads(tpath.read_text(encoding="utf-8"))
        gpath = gold_dir / f"{mid}.json"
        spath = silver_dir / f"{mid}.json"
        ann = None
        if gpath.exists():
            ann = json.loads(gpath.read_text(encoding="utf-8"))
        elif spath.exists():
            ann = json.loads(spath.read_text(encoding="utf-8"))

        all_chunks.extend(
            build_meeting_chunks(
                transcript,
                tokenizer=tokenizer,
                max_length=max_length,
                stride_utts=stride_utts,
                annotation_doc=ann,
            )
        )

    kept = all_chunks
    if neg_chunk_ratio is not None:
        pos_chunks = [c for c in all_chunks if c["has_positive"]]
        neg_chunks = [c for c in all_chunks if not c["has_positive"]]
        rng = random.Random(seed)
        max_neg = min(len(neg_chunks), int(round(len(pos_chunks) * neg_chunk_ratio)))
        kept = pos_chunks + rng.sample(neg_chunks, max_neg)
        rng.shuffle(kept)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for row in kept:
            fh.write(json.dumps(row) + "\n")

    n_utts = sum(len(c["labels"]) for c in kept)
    n_comm = sum(1 for c in kept for lbl in c["labels"] if lbl == 1)
    n_prop = sum(1 for c in kept for lbl in c["labels"] if lbl == 2)
    return {
        "total_chunks_raw": len(all_chunks),
        "kept_chunks": len(kept),
        "utterances": n_utts,
        "committed": n_comm,
        "proposed": n_prop,
    }
