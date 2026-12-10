"""Longformer-based chunked utterance classifier for Baseline B2."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModel, PreTrainedTokenizerBase, get_linear_schedule_with_warmup

from src.baselines.longformer_data import (
    BACKCHANNEL_RE,
    ID_TO_LABEL,
    MODEL_ID,
    build_meeting_chunks,
)
from src.extractors.slot_extractor import extract_slots


class LongformerUtteranceClassifier(nn.Module):
    """Longformer encoder with a 3-class linear head at [UTT] token positions."""

    def __init__(
        self,
        vocab_size: int,
        num_labels: int = 3,
        use_lora: bool = True,
        grad_ckpt: bool = True,
        local_files_only: bool = False,
    ) -> None:
        super().__init__()
        backbone = AutoModel.from_pretrained(MODEL_ID, local_files_only=local_files_only)
        backbone.resize_token_embeddings(vocab_size)
        if grad_ckpt:
            backbone.gradient_checkpointing_enable()
        if use_lora:
            if grad_ckpt:
                backbone.enable_input_require_grads()
            cfg = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,
                r=8,
                lora_alpha=16,
                lora_dropout=0.05,
                target_modules=["query", "key", "value"],
            )
            backbone = get_peft_model(backbone, cfg)
        self.encoder = backbone
        hidden = backbone.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden, num_labels)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        global_attention_mask: torch.Tensor,
        utt_positions: torch.Tensor,
    ) -> torch.Tensor:
        out = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            global_attention_mask=global_attention_mask,
        )
        # Batch size is 1 for chunked variable-utt-count training/inference
        hidden = out.last_hidden_state[0, utt_positions[0], :]
        return self.classifier(self.dropout(hidden))


def compute_class_weights(chunks: list[dict], max_weight: float = 30.0) -> torch.Tensor:
    """Compute smoothed power-law class weights capped at max_weight."""
    counts = [0, 0, 0]
    for ch in chunks:
        for lbl in ch["labels"]:
            counts[lbl] += 1
    total = max(1, sum(counts))
    weights = []
    for c in counts:
        if c == 0:
            weights.append(1.0)
        else:
            w = (total / (3.0 * c)) ** 0.80
            weights.append(min(max_weight, max(1.0, w)))
    # Keep NON_ACTION at 1.0 as anchor
    base = weights[0] if weights[0] > 0 else 1.0
    return torch.tensor([w / base for w in weights], dtype=torch.float32)


def load_chunks_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@torch.no_grad()
def predict_chunk_probs(
    model: LongformerUtteranceClassifier,
    chunks: list[dict],
    device: str = "cuda",
    fp16: bool = False,
) -> dict[str, dict[str, list[float]]]:
    """Run inference over chunks and average softmax probabilities per utterance_id."""
    model.eval()
    acc: dict[str, dict[str, list[list[float]]]] = defaultdict(lambda: defaultdict(list))

    for ch in chunks:
        if not ch["utt_positions"]:
            continue
        input_ids = torch.tensor([ch["input_ids"]], dtype=torch.long, device=device)
        attention_mask = torch.tensor([ch["attention_mask"]], dtype=torch.long, device=device)
        global_mask = torch.tensor([ch["global_attention_mask"]], dtype=torch.long, device=device)
        utt_pos = torch.tensor([ch["utt_positions"]], dtype=torch.long, device=device)

        with torch.amp.autocast("cuda", enabled=fp16 and device == "cuda"):
            logits = model(input_ids, attention_mask, global_mask, utt_pos)
            probs = torch.softmax(logits.float(), dim=-1).cpu().tolist()

        mid = ch["meeting_id"]
        for uid, p_vec in zip(ch["utt_ids"], probs):
            acc[mid][uid].append(p_vec)

    averaged: dict[str, dict[str, list[float]]] = {}
    for mid, uid_map in acc.items():
        averaged[mid] = {}
        for uid, vecs in uid_map.items():
            n = len(vecs)
            averaged[mid][uid] = [sum(v[k] for v in vecs) / n for k in range(3)]
    return averaged


def probs_to_meeting_annotation(
    transcript: dict,
    utt_probs: dict[str, list[float]],
    pos_threshold: float | None = None,
    tag: str = "B2-longformer",
) -> dict:
    """Convert utterance probabilities into structured action-item annotations."""
    utts = transcript.get("utterances", [])
    meeting_date = transcript.get("date")
    speaker_map: dict[str, dict] = {}
    for u in utts:
        speaker_map.setdefault(
            u["speaker"],
            {"participant": u.get("participant", u["speaker"]), "role": u.get("role")},
        )

    annotations: list[dict] = []
    last_emit_idx: dict[tuple[str, tuple[str, ...]], int] = {}
    counter = 1

    for idx, u in enumerate(utts):
        uid = u["utterance_id"]
        probs = utt_probs.get(uid)
        if probs is None:
            continue

        if pos_threshold is not None:
            if (1.0 - probs[0]) < pos_threshold:
                continue
            lbl_id = 1 if probs[1] >= probs[2] else 2
        else:
            lbl_id = max(range(3), key=lambda k: probs[k])
            if lbl_id == 0:
                continue

        status = ID_TO_LABEL[lbl_id]
        text = (u.get("text") or "").strip()
        if len(text.split()) < 4 or BACKCHANNEL_RE.match(text):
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
                        "utterance_id": uid,
                        "speaker_id": u["speaker"],
                        "da_id": u.get("da_id"),
                    }
                ],
                "uncertainty_notes": f"Predicted by {tag}.",
                "needs_review": False,
            }
        )
        counter += 1

    return {"meeting_id": transcript["meeting_id"], "annotations": annotations}


def train_and_evaluate(
    model: LongformerUtteranceClassifier,
    tokenizer: PreTrainedTokenizerBase,
    train_chunks: list[dict],
    val_chunks: list[dict],
    val_transcripts: dict[str, dict],
    val_gold: dict[str, dict],
    deadline_eval_doc: dict | None,
    out_dir: Path,
    epochs: int = 3,
    lr: float = 1e-4,
    grad_accum: int = 8,
    fp16: bool = False,
    max_length: int = 1024,
    stride_utts: int = 4,
    tag: str = "B2-longformer",
) -> dict:
    """Train Longformer classifier and evaluate with threshold sweep on val."""
    from src.eval.metrics import evaluate_corpus, evaluate_deadline_cases

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    weights = compute_class_weights(train_chunks).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    total_steps = max(1, (len(train_chunks) * epochs) // grad_accum)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_steps)),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=fp16 and device == "cuda")

    out_dir.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    best_state: dict | None = None
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        optimizer.zero_grad()

        for step_idx, ch in enumerate(train_chunks, 1):
            if not ch["utt_positions"]:
                continue
            input_ids = torch.tensor([ch["input_ids"]], dtype=torch.long, device=device)
            attention_mask = torch.tensor([ch["attention_mask"]], dtype=torch.long, device=device)
            global_mask = torch.tensor([ch["global_attention_mask"]], dtype=torch.long, device=device)
            utt_pos = torch.tensor([ch["utt_positions"]], dtype=torch.long, device=device)
            targets = torch.tensor(ch["labels"], dtype=torch.long, device=device)

            with torch.amp.autocast("cuda", enabled=fp16 and device == "cuda"):
                logits = model(input_ids, attention_mask, global_mask, utt_pos)
                loss = criterion(logits, targets) / grad_accum

            scaler.scale(loss).backward()
            total_loss += float(loss.item()) * grad_accum
            steps += 1

            if step_idx % grad_accum == 0 or step_idx == len(train_chunks):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

        val_probs = predict_chunk_probs(model, val_chunks, device=device, fp16=fp16)
        val_preds = {
            mid: probs_to_meeting_annotation(val_transcripts[mid], val_probs.get(mid, {}), pos_threshold=None, tag=tag)
            for mid in sorted(val_gold)
        }
        rep = evaluate_corpus(val_gold, val_preds)
        bin_f1 = rep["action_detection_binary"]["f1"]
        avg_loss = total_loss / max(1, steps)
        ep_info = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 4),
            "val_binary_p": rep["action_detection_binary"]["precision"],
            "val_binary_r": rep["action_detection_binary"]["recall"],
            "val_binary_f1": bin_f1,
            "val_macro_f1": rep["classification_3class"]["macro_f1"],
        }
        history.append(ep_info)
        print(f"Epoch {epoch}/{epochs} | loss={avg_loss:.4f} | val_bin_F1={bin_f1:.4f} (P={ep_info['val_binary_p']:.4f}, R={ep_info['val_binary_r']:.4f})")

        if bin_f1 >= best_f1:
            best_f1 = bin_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        torch.save(best_state, out_dir / "best_model.pt")

    val_probs = predict_chunk_probs(model, val_chunks, device=device, fp16=fp16)
    thresholds = [None, 0.25, 0.35, 0.50, 0.65, 0.75]
    eval_results: dict[str, dict] = {}
    for thr in thresholds:
        key = "argmax" if thr is None else f"thr_{thr:.2f}".replace(".", "")
        preds = {
            mid: probs_to_meeting_annotation(val_transcripts[mid], val_probs.get(mid, {}), pos_threshold=thr, tag=tag)
            for mid in sorted(val_gold)
        }
        rep = evaluate_corpus(val_gold, preds)
        if deadline_eval_doc is not None:
            dl_chunks = []
            dl_trans = {}
            for case in deadline_eval_doc["cases"]:
                synth = {
                    "meeting_id": case["meeting_id"],
                    "date": case["meeting_date"],
                    "utterances": [
                        {
                            "utterance_id": u["utterance_id"],
                            "speaker": u["speaker"],
                            "participant": u["speaker"],
                            "role": u.get("role"),
                            "da_id": None,
                            "text": u["text"],
                        }
                        for u in case["utterances"]
                    ],
                }
                dl_trans[case["meeting_id"]] = synth
                dl_chunks.extend(build_meeting_chunks(synth, tokenizer, max_length=max_length, stride_utts=stride_utts))
            dl_probs = predict_chunk_probs(model, dl_chunks, device=device, fp16=fp16)
            dl_preds = {
                mid: probs_to_meeting_annotation(dl_trans[mid], dl_probs.get(mid, {}), pos_threshold=thr, tag=tag)
                for mid in dl_trans
            }
            rep["deadline_benchmark"] = evaluate_deadline_cases(deadline_eval_doc, dl_preds)
        eval_results[key] = rep

    summary = {"history": history, "results": eval_results}
    (out_dir / "metrics_val.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
