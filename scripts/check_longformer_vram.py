"""VRAM feasibility smoke test for allenai/longformer-base-4096 on local GPU."""

from __future__ import annotations

import gc
import time

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModel, AutoTokenizer

MODEL_ID = "allenai/longformer-base-4096"


def run_probe(seq_len: int, use_lora: bool, grad_ckpt: bool) -> dict:
    """Run 1 forward + backward + AdamW step and measure peak CUDA memory."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    try:
        model = AutoModel.from_pretrained(MODEL_ID, local_files_only=True)
        if grad_ckpt:
            model.gradient_checkpointing_enable()
        if use_lora:
            if grad_ckpt:
                model.enable_input_require_grads()
            cfg = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,
                r=8,
                lora_alpha=16,
                lora_dropout=0.05,
                target_modules=["query", "key", "value"],
            )
            model = get_peft_model(model, cfg)

        model = model.to("cuda")
        head = torch.nn.Linear(model.config.hidden_size, 3, device="cuda")
        params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
        optimizer = torch.optim.AdamW(params, lr=2e-5)

        input_ids = torch.randint(100, 1000, (1, seq_len), device="cuda")
        attention_mask = torch.ones((1, seq_len), dtype=torch.long, device="cuda")
        global_attention_mask = torch.zeros((1, seq_len), dtype=torch.long, device="cuda")
        global_attention_mask[:, ::64] = 1

        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            global_attention_mask=global_attention_mask,
        )
        utt_repr = out.last_hidden_state[:, ::64, :]
        logits = head(utt_repr)
        targets = torch.zeros(logits.shape[:2], dtype=torch.long, device="cuda")
        loss = torch.nn.functional.cross_entropy(logits.view(-1, 3), targets.view(-1))
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        torch.cuda.synchronize()

        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        elapsed = time.perf_counter() - t0
        trainable = sum(p.numel() for p in params)
        return {
            "seq_len": seq_len,
            "mode": "lora" if use_lora else "full_fp32",
            "grad_ckpt": grad_ckpt,
            "status": "OK",
            "peak_vram_gb": round(peak_gb, 3),
            "step_sec": round(elapsed, 2),
            "trainable_params": trainable,
        }
    except torch.cuda.OutOfMemoryError:
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        return {
            "seq_len": seq_len,
            "mode": "lora" if use_lora else "full_fp32",
            "grad_ckpt": grad_ckpt,
            "status": "OOM",
            "peak_vram_gb": round(peak_gb, 3),
        }
    finally:
        for obj_name in ("model", "head", "optimizer"):
            if obj_name in locals():
                del locals()[obj_name]
        gc.collect()
        torch.cuda.empty_cache()


def main() -> int:
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    dev_name = torch.cuda.get_device_name(0)
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"GPU: {dev_name} ({total_gb:.2f} GiB) | Tokenizer vocab: {len(tok)}")

    configs = [
        (1024, False, True),
        (2048, False, True),
        (4096, False, True),
        (1024, True, True),
        (2048, True, True),
        (4096, True, True),
    ]
    for seq_len, use_lora, grad_ckpt in configs:
        res = run_probe(seq_len, use_lora, grad_ckpt)
        print(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
