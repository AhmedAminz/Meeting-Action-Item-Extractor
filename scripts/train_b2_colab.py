"""Train and evaluate Baseline B2 (longformer-base-4096) on Colab GPU (max_length=4096, FP16)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.evaluate import format_report, load_annotations_dir
from src.baselines.longformer_classifier import (
    LongformerUtteranceClassifier,
    load_chunks_jsonl,
    train_and_evaluate,
)
from src.baselines.longformer_data import load_longformer_tokenizer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train B2 Longformer (Colab, max_length=4096, FP16).")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/b2_longformer_4096"))
    parser.add_argument("--splits-file", type=Path, default=Path("data/processed/splits.json"))
    parser.add_argument("--transcripts-dir", type=Path, default=Path("data/processed/transcripts"))
    parser.add_argument("--gold-dir", type=Path, default=Path("annotation/dataset/gold"))
    parser.add_argument("--deadline-eval", type=Path, default=Path("annotation/dataset/gold/deadline_eval.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/b2_colab"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lora", action="store_true", help="Use LoRA instead of full fine-tuning.")
    parser.add_argument("--local-only", action="store_true", help="Disallow HF Hub downloads.")
    args = parser.parse_args(argv)

    tok = load_longformer_tokenizer(local_files_only=args.local_only)
    train_chunks = load_chunks_jsonl(args.data_dir / "train.jsonl")
    val_chunks = load_chunks_jsonl(args.data_dir / "val.jsonl")

    val_ids = set(json.loads(args.splits_file.read_text(encoding="utf-8"))["splits"]["val"])
    val_gold, _, _ = load_annotations_dir(args.gold_dir, allowed_ids=val_ids)
    val_trans = {mid: json.loads((args.transcripts_dir / f"{mid}.json").read_text(encoding="utf-8")) for mid in val_ids}
    dl_doc = json.loads(args.deadline_eval.read_text(encoding="utf-8")) if args.deadline_eval.exists() else None

    model = LongformerUtteranceClassifier(
        vocab_size=len(tok),
        use_lora=args.lora,
        grad_ckpt=True,
        local_files_only=args.local_only,
    )
    summary = train_and_evaluate(
        model=model,
        tokenizer=tok,
        train_chunks=train_chunks,
        val_chunks=val_chunks,
        val_transcripts=val_trans,
        val_gold=val_gold,
        deadline_eval_doc=dl_doc,
        out_dir=args.out_dir,
        epochs=args.epochs,
        lr=args.lr,
        grad_accum=args.grad_accum,
        fp16=True,
        max_length=4096,
        stride_utts=8,
        tag="B2-longformer-4096-colab",
    )

    for key, rep in summary["results"].items():
        print(f"\n=== B2 Colab [{key}] ===")
        print(format_report(rep))
        if "deadline_benchmark" in rep:
            dl = rep["deadline_benchmark"]
            print(
                f"Deadline Eval ({dl['cases']} cases): "
                f"DetF1={dl['deadline_extraction']['detection']['f1']:.4f} | "
                f"NormEM(all/dated)={dl['deadline_extraction']['normalized_date_exact_match_all']:.4f}/"
                f"{dl['deadline_extraction']['normalized_date_exact_match_dated']:.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
