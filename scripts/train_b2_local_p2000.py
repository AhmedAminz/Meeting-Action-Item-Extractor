"""Train and evaluate Baseline B2 (longformer-base-4096 LoRA) on local 4 GB Quadro P2000."""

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
    parser = argparse.ArgumentParser(description="Train B2 Longformer (Local P2000, max_length=1024, LoRA).")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/b2_longformer_1024"))
    parser.add_argument("--splits-file", type=Path, default=Path("data/processed/splits.json"))
    parser.add_argument("--transcripts-dir", type=Path, default=Path("data/processed/transcripts"))
    parser.add_argument("--gold-dir", type=Path, default=Path("annotation/dataset/gold"))
    parser.add_argument("--deadline-eval", type=Path, default=Path("annotation/dataset/gold/deadline_eval.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/b2_local"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--grad-accum", type=int, default=8)
    args = parser.parse_args(argv)

    tok = load_longformer_tokenizer(local_files_only=True)
    train_chunks = load_chunks_jsonl(args.data_dir / "train.jsonl")
    val_chunks = load_chunks_jsonl(args.data_dir / "val.jsonl")

    val_ids = set(json.loads(args.splits_file.read_text(encoding="utf-8"))["splits"]["val"])
    val_gold, _, _ = load_annotations_dir(args.gold_dir, allowed_ids=val_ids)
    val_trans = {mid: json.loads((args.transcripts_dir / f"{mid}.json").read_text(encoding="utf-8")) for mid in val_ids}
    dl_doc = json.loads(args.deadline_eval.read_text(encoding="utf-8")) if args.deadline_eval.exists() else None

    model = LongformerUtteranceClassifier(
        vocab_size=len(tok),
        use_lora=True,
        grad_ckpt=True,
        local_files_only=True,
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
        fp16=False,
        max_length=1024,
        stride_utts=4,
        tag="B2-longformer-1024-lora",
    )

    for key, rep in summary["results"].items():
        print(f"\n=== B2 Local P2000 [{key}] ===")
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
