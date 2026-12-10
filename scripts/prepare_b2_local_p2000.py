"""Prepare Longformer B2 chunked datasets for local 4 GB Quadro P2000 (max_length=1024)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.baselines.longformer_data import export_split_chunks, load_longformer_tokenizer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare B2 Longformer chunks (Local P2000, max_length=1024).")
    parser.add_argument("--splits-file", type=Path, default=Path("data/processed/splits.json"))
    parser.add_argument("--transcripts-dir", type=Path, default=Path("data/processed/transcripts"))
    parser.add_argument("--gold-dir", type=Path, default=Path("annotation/dataset/gold"))
    parser.add_argument("--silver-dir", type=Path, default=Path("annotation/dataset/ai_proposed"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/b2_longformer_1024"))
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--stride-utts", type=int, default=4)
    parser.add_argument("--neg-chunk-ratio", type=float, default=2.0)
    args = parser.parse_args(argv)

    splits = json.loads(args.splits_file.read_text(encoding="utf-8"))["splits"]
    tok = load_longformer_tokenizer(local_files_only=True)

    train_stats = export_split_chunks(
        splits["train"],
        args.transcripts_dir,
        args.gold_dir,
        args.silver_dir,
        tok,
        max_length=args.max_length,
        stride_utts=args.stride_utts,
        out_jsonl=args.out_dir / "train.jsonl",
        neg_chunk_ratio=args.neg_chunk_ratio,
    )
    val_stats = export_split_chunks(
        splits["val"],
        args.transcripts_dir,
        args.gold_dir,
        args.silver_dir,
        tok,
        max_length=args.max_length,
        stride_utts=args.stride_utts,
        out_jsonl=args.out_dir / "val.jsonl",
        neg_chunk_ratio=None,
    )
    print("Local P2000 (1024) train:", train_stats)
    print("Local P2000 (1024) val  :", val_stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
