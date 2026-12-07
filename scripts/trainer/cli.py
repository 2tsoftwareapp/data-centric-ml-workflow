from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from .backends import train_model
from .models import TrainConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m scripts.trainer",
        description="Train or continue-train a Vietnamese group-chat responder checkpoint.",
    )
    parser.add_argument(
        "--data-dir",
        required=True,
        help="Path to versioned dataset directory containing train.jsonl and val.jsonl.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to write model checkpoint and checkpoint_meta.json.",
    )
    parser.add_argument(
        "--backend",
        choices=("baseline", "unsloth"),
        default="baseline",
        help="Training backend to use (default: baseline).",
    )
    parser.add_argument(
        "--previous-checkpoint",
        default=None,
        help="Optional previous checkpoint directory for continue-training with replay.",
    )
    parser.add_argument(
        "--replay-ratio",
        type=float,
        default=0.1,
        help="Ratio of replay samples relative to current train set (default: 0.1).",
    )
    parser.add_argument(
        "--base-model",
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="Base model identifier for unsloth backend or metadata tracking.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs (default: 3).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-4,
        help="Learning rate (default: 2e-4).",
    )
    parser.add_argument(
        "--lora-r",
        type=int,
        default=16,
        help="LoRA rank for unsloth backend (default: 16).",
    )
    parser.add_argument(
        "--lora-alpha",
        type=int,
        default=None,
        help="LoRA alpha for unsloth backend (default: same as --lora-r).",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=512,
        help="Maximum sequence length for unsloth backend (default: 512).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic training and replay sampling (default: 42).",
    )
    parser.add_argument(
        "--save-merged-dir",
        default=None,
        help=(
            "Optional directory to also export a merged 16-bit Hugging Face checkpoint "
            "(unsloth backend only; ready for scripts/deployer GGUF conversion)."
        ),
    )
    parser.add_argument(
        "--meta-output",
        default=None,
        help=(
            "Optional path to also persist checkpoint_meta.json outside output_dir "
            "(e.g. examples/<project>/eval/<run>-train-meta.json for DISCARD runs)."
        ),
    )
    parser.add_argument(
        "--val",
        "--val-path",
        dest="val_path",
        default=None,
        help=(
            "Optional explicit validation JSONL path overriding <data_dir>/val.jsonl "
            "(e.g. versions/v1.1.0/val.jsonl)."
        ),
    )
    parser.add_argument(
        "--min-val-samples",
        type=int,
        default=50,
        help="Minimum recommended validation samples for GPU runs (default: 50).",
    )
    parser.add_argument(
        "--strict-val",
        action="store_true",
        help="Fail instead of warning when validation samples are below --min-val-samples.",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=None,
        help=(
            "Stop Unsloth training after N epochs without val_loss improvement and restore "
            "the best epoch checkpoint (requires validation samples >= --min-val-samples)."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = TrainConfig(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            backend=args.backend,
            base_model=args.base_model,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            max_seq_length=args.max_seq_length,
            replay_ratio=args.replay_ratio,
            previous_checkpoint=args.previous_checkpoint,
            seed=args.seed,
            save_merged_dir=args.save_merged_dir,
            meta_output=args.meta_output,
            val_path=args.val_path,
            min_val_samples=args.min_val_samples,
            strict_val=args.strict_val,
            early_stopping_patience=args.early_stopping_patience,
        )
        metadata = train_model(config)
        print(json.dumps(metadata.to_dict(), ensure_ascii=False, indent=2))
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0
