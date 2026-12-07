from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .engine import evaluate_checkpoint
from .models import DEFAULT_INFERENCE_SEED, EvalConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m scripts.evaluator",
        description="Evaluate a checkpoint on a frozen test set with promotion gating.",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to candidate checkpoint directory.",
    )
    parser.add_argument(
        "--test",
        required=True,
        help="Path to frozen test JSONL file.",
    )
    parser.add_argument(
        "--baseline-checkpoint",
        default=None,
        help="Optional baseline checkpoint directory for side-by-side bridge evaluation.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to write evaluation report JSON.",
    )
    parser.add_argument(
        "--max-p95-latency-ms",
        type=float,
        default=1500.0,
        help="Maximum allowed p95 latency in milliseconds (default: 1500.0).",
    )
    parser.add_argument(
        "--min-win-rate",
        type=float,
        default=0.55,
        help="Minimum candidate win rate required in bridge evaluation (default: 0.55).",
    )
    parser.add_argument(
        "--min-quality-score",
        type=float,
        default=0.65,
        help="Minimum mean quality score enforced for all evaluations (default: 0.65).",
    )
    parser.add_argument(
        "--max-empty-rate",
        type=float,
        default=0.01,
        help="Maximum allowed empty reply rate (default: 0.01).",
    )
    parser.add_argument(
        "--max-off-topic-rate",
        type=float,
        default=0.05,
        help="Maximum allowed off-topic reply rate (default: 0.05).",
    )
    parser.add_argument(
        "--max-dup-rate",
        type=float,
        default=0.03,
        help="Maximum allowed exact-duplicate reply rate (default: 0.03).",
    )
    parser.add_argument(
        "--allow-unverified-test",
        action="store_true",
        help="Allow KEEP when frozen_test_verified is None (ad-hoc runs without manifest.json).",
    )
    parser.add_argument(
        "--infer-backend",
        default="checkpoint",
        choices=("checkpoint", "ollama", "llama-cli"),
        help=(
            "How to run candidate inference (default: checkpoint). "
            "'ollama' and 'llama-cli' evaluate a served/quantized GGUF without Unsloth/CUDA."
        ),
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help="Ollama model name (required for --infer-backend ollama).",
    )
    parser.add_argument(
        "--gguf",
        default=None,
        help="Path to GGUF file (required for --infer-backend llama-cli).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_INFERENCE_SEED,
        help=f"Sampling seed for ollama and llama-cli (default: {DEFAULT_INFERENCE_SEED}).",
    )
    parser.add_argument(
        "--dataset-version",
        default=None,
        help=(
            "Dataset version whose committed frozen test SHA must match (e.g. 1.1.0). "
            "For ollama/llama-cli, required unless deploy_manifest.json next to the "
            "GGUF records dataset_version in lineage metadata."
        ),
    )
    parser.add_argument(
        "--versions-root",
        default=None,
        help=(
            "Directory of committed version snapshots (default: data.versions_root "
            "from params.yaml). Relative paths are resolved from the repository root."
        ),
    )
    parser.add_argument(
        "--pairwise-details",
        action="store_true",
        help="Include test prompts, both replies and heuristic outcomes in the report.",
    )
    parser.add_argument(
        "--judge",
        metavar="OLLAMA_MODEL",
        help="Audit both replies with an Ollama judge model. Requires --baseline-checkpoint.",
    )
    parser.add_argument(
        "--no-fail-on-discard",
        action="store_true",
        help=(
            "Exit 0 even when promotion.decision is DISCARD (still writes the report "
            "and prints the DISCARD decision clearly to stderr; intended for DVC stages)."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = EvalConfig(
            checkpoint_dir=args.checkpoint,
            test_path=args.test,
            baseline_checkpoint_dir=args.baseline_checkpoint,
            max_p95_latency_ms=args.max_p95_latency_ms,
            min_win_rate=args.min_win_rate,
            min_quality_score=args.min_quality_score,
            max_empty_rate=args.max_empty_rate,
            max_off_topic_rate=args.max_off_topic_rate,
            max_dup_rate=args.max_dup_rate,
            allow_unverified_test=args.allow_unverified_test,
            infer_backend=args.infer_backend,
            model_name=args.model_name,
            gguf_path=args.gguf,
            seed=args.seed,
            dataset_version=args.dataset_version,
            versions_root=args.versions_root,
            judge=args.judge,
            pairwise_details=args.pairwise_details,
        )
        report = evaluate_checkpoint(config)

        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as handle:
            json.dump(report.to_dict(), handle, ensure_ascii=False, indent=2)
            handle.write("\n")

        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if report.judge is not None and report.judge["error"] is not None:
        print(f"Judge audit incomplete: {report.judge['error']}", file=sys.stderr)
        return 1

    if report.promotion.decision == "KEEP":
        return 0
    if args.no_fail_on_discard:
        reasons = "; ".join(report.promotion.reasons) or "gate check failed"
        print(
            f"[evaluator] Promotion decision: DISCARD ({reasons})",
            file=sys.stderr,
        )
        return 0
    return 2
