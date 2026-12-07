from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .infer import benchmark_latency, run_inference
from .models import (
    DEFAULT_INFERENCE_SEED,
    VALID_BACKENDS,
    VALID_ON_DISCARD_POLICIES,
    VALID_QUANTIZATIONS,
    InferenceConfig,
    PackageConfig,
)
from .package import package_model


def _load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON ({exc.msg})") from exc
            if not isinstance(parsed, dict):
                raise ValueError(
                    f"{path}:{lineno}: expected JSON object, got {type(parsed).__name__}"
                )
            records.append(parsed)
            if limit is not None and len(records) >= limit:
                break
    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m scripts.deployer",
        description="Package, demo, and benchmark Vietnamese group-chat models for local deployment.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    pkg_parser = subparsers.add_parser(
        "package",
        help="Generate Modelfile, quantization script, and deployment manifest.",
    )
    pkg_parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to source checkpoint directory (never modified).",
    )
    pkg_parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to write packaging artifacts.",
    )
    pkg_parser.add_argument(
        "--model-name",
        default="vn-groupchat-mvp",
        help="Target deployment model name (default: vn-groupchat-mvp).",
    )
    pkg_parser.add_argument(
        "--quantization",
        default="Q4_K_M",
        choices=VALID_QUANTIZATIONS,
        help="Target GGUF quantization level (default: Q4_K_M).",
    )
    pkg_parser.add_argument(
        "--max-reply-chars",
        type=int,
        default=300,
        help="Maximum reply character limit (default: 300).",
    )
    pkg_parser.add_argument(
        "--eval-report",
        default=None,
        help="Optional evaluator report JSON; refuses to package unless promotion.decision == 'KEEP' (unless --force).",
    )
    pkg_parser.add_argument(
        "--force",
        action="store_true",
        help="Allow packaging even if --eval-report decision is not KEEP.",
    )
    pkg_parser.add_argument(
        "--on-discard",
        choices=VALID_ON_DISCARD_POLICIES,
        default="fail",
        help=(
            "Behavior when --eval-report decision is DISCARD: 'fail' (default), "
            "'allow-baseline' (only allow baseline checkpoints), or 'force'."
        ),
    )

    demo_parser = subparsers.add_parser(
        "demo",
        help="Run single-turn demo inference and print JSON result.",
    )
    demo_parser.add_argument(
        "--backend",
        default="local",
        choices=VALID_BACKENDS,
        help="Inference backend (default: local).",
    )
    demo_parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to baseline checkpoint directory (required for backend=local).",
    )
    demo_parser.add_argument(
        "--model-name",
        default=None,
        help="Ollama model name (required for backend=ollama).",
    )
    demo_parser.add_argument(
        "--gguf",
        default=None,
        help="Path to GGUF file (required for backend=llama-cli).",
    )
    demo_parser.add_argument(
        "--context",
        required=True,
        help="Group-chat conversation context.",
    )
    demo_parser.add_argument(
        "--question",
        required=True,
        help="Question or latest message to reply to.",
    )
    demo_parser.add_argument(
        "--tone",
        default=None,
        help="Optional reply tone (e.g., informal, formal, teencode).",
    )
    demo_parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_INFERENCE_SEED,
        help=f"Sampling seed for ollama and llama-cli (default: {DEFAULT_INFERENCE_SEED}).",
    )
    demo_parser.add_argument(
        "--max-reply-chars",
        type=int,
        default=300,
        help="Maximum reply character limit (default: 300).",
    )

    bench_parser = subparsers.add_parser(
        "benchmark",
        help="Benchmark inference latency across a JSONL dataset.",
    )
    bench_parser.add_argument(
        "--backend",
        default="local",
        choices=VALID_BACKENDS,
        help="Inference backend (default: local).",
    )
    bench_parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to baseline checkpoint directory (required for backend=local).",
    )
    bench_parser.add_argument(
        "--model-name",
        default=None,
        help="Ollama model name (required for backend=ollama).",
    )
    bench_parser.add_argument(
        "--gguf",
        default=None,
        help="Path to GGUF file (required for backend=llama-cli).",
    )
    bench_parser.add_argument(
        "--input",
        required=True,
        help="Path to input JSONL file of queries.",
    )
    bench_parser.add_argument(
        "--output",
        required=True,
        help="Path to write latency report JSON.",
    )
    bench_parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Maximum number of queries to benchmark (default: 50).",
    )
    bench_parser.add_argument(
        "--target-p95-ms",
        type=float,
        default=1500.0,
        help="Target p95 latency gate in milliseconds (default: 1500.0).",
    )
    bench_parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_INFERENCE_SEED,
        help=f"Sampling seed for ollama and llama-cli (default: {DEFAULT_INFERENCE_SEED}).",
    )
    bench_parser.add_argument(
        "--max-reply-chars",
        type=int,
        default=300,
        help="Maximum reply character limit (default: 300).",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "package":
            pkg_config = PackageConfig(
                checkpoint_dir=args.checkpoint,
                output_dir=args.output_dir,
                model_name=args.model_name,
                quantization=args.quantization,
                max_reply_chars=args.max_reply_chars,
                eval_report_path=args.eval_report,
                force=args.force,
                on_discard=args.on_discard,
            )
            artifact = package_model(pkg_config)
            if args.eval_report:
                eval_payload = json.loads(Path(args.eval_report).read_text(encoding="utf-8"))
                promo = eval_payload.get("promotion") if isinstance(eval_payload, dict) else None
                decision = promo.get("decision") if isinstance(promo, dict) else None
                if decision != "KEEP":
                    print(
                        f"[deployer] WARNING: packaged checkpoint despite promotion.decision={decision!r} "
                        f"(from {args.eval_report}, on_discard={args.on_discard!r}, force={args.force}).",
                        file=sys.stderr,
                    )
            print(json.dumps(artifact.to_dict(), ensure_ascii=False, indent=2))
        elif args.command == "demo":
            infer_config = InferenceConfig(
                backend=args.backend,
                checkpoint_dir=args.checkpoint,
                model_name=args.model_name,
                gguf_path=args.gguf,
                max_reply_chars=args.max_reply_chars,
                seed=args.seed,
            )
            result = run_inference(
                context=args.context,
                question=args.question,
                config=infer_config,
                tone=args.tone,
            )
            print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        elif args.command == "benchmark":
            if args.limit is not None and args.limit < 1:
                raise ValueError(f"--limit must be >= 1, got {args.limit}")
            out_path = Path(args.output)
            if args.checkpoint:
                resolved_out = out_path.resolve()
                resolved_ckpt = Path(args.checkpoint).resolve()
                if resolved_out == resolved_ckpt or resolved_ckpt in resolved_out.parents:
                    raise ValueError(
                        "benchmark --output must be outside --checkpoint to preserve source checkpoint"
                    )
            infer_config = InferenceConfig(
                backend=args.backend,
                checkpoint_dir=args.checkpoint,
                model_name=args.model_name,
                gguf_path=args.gguf,
                max_reply_chars=args.max_reply_chars,
                seed=args.seed,
            )
            queries = _load_jsonl(Path(args.input), limit=args.limit)
            report = benchmark_latency(
                queries=queries,
                config=infer_config,
                target_p95_ms=args.target_p95_ms,
            )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", encoding="utf-8") as handle:
                json.dump(report.to_dict(), handle, ensure_ascii=False, indent=2)
                handle.write("\n")
            print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        else:  # pragma: no cover
            parser.error(f"Unknown command: {args.command}")
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0
