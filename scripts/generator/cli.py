from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from scripts.common.text import DEFAULT_NEAR_DUP_THRESHOLD

from .engine import generate_samples
from .models import ALLOWED_TONES, CollectionReport, GeneratedSample, GeneratorConfig


def parse_tones(raw: str) -> tuple[str, ...]:
    tones: list[str] = []
    for item in raw.split(","):
        part = item.strip()
        if part and part not in tones:
            tones.append(part)
    if not tones:
        raise ValueError("No tones parsed from --tones argument")
    return tuple(tones)


def write_jsonl(path: str | Path, samples: Sequence[GeneratedSample]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")


def write_report(path: str | Path, report: CollectionReport) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(report.to_dict(), handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m scripts.generator",
        description="Generate synthetic Vietnamese group-chat JSONL training samples.",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=600,
        help="Number of samples to generate (default: 600).",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to write generated JSONL output.",
    )
    parser.add_argument(
        "--report",
        default=None,
        help="Optional path to write collection report JSON.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--tones",
        default=",".join(ALLOWED_TONES),
        help="Comma-separated tones to generate (default: informal,formal,teencode).",
    )
    parser.add_argument(
        "--min-turns",
        type=int,
        default=2,
        help="Minimum number of context turns per sample (default: 2).",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=5,
        help="Maximum number of context turns per sample (default: 5).",
    )
    parser.add_argument(
        "--max-similarity",
        type=float,
        default=DEFAULT_NEAR_DUP_THRESHOLD,
        help=f"Maximum allowed reply shingle Jaccard similarity (default: {DEFAULT_NEAR_DUP_THRESHOLD:.2f}).",
    )
    parser.add_argument(
        "--source",
        default="synthetic-template-v1",
        help="Source tag recorded on every sample (default: synthetic-template-v1).",
    )
    parser.add_argument(
        "--id-prefix",
        default="gc",
        help="ID prefix for generated samples (default: gc).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        tones = parse_tones(args.tones)
        config = GeneratorConfig(
            count=args.count,
            seed=args.seed,
            tones=tones,
            min_context_turns=args.min_turns,
            max_context_turns=args.max_turns,
            max_reply_similarity=args.max_similarity,
            source=args.source,
            id_prefix=args.id_prefix,
        )
        samples, report = generate_samples(config)
        write_jsonl(args.output, samples)
        if args.report:
            write_report(args.report, report)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0
