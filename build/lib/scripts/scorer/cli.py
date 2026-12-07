from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from .engine import score_samples
from .io import load_jsonl, write_jsonl, write_report
from .models import DEFAULT_WEIGHTS, Sample, ScorerConfig


def parse_weights(raw: str) -> dict[str, float]:
    weights: dict[str, float] = {}
    for item in raw.split(","):
        part = item.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Invalid weight entry {part!r}; expected 'dimension=value'")
        dim, value_str = part.split("=", 1)
        dim = dim.strip()
        try:
            value = float(value_str.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid numeric weight for {dim!r}: {value_str!r}") from exc
        weights[dim] = value
    if not weights:
        raise ValueError("No weights parsed from --weights argument")
    return weights


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m scripts.scorer",
        description="Score and filter JSONL training samples by data quality.",
    )
    parser.add_argument("--input", required=True, help="Path to input JSONL file.")
    parser.add_argument("--output", required=True, help="Path to filtered kept JSONL output.")
    parser.add_argument(
        "--scored-output",
        default=None,
        help="Optional path to write all scored samples (kept and rejected) as JSONL.",
    )
    parser.add_argument(
        "--report",
        default=None,
        help="Optional path to write aggregate quality report JSON.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.65,
        help="Minimum composite quality score to keep a sample (default: 0.65).",
    )
    parser.add_argument(
        "--weights",
        default=None,
        help="Comma-separated dimension weights, e.g. relevance=0.35,completeness=0.25,uniqueness=0.20,style=0.20",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        weights = parse_weights(args.weights) if args.weights else dict(DEFAULT_WEIGHTS)
        config = ScorerConfig(weights=weights, threshold=args.threshold)
        raw_records = load_jsonl(args.input)
        samples = [Sample.from_dict(rec) for rec in raw_records]
        scored, report = score_samples(samples, config)

        kept_records = [item.to_record() for item in scored if item.kept]
        write_jsonl(args.output, kept_records)

        if args.scored_output:
            write_jsonl(args.scored_output, (item.to_record() for item in scored))

        if args.report:
            write_report(args.report, report)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0
