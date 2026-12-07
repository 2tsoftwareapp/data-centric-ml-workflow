from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from .engine import clean_records
from .io import load_jsonl, write_jsonl, write_report
from .models import CleanerConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m scripts.cleaner",
        description="Clean, normalize, mask PII, and deduplicate JSONL training samples.",
    )
    parser.add_argument("--input", required=True, help="Path to raw input JSONL file.")
    parser.add_argument("--output", required=True, help="Path to cleaned output JSONL file.")
    parser.add_argument(
        "--report",
        default=None,
        help="Optional path to write processing report JSON.",
    )
    parser.add_argument(
        "--near-dedup-threshold",
        type=float,
        default=0.50,
        help="Jaccard similarity threshold for near-duplicate removal (default: 0.50).",
    )
    parser.add_argument(
        "--no-pii-mask",
        action="store_true",
        help="Disable PII masking (email, phone, ID numbers).",
    )
    parser.add_argument(
        "--no-nfc",
        action="store_true",
        help="Disable Unicode NFC normalization.",
    )
    parser.add_argument(
        "--dedup-skeleton",
        action="store_true",
        help="Also drop slot-swapped template duplicates (numbers/times/proper nouns masked).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = CleanerConfig(
            near_dedup_threshold=args.near_dedup_threshold,
            mask_pii=not args.no_pii_mask,
            normalize_nfc=not args.no_nfc,
            dedup_skeleton=args.dedup_skeleton,
        )
        raw_records = load_jsonl(args.input)
        cleaned, report = clean_records(raw_records, config)
        write_jsonl(args.output, cleaned)
        if args.report:
            write_report(args.report, report)
    except (OSError, RecursionError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0
