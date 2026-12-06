from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from .engine import (
    append_changelog,
    changelog_has_version,
    compute_records_sha256,
    compute_tone_distribution,
    split_dataset,
)
from .io import load_jsonl, write_jsonl, write_manifest
from .models import SplitConfig, VersionManifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m scripts.versioner",
        description=(
            "Create immutable, versioned, stratified train/val/test splits "
            "with checksums and changelog tracking."
        ),
    )
    parser.add_argument("--input", required=True, help="Path to scored input JSONL file.")
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Destination directory for train.jsonl, val.jsonl, test.jsonl, and manifest.json.",
    )
    parser.add_argument(
        "--version",
        required=True,
        help="Semantic version MAJOR.MINOR.PATCH (e.g. 1.0.0, without leading 'v').",
    )
    parser.add_argument(
        "--frozen-test",
        default=None,
        help="Optional path to previous test.jsonl to preserve verbatim as the frozen test set.",
    )
    parser.add_argument(
        "--changelog",
        default=None,
        help="Optional path to CHANGELOG.md to create or append this version entry.",
    )
    parser.add_argument(
        "--note",
        default="",
        help="Short description of what changed in this dataset version and why.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.70,
        help="Proportion of records allocated to train split (default: 0.70).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="Proportion of records allocated to val split (default: 0.15).",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.15,
        help="Proportion of records allocated to test split (default: 0.15).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--stratify-by",
        default="tone",
        help="Record field to stratify splits on (default: tone).",
    )
    parser.add_argument(
        "--run-dvc",
        action="store_true",
        help="Run 'dvc add <output-dir>' after writing the versioned snapshot.",
    )
    return parser


def _run_dvc_add(output_dir: Path) -> None:
    dvc_bin = shutil.which("dvc")
    if dvc_bin is None:
        raise RuntimeError(
            "DVC CLI ('dvc') is not installed or not on PATH. "
            "Install it with `pip install dvc` (or `brew install dvc`) and retry."
        )
    result = subprocess.run(
        [dvc_bin, "add", str(output_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        details = (result.stderr or result.stdout).strip()
        raise RuntimeError(f"'dvc add {output_dir}' failed (exit {result.returncode}): {details}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = SplitConfig(
            version=args.version,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
            stratify_by=args.stratify_by,
        )

        output_dir = Path(args.output_dir)
        manifest_path = output_dir / "manifest.json"
        if manifest_path.exists():
            raise ValueError(
                f"Refusing to overwrite existing version manifest at {manifest_path}; "
                "versioned dataset snapshots are immutable."
            )

        if args.changelog and changelog_has_version(args.changelog, config.version):
            raise ValueError(
                f"Version v{config.version} already exists in {args.changelog}; "
                "dataset versions are immutable."
            )

        records = load_jsonl(args.input)
        frozen_records = load_jsonl(args.frozen_test) if args.frozen_test else None

        result = split_dataset(records, config, frozen_test_records=frozen_records)

        source_sha256 = compute_records_sha256(records)
        split_sha256 = {
            "train": compute_records_sha256(result.train),
            "val": compute_records_sha256(result.val),
            "test": compute_records_sha256(result.test),
        }
        counts = {
            "train": len(result.train),
            "val": len(result.val),
            "test": len(result.test),
            "total": len(result.train) + len(result.val) + len(result.test),
        }
        tone_distribution = {
            "train": compute_tone_distribution(result.train, field=config.stratify_by),
            "val": compute_tone_distribution(result.val, field=config.stratify_by),
            "test": compute_tone_distribution(result.test, field=config.stratify_by),
        }

        manifest = VersionManifest(
            version=config.version,
            source_path=str(args.input),
            source_sha256=source_sha256,
            seed=config.seed,
            stratify_by=config.stratify_by,
            frozen_test_preserved=result.frozen_test_preserved,
            counts=counts,
            split_sha256=split_sha256,
            tone_distribution=tone_distribution,
            note=args.note,
        )

        write_jsonl(output_dir / "train.jsonl", result.train)
        write_jsonl(output_dir / "val.jsonl", result.val)
        write_jsonl(output_dir / "test.jsonl", result.test)
        write_manifest(manifest_path, manifest)

        if args.changelog:
            append_changelog(Path(args.changelog), manifest)

        if args.run_dvc:
            _run_dvc_add(output_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0
