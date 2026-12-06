from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
        )


def run_pipeline(
    work_dir: Path,
    *,
    count: int = 120,
    version: str = "1.0.0",
    threshold: float = 0.80,
    seed: int = 42,
) -> dict[str, object]:
    work_dir.mkdir(parents=True, exist_ok=True)
    raw_jsonl = work_dir / "raw" / "synthetic.jsonl"
    raw_report = work_dir / "raw" / "collection_report.json"
    cleaned_jsonl = work_dir / "processed" / "cleaned.jsonl"
    clean_report = work_dir / "processed" / "processing_report.json"
    scored_jsonl = work_dir / "scored" / "scored.jsonl"
    score_report = work_dir / "scored" / "quality_report.json"
    version_dir = work_dir / "versions" / f"v{version}"
    changelog_md = work_dir / "CHANGELOG.md"
    model_dir = work_dir / "models" / f"v{version}-baseline"
    eval_report = work_dir / "eval" / f"v{version}-eval.json"
    deploy_dir = work_dir / "deploy" / f"v{version}"
    latency_report = deploy_dir / "latency_report.json"

    py = sys.executable
    _run(
        [
            py, "-m", "scripts.generator",
            "--count", str(count),
            "--output", str(raw_jsonl),
            "--report", str(raw_report),
            "--seed", str(seed),
        ]
    )
    _run(
        [
            py, "-m", "scripts.cleaner",
            "--input", str(raw_jsonl),
            "--output", str(cleaned_jsonl),
            "--report", str(clean_report),
        ]
    )
    _run(
        [
            py, "-m", "scripts.scorer",
            "--input", str(cleaned_jsonl),
            "--output", str(scored_jsonl),
            "--report", str(score_report),
            "--threshold", str(threshold),
        ]
    )
    _run(
        [
            py, "-m", "scripts.versioner",
            "--input", str(scored_jsonl),
            "--output-dir", str(version_dir),
            "--version", version,
            "--changelog", str(changelog_md),
            "--note", f"E2E run v{version} (count={count}, threshold={threshold})",
            "--seed", str(seed),
        ]
    )
    _run(
        [
            py, "-m", "scripts.trainer",
            "--data-dir", str(version_dir),
            "--output-dir", str(model_dir),
            "--backend", "baseline",
            "--seed", str(seed),
        ]
    )
    _run(
        [
            py, "-m", "scripts.evaluator",
            "--checkpoint", str(model_dir),
            "--test", str(version_dir / "test.jsonl"),
            "--output", str(eval_report),
        ]
    )

    eval_data = json.loads(eval_report.read_text(encoding="utf-8"))
    decision = eval_data["promotion"]["decision"]
    deployed = False
    latency_data = None

    if decision == "KEEP":
        _run(
            [
                py, "-m", "scripts.deployer", "package",
                "--checkpoint", str(model_dir),
                "--output-dir", str(deploy_dir),
            ]
        )
        _run(
            [
                py, "-m", "scripts.deployer", "benchmark",
                "--backend", "local",
                "--checkpoint", str(model_dir),
                "--input", str(version_dir / "test.jsonl"),
                "--output", str(latency_report),
                "--limit", "20",
            ]
        )
        deployed = True
        latency_data = json.loads(latency_report.read_text(encoding="utf-8"))

    summary = {
        "work_dir": str(work_dir),
        "version": version,
        "collection": json.loads(raw_report.read_text(encoding="utf-8")),
        "cleaning": json.loads(clean_report.read_text(encoding="utf-8")),
        "scoring": json.loads(score_report.read_text(encoding="utf-8")),
        "manifest": json.loads((version_dir / "manifest.json").read_text(encoding="utf-8")),
        "evaluation": eval_data,
        "deployed": deployed,
        "latency": latency_data,
    }
    (work_dir / "e2e_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m scripts.run_e2e",
        description="Run the complete data-centric ML pipeline end-to-end.",
    )
    parser.add_argument("--work-dir", required=True, help="Output directory for pipeline artifacts.")
    parser.add_argument("--count", type=int, default=120, help="Number of synthetic samples (default: 120).")
    parser.add_argument("--version", default="1.0.0", help="Semantic dataset version (default: 1.0.0).")
    parser.add_argument("--threshold", type=float, default=0.80, help="Quality score threshold (default: 0.80).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    args = parser.parse_args(argv)

    try:
        summary = run_pipeline(
            Path(args.work_dir),
            count=args.count,
            version=args.version,
            threshold=args.threshold,
            seed=args.seed,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "version": summary["version"],
                "kept_after_scoring": summary["scoring"]["kept"],
                "decision": summary["evaluation"]["promotion"]["decision"],
                "deployed": summary["deployed"],
                "p95_ms": summary["latency"]["p95_ms"] if summary["latency"] else None,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
