from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.common.params import load_params  # noqa: E402

_MIN_E2E_COUNT = 20
_PARAMS = load_params()
_DEFAULT_COUNT = int(_PARAMS["smoke_test"]["count"])
_DEFAULT_VERSION = str(_PARAMS["data"]["version"])
_DEFAULT_THRESHOLD = float(_PARAMS["smoke_test"]["threshold"])
_DEFAULT_SEED = int(_PARAMS["data"]["seed"])
_DEFAULT_MAX_DUP_RATE = float(_PARAMS["smoke_test"]["max_dup_rate"])
_DEFAULT_MIN_QUALITY_SCORE = float(_PARAMS["smoke_test"]["min_quality_score"])
_DEFAULT_MAX_P95_LATENCY_MS = float(_PARAMS["evaluate"]["max_p95_latency_ms"])
_DEFAULT_BENCHMARK_LIMIT = int(_PARAMS["smoke_test"]["benchmark_limit"])
_DEFAULT_TRAIN_BACKEND = str(_PARAMS["train"]["backend"])
_DEFAULT_BENCHMARK_BACKEND = str(_PARAMS["deploy"]["benchmark_backend"])


def _run(cmd: list[str], *, allowed_codes: tuple[int, ...] = (0,)) -> int:
    proc = subprocess.run(cmd, cwd=_REPO_ROOT, capture_output=True, text=True, check=False)
    if proc.returncode not in allowed_codes:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
        )
    return proc.returncode


def run_pipeline(
    work_dir: Path,
    *,
    count: int = _DEFAULT_COUNT,
    version: str = _DEFAULT_VERSION,
    threshold: float = _DEFAULT_THRESHOLD,
    seed: int = _DEFAULT_SEED,
    max_dup_rate: float = _DEFAULT_MAX_DUP_RATE,
    min_quality_score: float = _DEFAULT_MIN_QUALITY_SCORE,
) -> dict[str, object]:
    if count < _MIN_E2E_COUNT:
        raise ValueError(
            f"count must be >= {_MIN_E2E_COUNT} to produce non-empty train/val/test splits, got {count}"
        )

    work_dir = work_dir.resolve()
    version_dir = work_dir / "versions" / f"v{version}"
    existing_manifest = version_dir / "manifest.json"
    if existing_manifest.exists():
        raise ValueError(
            f"Version v{version} already exists at {existing_manifest}. "
            "Use a fresh --work-dir or bump --version."
        )

    work_dir.mkdir(parents=True, exist_ok=True)
    raw_jsonl = work_dir / "raw" / "synthetic.jsonl"
    raw_report = work_dir / "raw" / "collection_report.json"
    cleaned_jsonl = work_dir / "processed" / "cleaned.jsonl"
    clean_report = work_dir / "processed" / "processing_report.json"
    scored_jsonl = work_dir / "scored" / "scored.jsonl"
    score_report = work_dir / "scored" / "quality_report.json"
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
            "--backend", _DEFAULT_TRAIN_BACKEND,
            "--seed", str(seed),
        ]
    )
    _run(
        [
            py, "-m", "scripts.evaluator",
            "--checkpoint", str(model_dir),
            "--test", str(version_dir / "test.jsonl"),
            "--output", str(eval_report),
            "--max-dup-rate", str(max_dup_rate),
            "--min-quality-score", str(min_quality_score),
            "--max-p95-latency-ms", str(_DEFAULT_MAX_P95_LATENCY_MS),
        ],
        allowed_codes=(0, 2),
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
                "--eval-report", str(eval_report),
            ]
        )
        _run(
            [
                py, "-m", "scripts.deployer", "benchmark",
                "--backend", _DEFAULT_BENCHMARK_BACKEND,
                "--checkpoint", str(model_dir),
                "--input", str(version_dir / "test.jsonl"),
                "--output", str(latency_report),
                "--limit", str(_DEFAULT_BENCHMARK_LIMIT),
                "--target-p95-ms", str(_DEFAULT_MAX_P95_LATENCY_MS),
            ]
        )
        latency_data = json.loads(latency_report.read_text(encoding="utf-8"))
        deployed = bool(latency_data.get("passed_gate"))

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
    parser.add_argument(
        "--count",
        type=int,
        default=_DEFAULT_COUNT,
        help=f"Number of synthetic samples (default: {_DEFAULT_COUNT} from params.yaml, minimum: 20).",
    )
    parser.add_argument(
        "--version",
        default=_DEFAULT_VERSION,
        help=f"Semantic dataset version (default: {_DEFAULT_VERSION} from params.yaml).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=_DEFAULT_THRESHOLD,
        help=f"Quality score smoke-test threshold (default: {_DEFAULT_THRESHOLD} from params.yaml; strict MVP is {_PARAMS['data']['threshold']}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=_DEFAULT_SEED,
        help=f"Random seed (default: {_DEFAULT_SEED} from params.yaml).",
    )
    parser.add_argument(
        "--max-dup-rate",
        type=float,
        default=_DEFAULT_MAX_DUP_RATE,
        help=f"Maximum allowed duplicate prediction rate (default: {_DEFAULT_MAX_DUP_RATE} from params.yaml; strict MVP is {_PARAMS['evaluate']['max_dup_rate']}).",
    )
    parser.add_argument(
        "--min-quality-score",
        type=float,
        default=_DEFAULT_MIN_QUALITY_SCORE,
        help=f"Minimum mean quality score for evaluator gate (default: {_DEFAULT_MIN_QUALITY_SCORE} from params.yaml).",
    )
    args = parser.parse_args(argv)

    try:
        summary = run_pipeline(
            Path(args.work_dir).resolve(),
            count=args.count,
            version=args.version,
            threshold=args.threshold,
            seed=args.seed,
            max_dup_rate=args.max_dup_rate,
            min_quality_score=args.min_quality_score,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    decision = summary["evaluation"]["promotion"]["decision"]
    deployed = bool(summary["deployed"])
    print(
        json.dumps(
            {
                "version": summary["version"],
                "kept_after_scoring": summary["scoring"]["kept"],
                "decision": decision,
                "deployed": deployed,
                "p95_ms": summary["latency"]["p95_ms"] if summary["latency"] else None,
            },
            ensure_ascii=False,
        )
    )
    return 0 if (decision == "KEEP" and deployed) else 2


if __name__ == "__main__":
    raise SystemExit(main())
