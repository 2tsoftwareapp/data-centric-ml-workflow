from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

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
_DEFAULT_REPLAY_RATIO = float(_PARAMS["train"]["replay_ratio"])
_DEFAULT_MIN_WIN_RATE = float(_PARAMS["evaluate"]["min_bridge_win_rate"])
_SMOKE_TRAIN_BACKEND = "baseline"
_SMOKE_BENCHMARK_BACKEND = "local"


def _run(cmd: list[str], *, allowed_codes: tuple[int, ...] = (0,)) -> int:
    proc = subprocess.run(cmd, cwd=_REPO_ROOT, capture_output=True, text=True, check=False)
    if proc.returncode not in allowed_codes:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
        )
    return proc.returncode


def _bump_minor(version: str) -> str:
    parts = version.strip().lstrip("v").split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        raise ValueError(f"Expected semantic version X.Y.Z, got {version!r}")
    return f"{parts[0]}.{int(parts[1]) + 1}.0"


def _append_promotion_to_changelog(
    changelog_md: Path,
    version: str,
    eval_data: dict[str, Any],
) -> None:
    promo = eval_data["promotion"]
    metrics = eval_data["metrics"]
    bridge = eval_data.get("bridge")
    decision = promo["decision"]
    reasons = "; ".join(promo.get("reasons") or []) or "all gates passed"

    lines = [
        f"- **Promotion (`v{version}`)**: `{decision}` "
        f"(mean_quality={metrics['mean_quality_score']}, dup_rate={metrics['dup_rate']}, "
        f"reasons: {reasons})"
    ]
    if isinstance(bridge, dict):
        lines.append(
            f"- **Bridge vs baseline (`v{version}`)**: "
            f"win_rate={bridge['candidate_win_rate']} "
            f"(W={bridge['candidate_wins']}/L={bridge['baseline_wins']}/T={bridge['ties']}), "
            f"quality_delta={bridge['quality_delta']:+.4f}, "
            f"token_f1_delta={bridge['token_f1_delta']:+.4f}"
        )
    entry = "\n".join(lines) + "\n"
    existing = changelog_md.read_text(encoding="utf-8") if changelog_md.exists() else ""
    sep = "" if (not existing or existing.endswith("\n")) else "\n"
    changelog_md.write_text(existing + sep + entry, encoding="utf-8")


def _merge_scored_jsonl(paths: list[Path], out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen_ids: set[str] = set()
    written = 0
    with out_path.open("w", encoding="utf-8") as handle:
        for src in paths:
            for raw_line in src.read_text(encoding="utf-8").splitlines():
                stripped = raw_line.strip()
                if not stripped:
                    continue
                rec = json.loads(stripped)
                rec_id = str(rec.get("id", "")).strip()
                if rec_id and rec_id in seen_ids:
                    continue
                if rec_id:
                    seen_ids.add(rec_id)
                handle.write(stripped + "\n")
                written += 1
    return written


def run_pipeline(
    work_dir: Path,
    *,
    count: int = _DEFAULT_COUNT,
    version: str = _DEFAULT_VERSION,
    threshold: float = _DEFAULT_THRESHOLD,
    seed: int = _DEFAULT_SEED,
    max_dup_rate: float = _DEFAULT_MAX_DUP_RATE,
    min_quality_score: float = _DEFAULT_MIN_QUALITY_SCORE,
) -> dict[str, Any]:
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
            "--backend", _SMOKE_TRAIN_BACKEND,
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
    _append_promotion_to_changelog(changelog_md, version, eval_data)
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
                "--backend", _SMOKE_BENCHMARK_BACKEND,
                "--checkpoint", str(model_dir),
                "--input", str(version_dir / "test.jsonl"),
                "--output", str(latency_report),
                "--limit", str(_DEFAULT_BENCHMARK_LIMIT),
                "--target-p95-ms", str(_DEFAULT_MAX_P95_LATENCY_MS),
            ]
        )
        latency_data = json.loads(latency_report.read_text(encoding="utf-8"))
        deployed = bool(latency_data.get("passed_gate"))

    summary: dict[str, Any] = {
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


def run_bridge_pipeline(
    work_dir: Path,
    *,
    count: int = _DEFAULT_COUNT,
    version: str = _DEFAULT_VERSION,
    bridge_count: int | None = None,
    bridge_version: str | None = None,
    threshold: float = _DEFAULT_THRESHOLD,
    seed: int = _DEFAULT_SEED,
    bridge_seed: int | None = None,
    max_dup_rate: float = _DEFAULT_MAX_DUP_RATE,
    min_quality_score: float = _DEFAULT_MIN_QUALITY_SCORE,
    replay_ratio: float = _DEFAULT_REPLAY_RATIO,
    min_win_rate: float = _DEFAULT_MIN_WIN_RATE,
) -> dict[str, Any]:
    """Run a 2-version bridge workflow: v(N) -> add batch as v(N+1) with frozen test -> continue-train with replay -> pairwise eval."""
    next_count = count if bridge_count is None else bridge_count
    next_version = _bump_minor(version) if bridge_version is None else bridge_version
    next_seed = seed + 1 if bridge_seed is None else bridge_seed

    if count < _MIN_E2E_COUNT:
        raise ValueError(f"count must be >= {_MIN_E2E_COUNT}, got {count}")
    if next_count < _MIN_E2E_COUNT:
        raise ValueError(f"bridge_count must be >= {_MIN_E2E_COUNT}, got {next_count}")
    if next_version == version:
        raise ValueError(f"bridge_version must differ from version ({version!r})")
    if not (0.0 <= replay_ratio <= 1.0):
        raise ValueError(f"replay_ratio must be in [0.0, 1.0], got {replay_ratio}")
    if not (0.0 <= min_win_rate <= 1.0):
        raise ValueError(f"min_win_rate must be in [0.0, 1.0], got {min_win_rate}")

    work_dir = work_dir.resolve()
    v1_dir = work_dir / "versions" / f"v{version}"
    v2_dir = work_dir / "versions" / f"v{next_version}"
    for v_tag, v_path in ((version, v1_dir), (next_version, v2_dir)):
        manifest_path = v_path / "manifest.json"
        if manifest_path.exists():
            raise ValueError(
                f"Version v{v_tag} already exists at {manifest_path}. "
                "Use a fresh --work-dir or bump --version."
            )

    work_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    changelog_md = work_dir / "CHANGELOG.md"

    # --- Stage A: Baseline v(N) ---
    v1_raw = work_dir / "raw" / f"v{version}_synthetic.jsonl"
    v1_raw_report = work_dir / "raw" / f"v{version}_collection_report.json"
    v1_clean = work_dir / "processed" / f"v{version}_cleaned.jsonl"
    v1_clean_report = work_dir / "processed" / f"v{version}_processing_report.json"
    v1_scored = work_dir / "scored" / f"v{version}_scored.jsonl"
    v1_score_report = work_dir / "scored" / f"v{version}_quality_report.json"
    v1_model_dir = work_dir / "models" / f"v{version}-baseline"
    v1_eval_report = work_dir / "eval" / f"v{version}-eval.json"

    _run([py, "-m", "scripts.generator", "--count", str(count), "--output", str(v1_raw), "--report", str(v1_raw_report), "--seed", str(seed)])
    _run([py, "-m", "scripts.cleaner", "--input", str(v1_raw), "--output", str(v1_clean), "--report", str(v1_clean_report)])
    _run([py, "-m", "scripts.scorer", "--input", str(v1_clean), "--output", str(v1_scored), "--report", str(v1_score_report), "--threshold", str(threshold)])
    _run([
        py, "-m", "scripts.versioner",
        "--input", str(v1_scored),
        "--output-dir", str(v1_dir),
        "--version", version,
        "--changelog", str(changelog_md),
        "--note", f"Bridge baseline v{version} (count={count}, threshold={threshold})",
        "--seed", str(seed),
    ])
    _run([
        py, "-m", "scripts.trainer",
        "--data-dir", str(v1_dir),
        "--output-dir", str(v1_model_dir),
        "--backend", _SMOKE_TRAIN_BACKEND,
        "--seed", str(seed),
    ])
    _run(
        [
            py, "-m", "scripts.evaluator",
            "--checkpoint", str(v1_model_dir),
            "--test", str(v1_dir / "test.jsonl"),
            "--output", str(v1_eval_report),
            "--max-dup-rate", str(max_dup_rate),
            "--min-quality-score", str(min_quality_score),
            "--max-p95-latency-ms", str(_DEFAULT_MAX_P95_LATENCY_MS),
        ],
        allowed_codes=(0, 2),
    )
    v1_eval_data = json.loads(v1_eval_report.read_text(encoding="utf-8"))
    _append_promotion_to_changelog(changelog_md, version, v1_eval_data)

    # --- Stage B: Candidate v(N+1) with frozen test + continue-training replay ---
    v2_batch_raw = work_dir / "raw" / f"v{next_version}_batch.jsonl"
    v2_batch_raw_report = work_dir / "raw" / f"v{next_version}_collection_report.json"
    v2_batch_clean = work_dir / "processed" / f"v{next_version}_batch_cleaned.jsonl"
    v2_batch_clean_report = work_dir / "processed" / f"v{next_version}_processing_report.json"
    v2_batch_scored = work_dir / "scored" / f"v{next_version}_batch_scored.jsonl"
    v2_batch_score_report = work_dir / "scored" / f"v{next_version}_quality_report.json"
    v2_combined_scored = work_dir / "scored" / f"v{next_version}_combined_scored.jsonl"
    v2_model_dir = work_dir / "models" / f"v{next_version}-baseline"
    v2_eval_report = work_dir / "eval" / f"v{next_version}-eval.json"
    v2_deploy_dir = work_dir / "deploy" / f"v{next_version}"
    v2_latency_report = v2_deploy_dir / "latency_report.json"

    _run([
        py, "-m", "scripts.generator",
        "--count", str(next_count),
        "--output", str(v2_batch_raw),
        "--report", str(v2_batch_raw_report),
        "--seed", str(next_seed),
        "--id-prefix", "gc-b",
    ])
    _run([py, "-m", "scripts.cleaner", "--input", str(v2_batch_raw), "--output", str(v2_batch_clean), "--report", str(v2_batch_clean_report)])
    _run([py, "-m", "scripts.scorer", "--input", str(v2_batch_clean), "--output", str(v2_batch_scored), "--report", str(v2_batch_score_report), "--threshold", str(threshold)])
    _merge_scored_jsonl([v1_scored, v2_batch_scored], v2_combined_scored)

    _run([
        py, "-m", "scripts.versioner",
        "--input", str(v2_combined_scored),
        "--output-dir", str(v2_dir),
        "--version", next_version,
        "--frozen-test", str(v1_dir / "test.jsonl"),
        "--changelog", str(changelog_md),
        "--note", f"Bridge candidate v{next_version} (+{next_count} batch, frozen test from v{version})",
        "--seed", str(seed),
    ])
    _run([
        py, "-m", "scripts.trainer",
        "--data-dir", str(v2_dir),
        "--output-dir", str(v2_model_dir),
        "--backend", _SMOKE_TRAIN_BACKEND,
        "--previous-checkpoint", str(v1_model_dir),
        "--replay-ratio", str(replay_ratio),
        "--seed", str(seed),
    ])
    _run(
        [
            py, "-m", "scripts.evaluator",
            "--checkpoint", str(v2_model_dir),
            "--baseline-checkpoint", str(v1_model_dir),
            "--test", str(v2_dir / "test.jsonl"),
            "--output", str(v2_eval_report),
            "--max-dup-rate", str(max_dup_rate),
            "--min-quality-score", str(min_quality_score),
            "--max-p95-latency-ms", str(_DEFAULT_MAX_P95_LATENCY_MS),
            "--min-win-rate", str(min_win_rate),
        ],
        allowed_codes=(0, 2),
    )

    v2_eval_data = json.loads(v2_eval_report.read_text(encoding="utf-8"))
    _append_promotion_to_changelog(changelog_md, next_version, v2_eval_data)
    decision = v2_eval_data["promotion"]["decision"]
    deployed = False
    latency_data = None

    if decision == "KEEP":
        _run([
            py, "-m", "scripts.deployer", "package",
            "--checkpoint", str(v2_model_dir),
            "--output-dir", str(v2_deploy_dir),
            "--eval-report", str(v2_eval_report),
        ])
        _run([
            py, "-m", "scripts.deployer", "benchmark",
            "--backend", _SMOKE_BENCHMARK_BACKEND,
            "--checkpoint", str(v2_model_dir),
            "--input", str(v2_dir / "test.jsonl"),
            "--output", str(v2_latency_report),
            "--limit", str(_DEFAULT_BENCHMARK_LIMIT),
            "--target-p95-ms", str(_DEFAULT_MAX_P95_LATENCY_MS),
        ])
        latency_data = json.loads(v2_latency_report.read_text(encoding="utf-8"))
        deployed = bool(latency_data.get("passed_gate"))

    summary: dict[str, Any] = {
        "work_dir": str(work_dir),
        "mode": "bridge",
        "version": next_version,
        "baseline_version": version,
        "replay_ratio": replay_ratio,
        "min_win_rate": min_win_rate,
        "baseline_run": {
            "version": version,
            "collection": json.loads(v1_raw_report.read_text(encoding="utf-8")),
            "scoring": json.loads(v1_score_report.read_text(encoding="utf-8")),
            "manifest": json.loads((v1_dir / "manifest.json").read_text(encoding="utf-8")),
            "checkpoint_meta": json.loads((v1_model_dir / "checkpoint_meta.json").read_text(encoding="utf-8")),
            "evaluation": v1_eval_data,
        },
        "candidate_run": {
            "version": next_version,
            "collection": json.loads(v2_batch_raw_report.read_text(encoding="utf-8")),
            "scoring": json.loads(v2_batch_score_report.read_text(encoding="utf-8")),
            "manifest": json.loads((v2_dir / "manifest.json").read_text(encoding="utf-8")),
            "checkpoint_meta": json.loads((v2_model_dir / "checkpoint_meta.json").read_text(encoding="utf-8")),
            "evaluation": v2_eval_data,
        },
        "evaluation": v2_eval_data,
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
    parser.add_argument(
        "--bridge",
        action="store_true",
        help="Run a 2-version bridge flow: v(N) -> add batch as v(N+1) with frozen test -> continue-train with replay -> pairwise eval.",
    )
    parser.add_argument(
        "--bridge-count",
        type=int,
        default=None,
        help="Number of new synthetic samples for the v(N+1) bridge batch (default: same as --count).",
    )
    parser.add_argument(
        "--bridge-version",
        default=None,
        help="Target MINOR version for bridge candidate (default: next minor of --version).",
    )
    parser.add_argument(
        "--bridge-seed",
        type=int,
        default=None,
        help="Random seed for the v(N+1) bridge batch (default: --seed + 1).",
    )
    parser.add_argument(
        "--replay-ratio",
        type=float,
        default=_DEFAULT_REPLAY_RATIO,
        help=f"Replay buffer ratio for continue-training (default: {_DEFAULT_REPLAY_RATIO} from params.yaml).",
    )
    parser.add_argument(
        "--min-win-rate",
        type=float,
        default=_DEFAULT_MIN_WIN_RATE,
        help=f"Minimum pairwise candidate win-rate for bridge promotion (default: {_DEFAULT_MIN_WIN_RATE} from params.yaml).",
    )
    args = parser.parse_args(argv)

    try:
        if args.bridge:
            summary = run_bridge_pipeline(
                Path(args.work_dir).resolve(),
                count=args.count,
                version=args.version,
                bridge_count=args.bridge_count,
                bridge_version=args.bridge_version,
                threshold=args.threshold,
                seed=args.seed,
                bridge_seed=args.bridge_seed,
                max_dup_rate=args.max_dup_rate,
                min_quality_score=args.min_quality_score,
                replay_ratio=args.replay_ratio,
                min_win_rate=args.min_win_rate,
            )
        else:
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
    bridge = summary["evaluation"].get("bridge")
    payload: dict[str, Any] = {
        "version": summary["version"],
        "decision": decision,
        "deployed": deployed,
        "p95_ms": summary["latency"]["p95_ms"] if summary["latency"] else None,
    }
    if args.bridge:
        payload["baseline_version"] = summary["baseline_version"]
        payload["candidate_win_rate"] = bridge["candidate_win_rate"] if isinstance(bridge, dict) else None
        payload["quality_delta"] = bridge["quality_delta"] if isinstance(bridge, dict) else None
        payload["token_f1_delta"] = bridge["token_f1_delta"] if isinstance(bridge, dict) else None
    else:
        payload["kept_after_scoring"] = summary["scoring"]["kept"]
    print(json.dumps(payload, ensure_ascii=False))
    return 0 if (decision == "KEEP" and deployed) else 2


if __name__ == "__main__":
    raise SystemExit(main())
