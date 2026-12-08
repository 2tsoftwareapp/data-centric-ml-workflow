from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from scripts.common.params import load_params
from scripts.common.paths import find_project_root
from scripts.evaluator.engine import bootstrap_bridge_ci

DEFAULT_RUNS_PATH = Path("eval/runs.jsonl")
DEFAULT_MARKDOWN_PATH = Path("eval/LEADERBOARD.md")

REQUIRED_RUN_KEYS: frozenset[str] = frozenset(
    {
        "run_id",
        "code_version",
        "data_version",
        "base_model",
        "method",
        "hp",
        "seed",
        "train_metrics",
        "eval_metrics",
        "hardware",
        "promotion",
        "eval_report",
        "train_meta",
    }
)

NON_NULL_KEYS: tuple[str, ...] = (
    "run_id",
    "code_version",
    "data_version",
    "base_model",
    "seed",
    "hardware",
)

VALID_METHODS: frozenset[str] = frozenset(
    {"scratch", "continue", "dpo", "orpo", "baseline", "quantized"}
)


def _repo_root() -> Path:
    return find_project_root(fallback=Path(__file__).resolve().parents[1])


def _normalize_repo_path(path: str | Path, *, allow_external: bool = False) -> str:
    p = Path(path)
    root = _repo_root().resolve()
    resolved = p.resolve() if p.is_absolute() else (root / p).resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        if allow_external:
            return p.as_posix()
        raise ValueError(
            f"Artifact path {path!r} lies outside the repository root ({root}); "
            "pass a repo-relative path so runs.jsonl stays portable."
        )


def validate_run_entry(entry: dict[str, Any]) -> None:
    """Validate that a leaderboard run entry contains all required schema keys and non-null identity fields."""
    missing = sorted(REQUIRED_RUN_KEYS - set(entry.keys()))
    if missing:
        raise ValueError(f"Run entry missing required keys: {missing}")
    for key in NON_NULL_KEYS:
        val = entry.get(key)
        if val is None or (isinstance(val, str) and not val.strip()):
            raise ValueError(
                f"Run entry field {key!r} must be non-null/non-empty (pass --{key.replace('_', '-')} if absent from meta)"
            )
    if entry["method"] not in VALID_METHODS:
        raise ValueError(
            f"method must be one of {sorted(VALID_METHODS)}, got {entry['method']!r}"
        )
    if entry["promotion"] not in {"KEEP", "DISCARD"}:
        raise ValueError(f"promotion must be KEEP or DISCARD, got {entry['promotion']!r}")
    if not isinstance(entry["hp"], dict):
        raise ValueError("hp must be a dict")
    if not isinstance(entry["train_metrics"], dict):
        raise ValueError("train_metrics must be a dict")
    if not isinstance(entry["eval_metrics"], dict):
        raise ValueError("eval_metrics must be a dict")


def load_runs(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    runs: list[dict[str, Any]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        entry = json.loads(line)
        if not isinstance(entry, dict):
            raise ValueError(f"{path}:{line_no}: expected JSON object")
        validate_run_entry(entry)
        runs.append(entry)
    return runs


def save_runs(path: Path, runs: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for entry in runs:
            validate_run_entry(entry)
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _compute_fallback_win_rate_ci95(
    eval_data: dict[str, Any],
) -> tuple[list[float] | None, str | None]:
    bridge = eval_data.get("bridge")
    if not isinstance(bridge, dict):
        return None, None
    existing = bridge.get("win_rate_ci95")
    if isinstance(existing, (list, tuple)) and len(existing) == 2:
        return [round(float(existing[0]), 4), round(float(existing[1]), 4)], "evaluator"

    # Prefer per-turn pairwise_details order when available; otherwise fall back to aggregate W/L/T counts.
    details = eval_data.get("pairwise_details")
    scores: list[float] = []
    source: str | None = None
    if isinstance(details, list) and details:
        mapping = {"candidate": 1.0, "tie": 0.5, "baseline": 0.0}
        for row in details:
            outcome = row.get("heuristic") if isinstance(row, dict) else None
            if outcome in mapping:
                scores.append(mapping[outcome])
        if scores:
            source = "pairwise_details"
    if not scores:
        w = bridge.get("candidate_wins")
        l = bridge.get("baseline_wins")
        t = bridge.get("ties")
        if all(isinstance(v, int) and v >= 0 for v in (w, l, t)) and (w + l + t) > 0:
            scores = [1.0] * w + [0.0] * l + [0.5] * t
            source = "aggregate_counts"
    if not scores:
        return None, None
    zeros = [0.0] * len(scores)
    lo, hi = bootstrap_bridge_ci(scores, zeros, zeros, n_resamples=1000, seed=42)["win_rate_ci95"]
    return [round(lo, 4), round(hi, 4)], source


def build_run_entry(
    *,
    run_id: str,
    eval_report_path: str | Path,
    method: str,
    train_meta_path: str | Path | None = None,
    params_path: str | Path | None = None,
    params_section: str | None = None,
    data_version: str | None = None,
    code_version: str | None = None,
    base_model: str | None = None,
    seed: int | None = None,
    hardware: str | None = None,
    allow_external_paths: bool = False,
) -> dict[str, Any]:
    """Construct a leaderboard entry purely from committed eval/meta JSON and params."""
    eval_path = Path(eval_report_path).resolve()
    eval_data = json.loads(eval_path.read_text(encoding="utf-8"))

    meta_data: dict[str, Any] = {}
    annotations: dict[str, Any] = {}
    meta_str: str | None = None
    if train_meta_path is not None:
        m_path = Path(train_meta_path).resolve()
        raw_meta = json.loads(m_path.read_text(encoding="utf-8"))
        if isinstance(raw_meta, dict) and isinstance(raw_meta.get("checkpoint_meta"), dict):
            meta_data = raw_meta["checkpoint_meta"]
            annotations = raw_meta.get("annotations") if isinstance(raw_meta.get("annotations"), dict) else {}
        elif isinstance(raw_meta, dict):
            meta_data = raw_meta
        meta_str = _normalize_repo_path(m_path, allow_external=allow_external_paths)

    param_cfg: dict[str, Any] = {}
    if params_section is not None:
        p_path = Path(params_path) if params_path is not None else Path("params.yaml")
        all_params = load_params(p_path)
        if params_section not in all_params:
            raise KeyError(f"Section {params_section!r} not found in {p_path}")
        param_cfg = all_params[params_section]

    metrics = eval_data.get("metrics") or {}
    bridge = eval_data.get("bridge") or {}
    promotion = (eval_data.get("promotion") or {}).get("decision")

    hw_meta = meta_data.get("hardware") if isinstance(meta_data.get("hardware"), dict) else {}
    resolved_hardware = (
        hardware
        or hw_meta.get("gpu_name")
        or param_cfg.get("gpu")
        or (eval_data.get("inference") or {}).get("backend")
    )

    if method in {"baseline", "quantized"}:
        hp: dict[str, Any] = {}
    else:
        lora_r = meta_data.get("lora_r", param_cfg.get("lora_r"))
        lora_alpha = meta_data.get("lora_alpha", param_cfg.get("lora_alpha", lora_r))
        hp = {
            "epochs": meta_data.get("epochs", param_cfg.get("epochs")),
            "learning_rate": meta_data.get("learning_rate", param_cfg.get("learning_rate")),
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "replay_ratio": meta_data.get("replay_ratio", param_cfg.get("replay_ratio")),
            "replay_samples": meta_data.get("replay_samples"),
        }

    train_metrics: dict[str, Any] = {
        "train_samples": meta_data.get("train_samples"),
        "val_samples": meta_data.get("val_samples"),
        "total_effective_samples": meta_data.get("total_effective_samples"),
        "train_loss": meta_data.get("train_loss", annotations.get("train_loss")),
        "val_loss": meta_data.get("val_loss", annotations.get("val_loss")),
        "training_time_sec": meta_data.get("training_time_sec"),
        "peak_vram_gb": hw_meta.get("peak_vram_gb"),
        "packages": meta_data.get("packages"),
        "trainer_import_source": meta_data.get("trainer_import_source"),
    }

    win_rate_ci95, win_rate_ci95_source = _compute_fallback_win_rate_ci95(eval_data)
    eval_metrics: dict[str, Any] = {
        "num_samples": metrics.get("num_samples"),
        "test_sha256": eval_data.get("test_sha256"),
        "frozen_test_verified": eval_data.get("frozen_test_verified"),
        "mean_quality_score": metrics.get("mean_quality_score"),
        "mean_token_f1": metrics.get("mean_token_f1"),
        "empty_rate": metrics.get("empty_rate"),
        "off_topic_rate": metrics.get("off_topic_rate"),
        "dup_rate": metrics.get("dup_rate"),
        "candidate_win_rate": bridge.get("candidate_win_rate"),
        "win_rate_ci95": win_rate_ci95,
        "win_rate_ci95_source": win_rate_ci95_source,
        "baseline_checkpoint_dir": bridge.get("baseline_checkpoint_dir"),
        "latency_p95_ms": metrics.get("latency_p95_ms"),
    }

    resolved_seed = seed if seed is not None else meta_data.get("seed", param_cfg.get("seed"))
    entry: dict[str, Any] = {
        "run_id": run_id,
        "code_version": code_version or meta_data.get("code_version"),
        "data_version": data_version or meta_data.get("dataset_version"),
        "base_model": base_model or meta_data.get("base_model") or param_cfg.get("base_model"),
        "method": method,
        "hp": hp,
        "seed": resolved_seed,
        "train_metrics": train_metrics,
        "eval_metrics": eval_metrics,
        "hardware": resolved_hardware,
        "promotion": promotion,
        "eval_report": _normalize_repo_path(eval_path, allow_external=allow_external_paths),
        "train_meta": meta_str,
    }
    validate_run_entry(entry)
    return entry


def upsert_run(runs: list[dict[str, Any]], entry: dict[str, Any]) -> list[dict[str, Any]]:
    validate_run_entry(entry)
    updated: list[dict[str, Any]] = []
    replaced = False
    for existing in runs:
        if existing["run_id"] == entry["run_id"]:
            updated.append(entry)
            replaced = True
        else:
            updated.append(existing)
    if not replaced:
        updated.append(entry)
    return updated


def _fmt_float(val: Any, digits: int = 4) -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
        return f"{val:.{digits}f}"
    return "—"


def _fmt_pct(val: Any) -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
        return f"{val * 100:.2f}%"
    return "—"


def _fmt_ci(ci: Any) -> str:
    if isinstance(ci, (list, tuple)) and len(ci) == 2:
        return f"[{float(ci[0]) * 100:.1f}%, {float(ci[1]) * 100:.1f}%]"
    if isinstance(ci, dict) and "low" in ci and "high" in ci:
        return f"[{float(ci['low']) * 100:.1f}%, {float(ci['high']) * 100:.1f}%]"
    return "—"


def _fmt_hp(hp: dict[str, Any]) -> str:
    parts: list[str] = []
    if hp.get("epochs") is not None:
        parts.append(f"ep={int(hp['epochs'])}")
    if hp.get("learning_rate") is not None:
        parts.append(f"lr={float(hp['learning_rate']):g}")
    if hp.get("lora_r") is not None:
        alpha = hp.get("lora_alpha", hp["lora_r"])
        parts.append(f"r/a={int(hp['lora_r'])}/{int(alpha)}")
    if hp.get("replay_ratio") is not None:
        rep = f"rep={float(hp['replay_ratio']):g}"
        if hp.get("replay_samples") is not None:
            rep += f"({int(hp['replay_samples'])})"
        parts.append(rep)
    return ", ".join(parts) if parts else "—"


def _rel_link(target: str, md_dir: Path) -> str:
    return Path(os.path.relpath(target, md_dir.as_posix())).as_posix()


def render_markdown(
    runs: Sequence[dict[str, Any]],
    *,
    markdown_path: Path = DEFAULT_MARKDOWN_PATH,
) -> str:
    """Render a deterministic Markdown leaderboard from validated run entries."""
    sorted_runs = sorted(
        runs,
        key=lambda r: (
            0 if r["promotion"] == "KEEP" else 1,
            -(
                float(r["eval_metrics"]["candidate_win_rate"])
                if r["eval_metrics"].get("candidate_win_rate") is not None
                else float("-inf")
            ),
            -(
                float(r["eval_metrics"]["mean_quality_score"])
                if r["eval_metrics"].get("mean_quality_score") is not None
                else float("-inf")
            ),
            r["run_id"],
        ),
    )

    md_dir = markdown_path.parent
    lines = [
        "# Train + Eval Run Leaderboard",
        "",
        "Auto-generated from `runs.jsonl` via `python3 -m scripts.leaderboard`. Do not edit numbers by hand.",
        "",
        "Every training PR must record a row (including `DISCARD` runs). Only `KEEP` checkpoints are pushed to DVC.",
        "",
        "| Run ID | Data | Code | Method | Base Model | HP | Quality | Token F1 | Win-rate | CI 95% | p95 (ms) | Hardware | Decision | Artifacts |",
        "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | --- | --- | --- |",
    ]
    for r in sorted_runs:
        em = r["eval_metrics"]
        eval_rel = _rel_link(r["eval_report"], md_dir)
        artifacts = f"[eval]({eval_rel})"
        if r.get("train_meta"):
            meta_rel = _rel_link(r["train_meta"], md_dir)
            artifacts += f", [meta]({meta_rel})"
        p95 = _fmt_float(em.get("latency_p95_ms"), 1)
        lines.append(
            f"| `{r['run_id']}` | `{r['data_version']}` | `{r['code_version']}` "
            f"| `{r['method']}` | `{r['base_model']}` | {_fmt_hp(r['hp'])} "
            f"| {_fmt_float(em.get('mean_quality_score'))} | {_fmt_float(em.get('mean_token_f1'))} "
            f"| {_fmt_pct(em.get('candidate_win_rate'))} | {_fmt_ci(em.get('win_rate_ci95'))} "
            f"| {p95} | {r['hardware']} | **{r['promotion']}** | {artifacts} |"
        )
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m scripts.leaderboard",
        description="Record and render the train+eval run leaderboard from eval/meta JSON files.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    rec = sub.add_parser("record", help="Extract metrics from eval JSON (+ optional meta) and upsert a row.")
    rec.add_argument("--run-id", required=True, help="Unique run identifier (e.g. v1.2.0-unsloth).")
    rec.add_argument("--eval-report", required=True, help="Path to evaluator JSON report.")
    rec.add_argument("--train-meta", default=None, help="Optional path to train checkpoint_meta JSON.")
    rec.add_argument("--params-path", default="params.yaml", help="Path to params.yaml (default: params.yaml).")
    rec.add_argument("--params-section", default=None, help="Optional params.yaml section for fallback HP.")
    rec.add_argument("--method", required=True, choices=sorted(VALID_METHODS))
    rec.add_argument("--data-version", default=None, help="Dataset version override if absent from meta.")
    rec.add_argument("--code-version", default=None, help="Short Git SHA override if absent from meta.")
    rec.add_argument("--base-model", default=None, help="Base model identifier override if absent from meta.")
    rec.add_argument("--seed", type=int, default=None, help="Seed override if absent from meta.")
    rec.add_argument("--hardware", default=None, help="Hardware label override if absent from meta.")
    rec.add_argument("--allow-external-paths", action="store_true", help="Allow artifact paths outside repo root (tests).")
    rec.add_argument("--runs-file", default=str(DEFAULT_RUNS_PATH))
    rec.add_argument("--markdown-file", default=str(DEFAULT_MARKDOWN_PATH))

    ren = sub.add_parser("render", help="Render LEADERBOARD.md from runs.jsonl.")
    ren.add_argument("--runs-file", default=str(DEFAULT_RUNS_PATH))
    ren.add_argument("--markdown-file", default=str(DEFAULT_MARKDOWN_PATH))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    runs_path = Path(args.runs_file)
    md_path = Path(args.markdown_file)
    try:
        runs = load_runs(runs_path)
        if args.command == "record":
            entry = build_run_entry(
                run_id=args.run_id,
                eval_report_path=args.eval_report,
                method=args.method,
                train_meta_path=args.train_meta,
                params_path=args.params_path,
                params_section=args.params_section,
                data_version=args.data_version,
                code_version=args.code_version,
                base_model=args.base_model,
                seed=args.seed,
                hardware=args.hardware,
                allow_external_paths=args.allow_external_paths,
            )
            runs = upsert_run(runs, entry)
            save_runs(runs_path, runs)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(render_markdown(runs, markdown_path=md_path), encoding="utf-8")
        print(f"Wrote {len(runs)} run(s) to {md_path}")
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
