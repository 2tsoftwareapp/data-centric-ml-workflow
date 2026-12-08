from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.leaderboard import (
    DEFAULT_MARKDOWN_PATH,
    DEFAULT_RUNS_PATH,
    REQUIRED_RUN_KEYS,
    build_run_entry,
    load_runs,
    main,
    render_markdown,
    validate_run_entry,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_validate_run_entry_requires_mandatory_and_non_null_keys() -> None:
    with pytest.raises(ValueError, match="missing required keys"):
        validate_run_entry({"run_id": "incomplete"})

    base = {
        "run_id": "r1",
        "code_version": None,
        "data_version": "1.1.0",
        "base_model": "Qwen",
        "method": "scratch",
        "hp": {},
        "seed": 42,
        "train_metrics": {},
        "eval_metrics": {},
        "hardware": "Tesla T4",
        "promotion": "KEEP",
        "eval_report": "eval.json",
        "train_meta": None,
    }
    with pytest.raises(ValueError, match="code_version"):
        validate_run_entry(base)

    with pytest.raises(ValueError, match="method"):
        validate_run_entry({**base, "code_version": "abc", "method": "invalid"})

    with pytest.raises(ValueError, match="promotion"):
        validate_run_entry({**base, "code_version": "abc", "promotion": "MAYBE"})


def test_leaderboard_record_extracts_exact_metrics_and_is_idempotent(tmp_path: Path) -> None:
    eval_path = tmp_path / "eval.json"
    eval_payload = {
        "checkpoint_dir": "models/v9-unsloth",
        "test_sha256": "abc123",
        "frozen_test_verified": True,
        "metrics": {
            "num_samples": 215,
            "mean_quality_score": 0.9123,
            "mean_token_f1": 0.4321,
            "empty_rate": 0.0,
            "off_topic_rate": 0.0,
            "dup_rate": 0.0,
            "latency_p95_ms": 888.8,
        },
        "bridge": {
            "baseline_checkpoint_dir": "models/v1.1.0-unsloth",
            "candidate_win_rate": 0.614,
            "win_rate_ci95": [0.551, 0.677],
        },
        "promotion": {"decision": "KEEP", "reasons": ["passed"]},
    }
    eval_path.write_text(json.dumps(eval_payload), encoding="utf-8")

    meta_path = tmp_path / "train-meta.json"
    meta_payload = {
        "dataset_version": "1.3.0",
        "code_version": "deadbee",
        "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
        "epochs": 2,
        "learning_rate": "5e-5",
        "lora_r": 16,
        "lora_alpha": 32,
        "replay_ratio": 0.5,
        "replay_samples": 120,
        "train_samples": 240,
        "val_samples": 216,
        "total_effective_samples": 360,
        "seed": 42,
        "train_loss": 0.72,
        "val_loss": 0.81,
        "training_time_sec": 123.4,
        "hardware": {"gpu_name": "Tesla T4", "peak_vram_gb": 4.2},
    }
    meta_path.write_text(json.dumps(meta_payload), encoding="utf-8")

    runs_file = tmp_path / "runs.jsonl"
    md_file = tmp_path / "LEADERBOARD.md"

    # External paths are rejected by default to keep runs.jsonl portable.
    with pytest.raises(ValueError, match="outside the repository root"):
        build_run_entry(run_id="r", eval_report_path=eval_path, method="continue", train_meta_path=meta_path)

    argv = [
        "record",
        "--run-id", "v9-unsloth",
        "--eval-report", str(eval_path),
        "--train-meta", str(meta_path),
        "--method", "continue",
        "--allow-external-paths",
        "--runs-file", str(runs_file),
        "--markdown-file", str(md_file),
    ]
    assert main(argv) == 0
    assert main(argv) == 0  # idempotent upsert

    runs = load_runs(runs_file)
    assert len(runs) == 1
    entry = runs[0]
    assert REQUIRED_RUN_KEYS <= set(entry.keys())
    assert entry["eval_metrics"]["mean_quality_score"] == 0.9123
    assert entry["eval_metrics"]["mean_token_f1"] == 0.4321
    assert entry["eval_metrics"]["candidate_win_rate"] == 0.614
    assert entry["eval_metrics"]["win_rate_ci95"] == [0.551, 0.677]
    assert entry["eval_metrics"]["win_rate_ci95_source"] == "evaluator"
    assert entry["eval_metrics"]["latency_p95_ms"] == 888.8
    assert entry["hp"]["lora_alpha"] == 32
    assert entry["train_metrics"]["val_loss"] == 0.81
    assert entry["promotion"] == "KEEP"

    md = md_file.read_text(encoding="utf-8")
    assert "`v9-unsloth`" in md
    assert "0.9123" in md
    assert "61.40%" in md
    assert "[55.1%, 67.7%]" in md
    assert "**KEEP**" in md


def test_build_run_entry_resolves_relative_paths_from_subdirectory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "params.yaml").write_text("data:\n  seed: 42\n", encoding="utf-8")
    eval_dir = tmp_path / "examples" / "demo" / "eval"
    eval_dir.mkdir(parents=True)
    eval_path = eval_dir / "v1-eval.json"
    eval_path.write_text(
        json.dumps(
            {
                "test_sha256": "abc123",
                "frozen_test_verified": True,
                "metrics": {
                    "num_samples": 10,
                    "mean_quality_score": 0.9,
                    "mean_token_f1": 0.4,
                    "empty_rate": 0.0,
                    "off_topic_rate": 0.0,
                    "dup_rate": 0.0,
                    "latency_p95_ms": 500.0,
                },
                "promotion": {"decision": "KEEP", "reasons": ["passed"]},
            }
        ),
        encoding="utf-8",
    )
    meta_path = eval_dir / "v1-train-meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "checkpoint_meta": {
                    "dataset_version": "1.0.0",
                    "code_version": "abc1234",
                    "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
                    "seed": 42,
                    "hardware": {"gpu_name": "Tesla T4"},
                    "packages": {"trl": "1.15.0"},
                    "trainer_import_source": "trl.experimental.orpo",
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path / "examples" / "demo")
    entry = build_run_entry(
        run_id="v1-unsloth",
        eval_report_path="eval/v1-eval.json",
        train_meta_path="eval/v1-train-meta.json",
        method="scratch",
    )
    assert entry["eval_report"] == "examples/demo/eval/v1-eval.json"
    assert entry["train_meta"] == "examples/demo/eval/v1-train-meta.json"
    assert entry["train_metrics"]["packages"] == {"trl": "1.15.0"}
    assert entry["train_metrics"]["trainer_import_source"] == "trl.experimental.orpo"
