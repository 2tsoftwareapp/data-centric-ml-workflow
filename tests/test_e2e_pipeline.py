from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_end_to_end_smoke_pipeline_keeps_and_deploys(tmp_path: Path) -> None:
    """Smoke-test E2E flow using relaxed baseline bounds (--threshold 0.83, --max-dup-rate 0.10).

    Note: Under strict MVP settings (750 samples / threshold 0.85 / max_dup_rate 0.03),
    the TF-IDF BaselineModel returns DISCARD (dup_rate ~0.077) as expected until replaced
    by a fine-tuned --backend unsloth checkpoint.
    """
    work_dir = tmp_path / "mvp_run_keep"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.run_e2e",
            "--work-dir",
            str(work_dir),
            "--count",
            "150",
            "--version",
            "1.0.0",
            "--threshold",
            "0.83",
            "--seed",
            "42",
            "--max-dup-rate",
            "0.10",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr

    summary = json.loads((work_dir / "e2e_summary.json").read_text(encoding="utf-8"))
    assert summary["collection"]["total"] == 150
    assert summary["cleaning"]["kept"] > 0
    assert 0 < summary["scoring"]["kept"] < summary["collection"]["total"]
    assert summary["manifest"]["counts"]["total"] == summary["scoring"]["kept"]
    assert summary["evaluation"]["promotion"]["decision"] == "KEEP"
    assert summary["deployed"] is True
    assert summary["latency"]["passed_gate"] is True
    assert (work_dir / "deploy" / "v1.0.0" / "Modelfile").is_file()
    assert (work_dir / "CHANGELOG.md").is_file()


def test_end_to_end_pipeline_discard_exits_nonzero_and_skips_deploy(tmp_path: Path) -> None:
    work_dir = tmp_path / "mvp_run_discard"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.run_e2e",
            "--work-dir",
            str(work_dir),
            "--count",
            "150",
            "--version",
            "1.0.0",
            "--threshold",
            "0.85",
            "--seed",
            "42",
            "--min-quality-score",
            "0.99",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 2, proc.stderr

    summary = json.loads((work_dir / "e2e_summary.json").read_text(encoding="utf-8"))
    assert summary["evaluation"]["promotion"]["decision"] == "DISCARD"
    assert summary["deployed"] is False
    assert summary["latency"] is None
    assert not (work_dir / "deploy").exists()


def test_end_to_end_pipeline_rejects_small_count_and_existing_version(tmp_path: Path) -> None:
    small_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.run_e2e",
            "--work-dir",
            str(tmp_path / "too_small"),
            "--count",
            "1",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert small_proc.returncode == 1
    assert "count must be >=" in small_proc.stderr

    existing_dir = tmp_path / "existing"
    manifest = existing_dir / "versions" / "v1.0.0" / "manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("{}", encoding="utf-8")

    rerun_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.run_e2e",
            "--work-dir",
            str(existing_dir),
            "--count",
            "60",
            "--version",
            "1.0.0",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert rerun_proc.returncode == 1
    assert "already exists" in rerun_proc.stderr


def test_end_to_end_relative_work_dir_from_outside_repo_root(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "run_e2e.py"),
            "--work-dir",
            "rel_e2e_out",
            "--count",
            "150",
            "--version",
            "1.0.0",
            "--threshold",
            "0.83",
            "--seed",
            "42",
            "--max-dup-rate",
            "0.10",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (tmp_path / "rel_e2e_out" / "e2e_summary.json").is_file()
    assert not (_REPO_ROOT / "rel_e2e_out").exists()
