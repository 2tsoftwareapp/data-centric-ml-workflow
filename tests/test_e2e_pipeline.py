from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_end_to_end_smoke_pipeline_keeps_and_deploys(tmp_path: Path) -> None:
    """Smoke-test E2E flow using default smoke-test bounds (--count 150, --threshold 0.83, --max-dup-rate 0.10).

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
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr

    from scripts.common.params import load_params

    expected_version = str(load_params()["data"]["version"])
    summary = json.loads((work_dir / "e2e_summary.json").read_text(encoding="utf-8"))
    assert summary["version"] == expected_version
    assert summary["collection"]["total"] == 150
    assert summary["cleaning"]["kept"] > 0
    assert 0 < summary["scoring"]["kept"] < summary["collection"]["total"]
    assert summary["manifest"]["counts"]["total"] == summary["scoring"]["kept"]
    assert summary["evaluation"]["promotion"]["decision"] == "KEEP"
    assert summary["deployed"] is True
    assert summary["latency"]["passed_gate"] is True
    assert (work_dir / "deploy" / f"v{expected_version}" / "Modelfile").is_file()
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


def test_bridge_e2e_keep_preserves_frozen_test_uses_replay_and_deploys(tmp_path: Path) -> None:
    from scripts.common.params import load_params

    params = load_params()
    work_dir = tmp_path / "bridge_keep"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.run_e2e",
            "--work-dir",
            str(work_dir),
            "--bridge",
            "--count",
            "150",
            "--bridge-count",
            "450",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    summary = json.loads((work_dir / "e2e_summary.json").read_text(encoding="utf-8"))
    assert summary["mode"] == "bridge"
    assert summary["baseline_version"] == str(params["data"]["version"])
    major, minor, _ = (int(p) for p in str(params["data"]["version"]).split("."))
    expected_next = f"{major}.{minor + 1}.0"
    assert summary["version"] == expected_next

    base_manifest = summary["baseline_run"]["manifest"]
    cand_manifest = summary["candidate_run"]["manifest"]
    assert cand_manifest["frozen_test_preserved"] is True
    assert cand_manifest["split_sha256"]["test"] == base_manifest["split_sha256"]["test"]
    assert (
        (work_dir / "versions" / f"v{summary['version']}" / "test.jsonl").read_bytes()
        == (work_dir / "versions" / f"v{summary['baseline_version']}" / "test.jsonl").read_bytes()
    )

    cand_meta = summary["candidate_run"]["checkpoint_meta"]
    assert cand_meta["replay_ratio"] == params["train"]["replay_ratio"]
    assert cand_meta["previous_checkpoint"] is not None
    expected_replay = max(1, int(round(cand_meta["train_samples"] * params["train"]["replay_ratio"])))
    assert cand_meta["replay_samples"] > 0
    assert cand_meta["replay_samples"] <= expected_replay

    bridge = summary["evaluation"]["bridge"]
    assert isinstance(bridge, dict)
    assert bridge["candidate_win_rate"] >= params["evaluate"]["min_bridge_win_rate"]
    assert "quality_delta" in bridge and "token_f1_delta" in bridge
    assert summary["evaluation"]["promotion"]["decision"] == "KEEP"
    assert summary["deployed"] is True
    assert (work_dir / "deploy" / f"v{expected_next}" / "Modelfile").is_file()

    changelog_text = (work_dir / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"**Promotion (`v{summary['baseline_version']}`)**" in changelog_text
    assert f"**Promotion (`v{expected_next}`)**: `KEEP`" in changelog_text
    assert f"**Bridge vs baseline (`v{expected_next}`)**" in changelog_text


def test_bridge_e2e_discard_on_unmet_win_rate_skips_deploy(tmp_path: Path) -> None:
    work_dir = tmp_path / "bridge_discard"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.run_e2e",
            "--work-dir",
            str(work_dir),
            "--bridge",
            "--count",
            "150",
            "--bridge-count",
            "150",
            "--min-win-rate",
            "0.99",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2, proc.stderr

    summary = json.loads((work_dir / "e2e_summary.json").read_text(encoding="utf-8"))
    assert isinstance(summary["evaluation"]["bridge"], dict)
    assert summary["candidate_run"]["checkpoint_meta"]["replay_samples"] > 0
    assert summary["evaluation"]["promotion"]["decision"] == "DISCARD"
    assert any("candidate_win_rate" in r for r in summary["evaluation"]["promotion"]["reasons"])
    assert summary["deployed"] is False
    assert summary["latency"] is None
    assert not (work_dir / "deploy").exists()

    changelog_text = (work_dir / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"**Promotion (`v{summary['version']}`)**: `DISCARD`" in changelog_text


def test_bridge_e2e_accepts_replay_ratio_above_one(tmp_path: Path) -> None:
    work_dir = tmp_path / "bridge_replay_2x"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.run_e2e",
            "--work-dir",
            str(work_dir),
            "--bridge",
            "--count",
            "150",
            "--bridge-count",
            "150",
            "--replay-ratio",
            "2.0",
            "--min-win-rate",
            "0.0",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads((work_dir / "e2e_summary.json").read_text(encoding="utf-8"))
    cand_meta = summary["candidate_run"]["checkpoint_meta"]
    assert cand_meta["replay_ratio"] == 2.0
    assert cand_meta["replay_samples"] > 0


def test_bridge_e2e_rejects_non_minor_bridge_version(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.run_e2e",
            "--work-dir",
            str(tmp_path / "bad_minor"),
            "--bridge",
            "--version",
            "1.1.0",
            "--bridge-version",
            "2.0.0",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "next minor" in proc.stderr
