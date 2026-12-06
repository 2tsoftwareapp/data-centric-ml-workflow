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
            "300",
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
    assert summary["version"] == "1.2.0"

    base_manifest = summary["baseline_run"]["manifest"]
    cand_manifest = summary["candidate_run"]["manifest"]
    assert cand_manifest["frozen_test_preserved"] is True
    assert cand_manifest["split_sha256"]["test"] == base_manifest["split_sha256"]["test"]

    cand_meta = summary["candidate_run"]["checkpoint_meta"]
    assert cand_meta["replay_ratio"] == params["train"]["replay_ratio"]
    assert cand_meta["previous_checkpoint"] is not None
    assert cand_meta["replay_samples"] >= 0

    bridge = summary["evaluation"]["bridge"]
    assert isinstance(bridge, dict)
    assert bridge["candidate_win_rate"] >= params["evaluate"]["min_bridge_win_rate"]
    assert "quality_delta" in bridge and "token_f1_delta" in bridge
    assert summary["evaluation"]["promotion"]["decision"] == "KEEP"
    assert summary["deployed"] is True
    assert (work_dir / "deploy" / "v1.2.0" / "Modelfile").is_file()

    changelog_text = (work_dir / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "**Promotion (`v1.1.0`)**" in changelog_text
    assert "**Promotion (`v1.2.0`)**: `KEEP`" in changelog_text
    assert "**Bridge vs baseline (`v1.2.0`)**" in changelog_text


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
    assert summary["evaluation"]["promotion"]["decision"] == "DISCARD"
    assert any("candidate_win_rate" in r for r in summary["evaluation"]["promotion"]["reasons"])
    assert summary["deployed"] is False
    assert summary["latency"] is None
    assert not (work_dir / "deploy").exists()

    changelog_text = (work_dir / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "**Promotion (`v1.2.0`)**: `DISCARD`" in changelog_text


def test_bridge_keep_and_discard_on_committed_v1_1_0_frozen_test(tmp_path: Path) -> None:
    """Prove real KEEP (more data + replay) and real DISCARD (degraded/forgetting) on v1.1.0/test.jsonl."""
    v110 = _REPO_ROOT / "examples" / "vn-groupchat-mvp" / "versions" / "v1.1.0"
    train_lines = (v110 / "train.jsonl").read_text(encoding="utf-8").splitlines()
    val_lines = (v110 / "val.jsonl").read_text(encoding="utf-8").splitlines()
    test_bytes = (v110 / "test.jsonl").read_bytes()
    manifest_text = (v110 / "manifest.json").read_text(encoding="utf-8")

    small_dir = tmp_path / "v_small"
    small_dir.mkdir(parents=True)
    (small_dir / "train.jsonl").write_text("\n".join(train_lines[:250]) + "\n", encoding="utf-8")
    (small_dir / "val.jsonl").write_text("\n".join(val_lines) + "\n", encoding="utf-8")
    (small_dir / "test.jsonl").write_bytes(test_bytes)
    (small_dir / "manifest.json").write_text(manifest_text, encoding="utf-8")

    m_small = tmp_path / "m_small"
    m_full = tmp_path / "m_full"
    subprocess.run(
        [sys.executable, "-m", "scripts.trainer", "--data-dir", str(small_dir), "--output-dir", str(m_small), "--backend", "baseline", "--seed", "42"],
        cwd=_REPO_ROOT, check=True, capture_output=True, text=True,
    )
    subprocess.run(
        [sys.executable, "-m", "scripts.trainer", "--data-dir", str(v110), "--output-dir", str(m_full), "--backend", "baseline", "--previous-checkpoint", str(m_small), "--replay-ratio", "0.10", "--seed", "42"],
        cwd=_REPO_ROOT, check=True, capture_output=True, text=True,
    )

    keep_out = tmp_path / "keep_eval.json"
    keep_proc = subprocess.run(
        [sys.executable, "-m", "scripts.evaluator", "--checkpoint", str(m_full), "--baseline-checkpoint", str(m_small), "--test", str(v110 / "test.jsonl"), "--output", str(keep_out), "--max-dup-rate", "0.10", "--min-win-rate", "0.55"],
        cwd=_REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert keep_proc.returncode == 0, keep_proc.stderr
    keep_data = json.loads(keep_out.read_text(encoding="utf-8"))
    assert keep_data["promotion"]["decision"] == "KEEP"
    assert keep_data["bridge"]["candidate_win_rate"] >= 0.55
    assert keep_data["bridge"]["quality_delta"] > 0

    disc_out = tmp_path / "discard_eval.json"
    disc_proc = subprocess.run(
        [sys.executable, "-m", "scripts.evaluator", "--checkpoint", str(m_small), "--baseline-checkpoint", str(m_full), "--test", str(v110 / "test.jsonl"), "--output", str(disc_out), "--max-dup-rate", "0.10", "--min-win-rate", "0.55"],
        cwd=_REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert disc_proc.returncode == 2, disc_proc.stderr
    disc_data = json.loads(disc_out.read_text(encoding="utf-8"))
    assert disc_data["promotion"]["decision"] == "DISCARD"
    assert disc_data["bridge"]["candidate_win_rate"] < 0.55
    assert disc_data["bridge"]["quality_delta"] < 0
