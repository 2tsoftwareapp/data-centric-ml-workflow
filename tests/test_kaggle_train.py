from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scripts.kaggle_train import (
    _configure_and_pull_dvc,
    _normalize_git_https_url,
    _parse_kaggle_status,
    _resolve_framework_sha,
    build_evaluator_command,
    build_parser,
    build_trainer_command,
    main,
    package_kernel,
    push_and_collect,
    resolve_config,
    run_loop,
    wrap_train_meta,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_resolve_config_reads_params_yaml_and_applies_overrides(tmp_path: Path) -> None:
    params_file = tmp_path / "params.yaml"
    params_file.write_text(
        """
train_gpu_v120:
  backend: unsloth
  base_model: Qwen/Qwen2.5-1.5B-Instruct
  data_dir: versions/v1.2.0
  epochs: 3
  learning_rate: 0.0002
  lora_r: 16
  max_seq_length: 512
  replay_ratio: 1.0
  seed: 42
  previous_checkpoint: models/v1.1.0-unsloth
  val_path: versions/v1.1.0/val.jsonl
""",
        encoding="utf-8",
    )
    parser = build_parser()
    args = parser.parse_args(
        [
            "run",
            "--run-id",
            "v1.2.0-smoke",
            "--params-path",
            str(params_file),
            "--params-section",
            "train_gpu_v120",
            "--epochs",
            "1",
            "--learning-rate",
            "5e-5",
            "--eval-subset",
            "20",
        ]
    )
    cfg = resolve_config(args)
    assert cfg.run_id == "v1.2.0-smoke"
    assert cfg.data_dir == "versions/v1.2.0"
    assert cfg.epochs == 1
    assert cfg.learning_rate == 5e-5
    assert cfg.lora_r == 16
    assert cfg.replay_ratio == 1.0
    assert cfg.previous_checkpoint == "models/v1.1.0-unsloth"
    assert cfg.val_path == "versions/v1.1.0/val.jsonl"
    assert cfg.eval_subset == 20
    assert cfg.dvc_targets == ["models/v1.1.0-unsloth.dvc"]

    trainer_cmd = build_trainer_command(cfg, python_exe="python3")
    assert "--backend" in trainer_cmd and "unsloth" in trainer_cmd
    assert "--epochs" in trainer_cmd and "1" in trainer_cmd
    assert "--val" in trainer_cmd and "versions/v1.1.0/val.jsonl" in trainer_cmd
    assert "--previous-checkpoint" in trainer_cmd

    eval_cmd_full = build_evaluator_command(cfg, python_exe="python3")
    assert "--allow-unverified-test" not in eval_cmd_full
    assert "--no-fail-on-discard" in eval_cmd_full
    assert "--pairwise-details" in eval_cmd_full

    eval_cmd_smoke = build_evaluator_command(cfg, test_path_override="/tmp/sub.jsonl", python_exe="python3")
    assert "--allow-unverified-test" in eval_cmd_smoke


def test_package_kernel_emits_valid_metadata_and_python_without_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KAGGLE_KEY", "super-secret-kaggle-token-12345")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_super_secret_github_token_999")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "super-secret-fpt-s3-key-98765")

    parser = build_parser()
    args = parser.parse_args(
        [
            "package",
            "--run-id",
            "v1.1.0-smoke",
            "--kaggle-username",
            "truongdq",
            "--kernel-slug",
            "dcmw-train-eval",
            "--epochs",
            "1",
            "--eval-subset",
            "15",
            "--build-dir",
            str(tmp_path / "pkg"),
        ]
    )
    cfg = resolve_config(args)
    out_dir = package_kernel(
        cfg,
        kaggle_username="truongdq",
        kernel_slug="dcmw-train-eval",
        build_dir=tmp_path / "pkg",
        repo_url="https://github.com/2tsoftwareapp/vitext.git",
        repo_sha="deadbeef1234567890",
        framework_sha="cafebabe1234567890",
    )

    meta = json.loads((out_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "truongdq/dcmw-train-eval"
    assert meta["code_file"] == "kernel_entry.py"
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is True
    assert meta["is_private"] is True

    entry_src = (out_dir / "kernel_entry.py").read_text(encoding="utf-8")
    ast.parse(entry_src)  # must be syntactically valid Python
    assert "deadbeef1234567890" in entry_src
    assert "cafebabe1234567890" in entry_src
    assert "https://github.com/2tsoftwareapp/vitext.git" in entry_src
    assert 'Path("/tmp/dcmw-project")' in entry_src
    assert 'WORK / "repo"' not in entry_src
    assert "adapter_dst = WORK / RUN_ID" in entry_src
    assert 'decision == "KEEP"' in entry_src
    assert "checkpoint-*" in entry_src
    assert "super-secret-kaggle-token-12345" not in entry_src
    assert "ghp_super_secret_github_token_999" not in entry_src
    assert "super-secret-fpt-s3-key-98765" not in entry_src


def test_run_loop_dry_run_and_wrap_train_meta(tmp_path: Path) -> None:
    test_file = tmp_path / "test.jsonl"
    test_file.write_text('{"id":"1","context":"c","question":"q","reply":"r","tone":"formal"}\n' * 10, encoding="utf-8")
    parser = build_parser()
    args = parser.parse_args(
        [
            "run",
            "--run-id",
            "v1.1.0-dry",
            "--test-path",
            str(test_file),
            "--epochs",
            "1",
            "--eval-subset",
            "5",
            "--dry-run",
            "--kernel-slug",
            "truongdq/dcmw-train-eval",
            "--kernel-version",
            "3",
        ]
    )
    cfg = resolve_config(args)
    plan = run_loop(cfg, cwd=tmp_path)
    assert plan["dry_run"] is True
    assert "--epochs" in plan["trainer_cmd"]
    assert "--allow-unverified-test" in plan["evaluator_cmd"]

    wrapped = wrap_train_meta(
        {
            "dataset_version": "1.1.0",
            "code_version": "abc1234",
            "epochs": 1,
            "packages": {"trl": "1.15.0"},
            "trainer_import_source": "trl.experimental.orpo",
        },
        cfg,
        promotion_decision="DISCARD",
    )
    assert wrapped["checkpoint_meta"]["epochs"] == 1
    assert wrapped["checkpoint_meta"]["packages"] == {"trl": "1.15.0"}
    assert wrapped["checkpoint_meta"]["trainer_import_source"] == "trl.experimental.orpo"
    assert wrapped["annotations"]["kernel_slug"] == "truongdq/dcmw-train-eval"
    assert wrapped["annotations"]["kernel_version"] == "3"
    assert wrapped["annotations"]["promotion_decision"] == "DISCARD"


def test_push_and_collect_happy_path_and_queued_fallback(tmp_path: Path) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "push",
            "--run-id",
            "v1.1.0-smoke",
            "--kaggle-username",
            "truongdq",
            "--kernel-slug",
            "dcmw-train-eval",
            "--epochs",
            "1",
        ]
    )
    cfg = resolve_config(args)

    # 1) Happy path: push -> running -> complete -> output
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs):  # type: ignore[no-untyped-def]
        calls.append(cmd)
        if cmd[1:3] == ["kernels", "push"]:
            return SimpleNamespace(stdout="Kernel version 1 successfully pushed.", stderr="")
        if cmd[1:3] == ["kernels", "status"]:
            status_calls = sum(1 for c in calls if c[1:3] == ["kernels", "status"])
            out = 'Kernel has status "running"' if status_calls == 1 else 'Kernel has status "complete"'
            return SimpleNamespace(stdout=out, stderr="")
        if cmd[1:3] == ["kernels", "output"]:
            return SimpleNamespace(stdout="Downloaded outputs", stderr="")
        raise AssertionError(f"Unexpected cmd: {cmd}")

    with (
        patch("scripts.kaggle_train.shutil.which", return_value="/usr/local/bin/kaggle"),
        patch("scripts.kaggle_train.subprocess.run", side_effect=fake_run),
        patch("scripts.kaggle_train.time.sleep", return_value=None),
    ):
        res = push_and_collect(
            cfg,
            kaggle_username="truongdq",
            kernel_slug="dcmw-train-eval",
            build_dir=tmp_path / "build1",
            download_dir=tmp_path / "out1",
            repo_url="https://github.com/2tsoftwareapp/vitext.git",
            repo_sha="abc1234",
            framework_sha="fw1234",
            poll_interval_sec=0,
        )
    assert res["status"] == "complete"
    assert any(c[1:3] == ["kernels", "output"] for c in calls)

    # 2) QUEUED timeout triggers interactive fallback cleanly
    def fake_queued_run(cmd: list[str], **kwargs):  # type: ignore[no-untyped-def]
        if cmd[1:3] == ["kernels", "push"]:
            return SimpleNamespace(stdout="Kernel pushed.", stderr="")
        if cmd[1:3] == ["kernels", "status"]:
            return SimpleNamespace(stdout='Kernel has status "queued"', stderr="")
        raise AssertionError(f"Unexpected cmd: {cmd}")

    monotonic_vals = iter([0.0, 0.0, 1.0, 10.0, 20.0])
    with (
        patch("scripts.kaggle_train.shutil.which", return_value="/usr/local/bin/kaggle"),
        patch("scripts.kaggle_train.subprocess.run", side_effect=fake_queued_run),
        patch("scripts.kaggle_train.time.sleep", return_value=None),
        patch("scripts.kaggle_train.time.monotonic", side_effect=lambda: next(monotonic_vals, 999.0)),
    ):
        res_q = push_and_collect(
            cfg,
            kaggle_username="truongdq",
            kernel_slug="dcmw-train-eval",
            build_dir=tmp_path / "build2",
            download_dir=tmp_path / "out2",
            repo_url="https://github.com/2tsoftwareapp/vitext.git",
            repo_sha="abc1234",
            framework_sha="fw1234",
            poll_interval_sec=0,
            queue_timeout_sec=5,
        )
    assert res_q["status"] == "queued_timeout"
    assert Path(res_q["entry_script"]).name == "kernel_entry.py"


def test_cli_dry_run_exits_zero() -> None:
    rc = main(
        [
            "run",
            "--run-id",
            "v1.1.0-cli-dry",
            "--epochs",
            "1",
            "--dry-run",
        ]
    )
    assert rc == 0


def test_run_loop_fails_fast_when_training_split_missing(tmp_path: Path) -> None:
    parser = build_parser()
    cfg = resolve_config(
        parser.parse_args(
            [
                "run",
                "--run-id",
                "v1.0.0-missing",
                "--data-dir",
                "versions/missing",
                "--skip-dvc-pull",
            ]
        )
    )
    with pytest.raises(FileNotFoundError, match="Training split not found"):
        run_loop(cfg, cwd=tmp_path)


def test_resolve_framework_sha_from_direct_url_and_ssh_url_normalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert (
        _normalize_git_https_url("git@github.com:2tsoftwareapp/vitext.git")
        == "https://github.com/2tsoftwareapp/vitext.git"
    )
    assert (
        _normalize_git_https_url("ssh://git@github.com/2tsoftwareapp/vitext.git")
        == "https://github.com/2tsoftwareapp/vitext.git"
    )
    assert (
        _normalize_git_https_url("https://github.com/2tsoftwareapp/vitext.git")
        == "https://github.com/2tsoftwareapp/vitext.git"
    )

    # Simulate non-editable install in site-packages (no .git inside _framework_root).
    fake_site_pkg = tmp_path / "site-packages"
    fake_site_pkg.mkdir()
    monkeypatch.setattr("scripts.kaggle_train._framework_root", lambda: fake_site_pkg)

    class _FakeDist:
        def __init__(self, payload: str | None) -> None:
            self._payload = payload

        def read_text(self, name: str) -> str | None:
            return self._payload if name == "direct_url.json" else None

    monkeypatch.setattr(
        "scripts.kaggle_train.importlib_metadata.distribution",
        lambda _: _FakeDist(json.dumps({"vcs_info": {"commit_id": "1234567890abcdef"}})),
    )
    assert _resolve_framework_sha() == "1234567890abcdef"

    monkeypatch.setattr(
        "scripts.kaggle_train.importlib_metadata.distribution",
        lambda _: _FakeDist(None),
    )
    with pytest.raises(ValueError, match="--framework-sha"):
        _resolve_framework_sha()


def test_eval_subset_slices_after_dvc_pull(tmp_path: Path) -> None:
    parser = build_parser()
    cfg = resolve_config(
        parser.parse_args(
            [
                "run",
                "--run-id",
                "v1.3.0-smoke",
                "--data-dir",
                "versions/v1.3.0",
                "--test-path",
                "versions/v1.3.0/test.jsonl",
                "--eval-subset",
                "2",
                "--dvc-target",
                "versions/v1.3.0.dvc",
            ]
        )
    )
    events: list[str] = []

    def fake_pull(c, *, cwd: Path) -> None:  # type: ignore[no-untyped-def]
        events.append("dvc_pull")
        vdir = cwd / "versions" / "v1.3.0"
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / "train.jsonl").write_text('{"id":"1"}\n', encoding="utf-8")
        (vdir / "test.jsonl").write_text('{"id":"t1"}\n{"id":"t2"}\n{"id":"t3"}\n', encoding="utf-8")

    def fake_run_cmd(cmd, *, cwd: Path | None = None, env=None) -> None:  # type: ignore[no-untyped-def]
        events.append(cmd[2])
        if cmd[2] == "scripts.trainer":
            out = (cwd or tmp_path) / cfg.output_dir
            out.mkdir(parents=True, exist_ok=True)
            (out / "checkpoint_meta.json").write_text(json.dumps({"code_version": "abc"}), encoding="utf-8")
        elif cmd[2] == "scripts.evaluator":
            ev = (cwd or tmp_path) / cfg.eval_output
            ev.parent.mkdir(parents=True, exist_ok=True)
            ev.write_text(json.dumps({"promotion": {"decision": "DISCARD"}, "metrics": {}}), encoding="utf-8")

    with (
        patch("scripts.kaggle_train._configure_and_pull_dvc", side_effect=fake_pull),
        patch("scripts.kaggle_train._run_cmd", side_effect=fake_run_cmd),
    ):
        res = run_loop(cfg, cwd=tmp_path)

    assert events == ["dvc_pull", "scripts.trainer", "scripts.evaluator"]
    assert res["promotion_decision"] == "DISCARD"


def test_kernel_entry_clone_redacts_token_on_error_and_rejects_case_insensitive_framework_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import base64

    parser = build_parser()
    cfg = resolve_config(
        parser.parse_args(
            [
                "package",
                "--run-id",
                "v1.3.0-sec",
                "--kaggle-username",
                "truongdq",
                "--kernel-slug",
                "dcmw-train-eval",
            ]
        )
    )

    with pytest.raises(ValueError, match="framework repository"):
        package_kernel(
            cfg,
            kaggle_username="truongdq",
            kernel_slug="dcmw-train-eval",
            build_dir=tmp_path / "bad_pkg",
            repo_url="https://github.com/2tsoftwareapp/Data-Centric-ML-Workflow",
            repo_sha="abc1234",
            framework_sha="fw1234",
        )

    out_dir = package_kernel(
        cfg,
        kaggle_username="truongdq",
        kernel_slug="dcmw-train-eval",
        build_dir=tmp_path / "sec_pkg",
        repo_url="ssh://git@github.com/2tsoftwareapp/vitext.git",
        repo_sha="abc1234",
        framework_sha="fw1234",
    )
    entry_src = (out_dir / "kernel_entry.py").read_text(encoding="utf-8")
    ns: dict[str, object] = {}
    exec(compile(entry_src, str(out_dir / "kernel_entry.py"), "exec"), ns)

    token = "ghp_very_secret_clone_token_12345"
    basic = base64.b64encode(f"x-access-token:{token}".encode("utf-8")).decode("ascii")
    monkeypatch.setenv("GITHUB_TOKEN", token)

    def failing_run(cmd, check=False, env=None, **kw):  # type: ignore[no-untyped-def]
        assert token not in " ".join(cmd)
        assert basic not in " ".join(cmd)
        assert env is not None and env.get("GIT_CONFIG_KEY_0") == "http.extraHeader"
        raise subprocess.CalledProcessError(128, cmd)

    with patch.object(ns["subprocess"], "run", side_effect=failing_run):
        with pytest.raises(RuntimeError, match="git clone .* failed") as exc_info:
            ns["_git_clone_project"]("https://github.com/2tsoftwareapp/vitext.git", tmp_path / "dst")
    err_msg = str(exc_info.value)
    assert token not in err_msg
    assert basic not in err_msg


def test_configure_and_pull_dvc_requires_remote_and_pulls_when_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dvc_file = tmp_path / "models" / "incumbent.dvc"
    dvc_file.parent.mkdir(parents=True)
    dvc_file.write_text("outs: []\n", encoding="utf-8")

    parser = build_parser()
    cfg = resolve_config(
        parser.parse_args(
            [
                "run",
                "--run-id",
                "v1.3.0",
                "--dvc-target",
                "models/incumbent.dvc",
            ]
        )
    )

    monkeypatch.delenv("DVC_REMOTE_URL", raising=False)
    with patch("scripts.kaggle_train.shutil.which", return_value="/usr/local/bin/dvc"):
        with pytest.raises(RuntimeError, match="DVC_REMOTE_URL"):
            _configure_and_pull_dvc(cfg, cwd=tmp_path)

    monkeypatch.setenv("DVC_REMOTE_URL", "s3://bucket/dvc")
    monkeypatch.setenv("DVC_S3_ENDPOINT_URL", "https://s3-han02.fptcloud.com")
    ran: list[list[str]] = []
    with (
        patch("scripts.kaggle_train.shutil.which", return_value="/usr/local/bin/dvc"),
        patch("scripts.kaggle_train.subprocess.run", side_effect=lambda cmd, **kw: ran.append(cmd)),
    ):
        _configure_and_pull_dvc(cfg, cwd=tmp_path)
    assert any("remote" in c and "s3://bucket/dvc" in c for c in ran)
    assert any("endpointurl" in c for c in ran)
    assert any(c[-2:] == ["pull", "models/incumbent.dvc"] for c in ran)


def test_parse_kaggle_status_and_error_or_unknown_failure(tmp_path: Path) -> None:
    assert _parse_kaggle_status('truongdq/k has status "KernelWorkerStatus.COMPLETE"') == "complete"
    assert _parse_kaggle_status('Kernel has status "running"') == "running"
    assert _parse_kaggle_status("No error occurred, status: queued") == "queued"
    assert _parse_kaggle_status("random unrelated output mentioning error") == "unknown"

    parser = build_parser()
    cfg = resolve_config(
        parser.parse_args(
            [
                "push",
                "--run-id",
                "v1.1.0-err",
                "--kaggle-username",
                "truongdq",
                "--kernel-slug",
                "dcmw-train-eval",
            ]
        )
    )

    def fake_unknown(cmd: list[str], **kwargs):  # type: ignore[no-untyped-def]
        if cmd[1:3] == ["kernels", "push"]:
            return SimpleNamespace(stdout="Pushed", stderr="")
        return SimpleNamespace(stdout="garbled output", stderr="")

    with (
        patch("scripts.kaggle_train.shutil.which", return_value="/usr/local/bin/kaggle"),
        patch("scripts.kaggle_train.subprocess.run", side_effect=fake_unknown),
        patch("scripts.kaggle_train.time.sleep", return_value=None),
    ):
        with pytest.raises(RuntimeError, match="unparseable status 3 times"):
            push_and_collect(
                cfg,
                kaggle_username="truongdq",
                kernel_slug="dcmw-train-eval",
                build_dir=tmp_path / "b_unk",
                download_dir=tmp_path / "o_unk",
                repo_url="https://github.com/2tsoftwareapp/vitext.git",
                repo_sha="abc1234",
                framework_sha="fw1234",
                poll_interval_sec=0,
            )
