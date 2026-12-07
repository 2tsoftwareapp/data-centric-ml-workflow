from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_INFRA_DIR = _REPO_ROOT / "infra" / "fptcloud"
_SCRIPTS = [
    _INFRA_DIR / "configure_dvc_remote.sh",
    _INFRA_DIR / "setup_cpu_host.sh",
    _INFRA_DIR / "deploy_and_benchmark.sh",
]


@pytest.mark.parametrize("script_path", _SCRIPTS, ids=lambda p: p.name)
def test_scripts_exist_executable_and_pass_bash_syntax(script_path: Path) -> None:
    assert script_path.is_file(), f"Missing script: {script_path}"
    assert os.access(script_path, os.X_OK), f"Script is not executable: {script_path}"
    result = subprocess.run(
        ["bash", "-n", str(script_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"bash -n failed for {script_path}: {result.stderr}"


def test_env_loader_parsing_edge_cases_and_safe_errors(tmp_path: Path) -> None:
    helper = _INFRA_DIR / "_load_env.sh"
    assert helper.is_file()
    syntax = subprocess.run(["bash", "-n", str(helper)], capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, syntax.stderr

    good_env = tmp_path / "good.env"
    good_env.write_text(
        "\n".join(
            [
                'QUOTED_WITH_COMMENT="hello-world" # trailing note',
                "SINGLE_LITERAL='$HOME/keep-literal' # comment",
                "UNQUOTED_HOME=$HOME/expanded",
                "BLANK_WITH_COMMENT=   # optional setting left empty",
                "key=no-shadow-key",
                "val=no-shadow-val",
                "line=no-shadow-line",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    res = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{helper}" && load_env_file "{good_env}" && '
            'printf "%s|%s|%s|%s|%s|%s|%s" "$QUOTED_WITH_COMMENT" "$SINGLE_LITERAL" "$UNQUOTED_HOME" "$BLANK_WITH_COMMENT" "$key" "$val" "$line"',
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    expected_home = os.environ["HOME"]
    assert res.stdout == (
        f"hello-world|$HOME/keep-literal|{expected_home}/expanded||no-shadow-key|no-shadow-val|no-shadow-line"
    )

    bad_env = tmp_path / "bad.env"
    bad_env.write_text("VALID=1\nBAD_SECRET_LINE_WITHOUT_EQUALS_supersecret123\n", encoding="utf-8")
    bad = subprocess.run(
        ["bash", "-c", f'source "{helper}" && load_env_file "{bad_env}"'],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode != 0
    assert "at line 2" in bad.stderr
    assert "supersecret123" not in bad.stderr
    assert "supersecret123" not in bad.stdout


def test_configure_dvc_remote_dry_run_valid_and_redacts_both_keys(tmp_path: Path) -> None:
    empty_env = tmp_path / "empty.env"
    empty_env.write_text("", encoding="utf-8")

    env = {
        **os.environ,
        "FPT_S3_BUCKET": "ml-dvc-bucket",
        "FPT_S3_PREFIX": "///custom/prefix///",
        "FPT_S3_ENDPOINT_URL": "https://s3-han02.fptcloud.com",
        "FPT_S3_REGION": "han02",
        "AWS_ACCESS_KEY_ID": "test-access-key",
        "AWS_SECRET_ACCESS_KEY": "test-secret-key",
    }
    result = subprocess.run(
        [
            str(_INFRA_DIR / "configure_dvc_remote.sh"),
            "--env-file",
            str(empty_env),
            "--dry-run",
            "--persist-creds",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "dvc remote modify --local localstore url s3://ml-dvc-bucket/custom/prefix" in result.stdout
    assert "dvc remote modify --local localstore endpointurl https://s3-han02.fptcloud.com" in result.stdout
    assert "dvc remote modify --local localstore region han02" in result.stdout
    assert "test-access-key" not in result.stdout
    assert "test-secret-key" not in result.stdout


def test_configure_dvc_remote_unsets_region_and_preserves_exported_creds_and_no_shell_exec(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "pwned"
    env_file = tmp_path / "test.env"
    env_file.write_text(
        "\n".join(
            [
                "FPT_S3_BUCKET=demo-bucket",
                f"FPT_S3_PREFIX=$(touch {marker})",
                "FPT_S3_ENDPOINT_URL=https://s3-han02.fptcloud.com",
                "FPT_S3_REGION=",
                "AWS_ACCESS_KEY_ID=",
                "AWS_SECRET_ACCESS_KEY=",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("FPT_S3_") and k not in {"AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"}
    }
    env["AWS_ACCESS_KEY_ID"] = "exported-access-key"
    env["AWS_SECRET_ACCESS_KEY"] = "exported-secret-key"

    result = subprocess.run(
        [
            str(_INFRA_DIR / "configure_dvc_remote.sh"),
            "--env-file",
            str(env_file),
            "--dry-run",
            "--persist-creds",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert not marker.exists(), "Dotenv loader must not execute shell command substitutions"
    assert "dvc remote modify --local --unset localstore region" in result.stdout
    assert "exported-access-key" not in result.stdout
    assert "exported-secret-key" not in result.stdout


def test_configure_dvc_remote_rejects_invalid_inputs(tmp_path: Path) -> None:
    empty_env = tmp_path / "empty.env"
    empty_env.write_text("", encoding="utf-8")
    base_env = {k: v for k, v in os.environ.items() if not k.startswith("FPT_S3_")}

    missing_bucket = subprocess.run(
        [
            str(_INFRA_DIR / "configure_dvc_remote.sh"),
            "--env-file",
            str(empty_env),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        env={**base_env, "FPT_S3_ENDPOINT_URL": "https://s3-han02.fptcloud.com"},
        check=False,
    )
    assert missing_bucket.returncode != 0
    assert "FPT_S3_BUCKET is required" in missing_bucket.stderr

    bad_endpoint = subprocess.run(
        [
            str(_INFRA_DIR / "configure_dvc_remote.sh"),
            "--env-file",
            str(empty_env),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        env={
            **base_env,
            "FPT_S3_BUCKET": "demo-bucket",
            "FPT_S3_ENDPOINT_URL": "s3-han02.fptcloud.com",
        },
        check=False,
    )
    assert bad_endpoint.returncode != 0
    assert "must start with http:// or https://" in bad_endpoint.stderr


def test_setup_cpu_host_dry_run_pins_refs_and_configures_ollama_service(tmp_path: Path) -> None:
    env_file = tmp_path / "host.env"
    env_file.write_text(
        "LLAMA_CPP_DIR=/opt/llama.cpp\nLLAMA_CPP_REF=b5092\nOLLAMA_VERSION=0.6.5\nOLLAMA_HOST=[::1]:11435\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            str(_INFRA_DIR / "setup_cpu_host.sh"),
            "--env-file",
            str(env_file),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "dvc[s3]" in result.stdout
    assert "git -C /opt/llama.cpp init" in result.stdout
    assert "fetch --depth 1 origin -- b5092" in result.stdout
    assert "/opt/llama.cpp" in result.stdout
    assert "llama-quantize" in result.stdout
    assert "OLLAMA_VERSION=0.6.5" in result.stdout
    assert 'Environment="OLLAMA_HOST=[::1]:11435"' in result.stdout
    assert "systemctl is-active --quiet ollama" in result.stdout

    bad_ref = subprocess.run(
        [
            str(_INFRA_DIR / "setup_cpu_host.sh"),
            "--env-file",
            str(env_file),
            "--llama-cpp-ref",
            "-h",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_ref.returncode != 0
    assert "Invalid LLAMA_CPP_REF" in bad_ref.stderr

    dirty_dir = tmp_path / "existing-non-git"
    dirty_dir.mkdir()
    (dirty_dir / "unrelated.txt").write_text("keep me safe", encoding="utf-8")
    non_git = subprocess.run(
        [
            str(_INFRA_DIR / "setup_cpu_host.sh"),
            "--env-file",
            str(env_file),
            "--llama-cpp-dir",
            str(dirty_dir),
            "--skip-apt",
            "--skip-python",
            "--skip-ollama",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert non_git.returncode != 0
    assert "not a Git repository" in non_git.stderr


def test_deploy_and_benchmark_dry_run_enforces_eval_gate_and_uses_gitignored_out(
    tmp_path: Path,
) -> None:
    empty_env = tmp_path / "empty.env"
    empty_env.write_text("", encoding="utf-8")

    result = subprocess.run(
        [
            str(_INFRA_DIR / "deploy_and_benchmark.sh"),
            "--env-file",
            str(empty_env),
            "--dry-run",
            "--pull",
            "--version",
            "v1.1.0",
            "--model-name",
            "vn-groupchat-cpu-test",
            "--limit",
            "20",
            "--target-p95-ms",
            "1500",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "[dry-run] dvc pull" in result.stdout
    assert "infra/fptcloud/out/v1.1.0" in result.stdout
    assert "python3 -m scripts.deployer package" in result.stdout
    assert "v1.1.0-merged-eval.json" in result.stdout
    assert "--on-discard fail" in result.stdout
    assert "convert_and_quantize.sh" in result.stdout
    assert "build_provenance.json" in result.stdout
    assert "gate: p95 < 1500ms" in result.stdout
    assert "python3 -m scripts.deployer benchmark --backend ollama --model-name vn-groupchat-cpu-test" in result.stdout
    assert "--limit 20 --target-p95-ms 1500" in result.stdout
    assert "verify passed_gate == true" in result.stdout
    assert "python3 -m scripts.deployer demo --backend ollama --model-name vn-groupchat-cpu-test" in result.stdout


def test_deploy_and_benchmark_fails_when_latency_gate_fails(tmp_path: Path) -> None:
    empty_env = tmp_path / "empty.env"
    empty_env.write_text("", encoding="utf-8")
    fake_input = tmp_path / "test.jsonl"
    fake_input.write_text('{"context": "a", "question": "b"}\n', encoding="utf-8")
    fake_report = tmp_path / "latency_report.json"

    # Provide a fake `python3` wrapper in PATH that writes a failing latency report
    # for `scripts.deployer benchmark` and delegates all other python calls to real python3.
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    real_python = subprocess.run(["which", "python3"], capture_output=True, text=True, check=True).stdout.strip()
    wrapper = fake_bin / "python3"
    wrapper.write_text(
        f"""#!/usr/bin/env bash
if [[ "$*" == *"scripts.deployer benchmark"* ]]; then
  cat > "{fake_report}" <<'JSON'
{json.dumps({"p95_ms": 2400.0, "target_p95_ms": 1500.0, "passed_gate": False})}
JSON
  exit 0
fi
exec "{real_python}" "$@"
""",
        encoding="utf-8",
    )
    wrapper.chmod(0o755)

    env = {**os.environ, "PATH": f"{fake_bin}:{os.environ['PATH']}"}
    result = subprocess.run(
        [
            str(_INFRA_DIR / "deploy_and_benchmark.sh"),
            "--env-file",
            str(empty_env),
            "--skip-convert",
            "--skip-demo",
            "--input",
            str(fake_input),
            "--output",
            str(fake_report),
            "--target-p95-ms",
            "1500",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 2
    assert "Latency gate FAILED" in result.stderr


def test_ci_workflow_supports_s3_compatible_dvc_endpoint() -> None:
    ci_path = _REPO_ROOT / ".github" / "workflows" / "ci.yml"
    doc = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    steps = doc["jobs"]["test"]["steps"]
    dvc_pull_steps = [s for s in steps if "Pull DVC-tracked artifacts" in s.get("name", "")]
    assert len(dvc_pull_steps) == 1
    step = dvc_pull_steps[0]
    assert "DVC_REMOTE_ENDPOINT_URL" in step["env"]
    assert "DVC_REMOTE_REGION" in step["env"]
    assert "endpointurl" in step["run"]


def test_gitignore_covers_venv_env_and_fptcloud_out() -> None:
    gitignore = (_REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    for entry in (".venv/", "infra/fptcloud/.env", "infra/fptcloud/out/"):
        assert entry in gitignore


def test_evaluator_detects_metadata_less_merged_hf_checkpoint_as_unsloth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.evaluator import engine

    merged_dir = tmp_path / "v1.1.0-merged"
    merged_dir.mkdir()
    (merged_dir / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")

    called_with: list[Path] = []

    def _fake_load(path: Path) -> str:
        called_with.append(Path(path))
        return "mock-unsloth-model"

    monkeypatch.setattr(engine.UnslothModel, "load", staticmethod(_fake_load))
    loaded = engine.load_checkpoint_model(merged_dir)
    assert loaded == "mock-unsloth-model"
    assert called_with == [merged_dir]
