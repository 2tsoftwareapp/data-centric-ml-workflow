from __future__ import annotations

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


def test_configure_dvc_remote_dry_run_valid() -> None:
    env = {
        **os.environ,
        "FPT_S3_BUCKET": "ml-dvc-bucket",
        "FPT_S3_PREFIX": "/custom/prefix/",
        "FPT_S3_ENDPOINT_URL": "https://s3-han02.fptcloud.com",
        "FPT_S3_REGION": "han02",
        "AWS_ACCESS_KEY_ID": "test-access-key",
        "AWS_SECRET_ACCESS_KEY": "test-secret-key",
    }
    result = subprocess.run(
        [
            str(_INFRA_DIR / "configure_dvc_remote.sh"),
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
    assert "access_key_id <redacted>" in result.stdout
    assert "test-secret-key" not in result.stdout


def test_configure_dvc_remote_rejects_invalid_inputs() -> None:
    base_env = {k: v for k, v in os.environ.items() if not k.startswith("FPT_S3_")}

    missing_bucket = subprocess.run(
        [str(_INFRA_DIR / "configure_dvc_remote.sh"), "--dry-run"],
        capture_output=True,
        text=True,
        env={**base_env, "FPT_S3_ENDPOINT_URL": "https://s3-han02.fptcloud.com"},
        check=False,
    )
    assert missing_bucket.returncode != 0
    assert "FPT_S3_BUCKET is required" in missing_bucket.stderr

    bad_endpoint = subprocess.run(
        [str(_INFRA_DIR / "configure_dvc_remote.sh"), "--dry-run"],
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


def test_setup_cpu_host_dry_run() -> None:
    result = subprocess.run(
        [str(_INFRA_DIR / "setup_cpu_host.sh"), "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "dvc[s3]" in result.stdout
    assert "llama-quantize" in result.stdout
    assert "https://ollama.com/install.sh" in result.stdout


def test_deploy_and_benchmark_dry_run_wires_deployer_cli() -> None:
    result = subprocess.run(
        [
            str(_INFRA_DIR / "deploy_and_benchmark.sh"),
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
    assert "convert_and_quantize.sh" in result.stdout
    assert "python3 -m scripts.deployer benchmark --backend ollama --model-name vn-groupchat-cpu-test" in result.stdout
    assert "--limit 20 --target-p95-ms 1500" in result.stdout
    assert "python3 -m scripts.deployer demo --backend ollama --model-name vn-groupchat-cpu-test" in result.stdout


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
