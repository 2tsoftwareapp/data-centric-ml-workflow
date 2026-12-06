from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from scripts import run_e2e
from scripts.common.params import _parse_simple_yaml, load_params

_REPO_ROOT = Path(__file__).resolve().parents[1]
_INTERP_RE = re.compile(r"\$\{([A-Za-z0-9_.-]+)\}")


def _resolve_dotted(mapping: dict[str, Any], dotted_key: str) -> Any:
    current: Any = mapping
    for part in dotted_key.split("."):
        if not isinstance(current, dict) or part not in current:
            raise KeyError(f"Missing key {dotted_key!r} (failed at {part!r})")
        current = current[part]
    return current


def _collect_strings(obj: Any) -> list[str]:
    strings: list[str] = []
    if isinstance(obj, str):
        strings.append(obj)
    elif isinstance(obj, list):
        for item in obj:
            strings.extend(_collect_strings(item))
    elif isinstance(obj, dict):
        for key, value in obj.items():
            if isinstance(key, str):
                strings.append(key)
            strings.extend(_collect_strings(value))
    return strings


def test_params_yaml_loaders_match() -> None:
    params_path = _REPO_ROOT / "params.yaml"
    via_pyyaml = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    via_loader = load_params(params_path)
    via_stdlib = _parse_simple_yaml(params_path.read_text(encoding="utf-8"))

    assert via_loader == via_pyyaml
    assert via_stdlib == via_pyyaml
    for section in ("data", "train", "evaluate", "deploy", "smoke_test"):
        assert section in via_loader


def test_dvc_yaml_stages_and_params_consistent_with_params_yaml() -> None:
    params = load_params(_REPO_ROOT / "params.yaml")
    dvc_doc = yaml.safe_load((_REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))

    stages = dvc_doc["stages"]
    expected_stages = [
        "generate",
        "clean",
        "score",
        "version_split",
        "train",
        "evaluate",
        "deploy",
    ]
    assert list(stages.keys()) == expected_stages

    for stage_name, stage_cfg in stages.items():
        declared_params = set(stage_cfg.get("params", []))
        for dotted in declared_params:
            _resolve_dotted(params, dotted)

        interpolated: set[str] = set()
        for text in _collect_strings(
            {
                "cmd": stage_cfg.get("cmd"),
                "deps": stage_cfg.get("deps"),
                "outs": stage_cfg.get("outs"),
                "metrics": stage_cfg.get("metrics"),
            }
        ):
            interpolated.update(_INTERP_RE.findall(text))

        for dotted in interpolated:
            _resolve_dotted(params, dotted)
            assert dotted in declared_params, (
                f"Stage {stage_name!r} interpolates ${{{dotted}}} without declaring it in params:"
            )

        assert stage_cfg.get("deps"), f"Stage {stage_name!r} must declare deps"
        assert stage_cfg.get("outs") or stage_cfg.get("metrics"), (
            f"Stage {stage_name!r} must declare outs or metrics"
        )


def test_run_e2e_defaults_match_params_yaml() -> None:
    params = load_params(_REPO_ROOT / "params.yaml")
    assert run_e2e._DEFAULT_COUNT == params["smoke_test"]["count"]
    assert run_e2e._DEFAULT_THRESHOLD == params["smoke_test"]["threshold"]
    assert run_e2e._DEFAULT_MAX_DUP_RATE == params["smoke_test"]["max_dup_rate"]
    assert run_e2e._DEFAULT_MIN_QUALITY_SCORE == params["smoke_test"]["min_quality_score"]
    assert run_e2e._DEFAULT_VERSION == str(params["data"]["version"])
    assert run_e2e._DEFAULT_SEED == params["data"]["seed"]
    assert run_e2e._DEFAULT_MAX_P95_LATENCY_MS == params["evaluate"]["max_p95_latency_ms"]
    assert run_e2e._DEFAULT_TRAIN_BACKEND == params["train"]["backend"]
    assert run_e2e._DEFAULT_BENCHMARK_BACKEND == params["deploy"]["benchmark_backend"]


def test_evaluator_no_fail_on_discard_preserves_report_and_logs_decision(tmp_path: Path) -> None:
    ckpt = _REPO_ROOT / "examples/vn-groupchat-mvp/models/v1.0.0-baseline"
    test_jsonl = _REPO_ROOT / "examples/vn-groupchat-mvp/versions/v1.0.0/test.jsonl"

    strict_out = tmp_path / "strict_eval.json"
    strict_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.evaluator",
            "--checkpoint",
            str(ckpt),
            "--test",
            str(test_jsonl),
            "--output",
            str(strict_out),
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert strict_proc.returncode == 2
    assert json.loads(strict_out.read_text(encoding="utf-8"))["promotion"]["decision"] == "DISCARD"

    dvc_out = tmp_path / "dvc_eval.json"
    dvc_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.evaluator",
            "--checkpoint",
            str(ckpt),
            "--test",
            str(test_jsonl),
            "--output",
            str(dvc_out),
            "--no-fail-on-discard",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert dvc_proc.returncode == 0, dvc_proc.stderr
    assert "[evaluator] Promotion decision: DISCARD" in dvc_proc.stderr
    assert json.loads(dvc_out.read_text(encoding="utf-8"))["promotion"]["decision"] == "DISCARD"


def test_deployer_on_discard_policy(tmp_path: Path) -> None:
    ckpt = _REPO_ROOT / "examples/vn-groupchat-mvp/models/v1.0.0-baseline"
    eval_report = tmp_path / "discard_eval.json"
    eval_report.write_text(
        json.dumps({"promotion": {"decision": "DISCARD", "reasons": ["dup_rate too high"]}}),
        encoding="utf-8",
    )

    fail_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.deployer",
            "package",
            "--checkpoint",
            str(ckpt),
            "--output-dir",
            str(tmp_path / "deploy_fail"),
            "--eval-report",
            str(eval_report),
            "--on-discard",
            "fail",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert fail_proc.returncode == 1
    assert "DISCARD" in fail_proc.stderr

    force_dir = tmp_path / "deploy_force"
    force_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.deployer",
            "package",
            "--checkpoint",
            str(ckpt),
            "--output-dir",
            str(force_dir),
            "--eval-report",
            str(eval_report),
            "--on-discard",
            "force",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert force_proc.returncode == 0, force_proc.stderr
    assert "WARNING: packaged checkpoint despite promotion.decision='DISCARD'" in force_proc.stderr
    assert (force_dir / "Modelfile").is_file()
