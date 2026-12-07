from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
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


def test_params_fallback_parser_edge_cases() -> None:
    sample = (
        'section:\n'
        '  quoted_hash: "#fff" # trailing comment\n'
        '  yes_bool: yes\n'
        '  off_bool: off\n'
        '  tilde_null: ~\n'
        '  nan_str: nan\n'
        '  inf_str: inf\n'
        '  sci_str: 2e-4\n'
        '  sci_float: 2.0e-4\n'
    )
    assert _parse_simple_yaml(sample) == yaml.safe_load(sample)

    with pytest.raises(ValueError):
        _parse_simple_yaml("")
    with pytest.raises(ValueError):
        _parse_simple_yaml("section:\n  nested:\n    deep: 1\n")
    with pytest.raises(ValueError):
        _parse_simple_yaml("section:\n  items: [1, 2, 3]\n")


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
        "clean_score_grounding_v120",
        "version_split_grounding_v120",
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
        assert declared_params <= interpolated, (
            f"Stage {stage_name!r} declares unused params: {declared_params - interpolated}"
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
    assert run_e2e._DEFAULT_BENCHMARK_LIMIT == params["smoke_test"]["benchmark_limit"]
    assert run_e2e._DEFAULT_VERSION == str(params["data"]["version"])
    assert run_e2e._DEFAULT_SEED == params["data"]["seed"]
    assert run_e2e._DEFAULT_MAX_P95_LATENCY_MS == params["evaluate"]["max_p95_latency_ms"]
    assert run_e2e._DEFAULT_REPLAY_RATIO == params["train"]["replay_ratio"]
    assert run_e2e._DEFAULT_MIN_WIN_RATE == params["evaluate"]["min_bridge_win_rate"]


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
        json.dumps(
            {
                "checkpoint_dir": str(ckpt),
                "promotion": {"decision": "DISCARD", "reasons": ["dup_rate too high"]},
            }
        ),
        encoding="utf-8",
    )

    # 'fail' rejects DISCARD.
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

    # 'allow-baseline' allows baseline DISCARD when report matches checkpoint.
    baseline_dir = tmp_path / "deploy_baseline"
    baseline_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.deployer",
            "package",
            "--checkpoint",
            str(ckpt),
            "--output-dir",
            str(baseline_dir),
            "--eval-report",
            str(eval_report),
            "--on-discard",
            "allow-baseline",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert baseline_proc.returncode == 0, baseline_proc.stderr
    assert "WARNING: packaged checkpoint despite promotion.decision='DISCARD'" in baseline_proc.stderr
    assert (baseline_dir / "Modelfile").is_file()

    # 'allow-baseline' still refuses non-baseline (e.g. unsloth) DISCARD checkpoints.
    unsloth_ckpt = tmp_path / "unsloth_ckpt"
    unsloth_ckpt.mkdir()
    (unsloth_ckpt / "checkpoint_meta.json").write_text(
        json.dumps({"backend": "unsloth"}),
        encoding="utf-8",
    )
    unsloth_eval = tmp_path / "unsloth_eval.json"
    unsloth_eval.write_text(
        json.dumps(
            {
                "checkpoint_dir": str(unsloth_ckpt),
                "promotion": {"decision": "DISCARD", "reasons": ["win_rate too low"]},
            }
        ),
        encoding="utf-8",
    )
    unsloth_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.deployer",
            "package",
            "--checkpoint",
            str(unsloth_ckpt),
            "--output-dir",
            str(tmp_path / "deploy_unsloth"),
            "--eval-report",
            str(unsloth_eval),
            "--on-discard",
            "allow-baseline",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert unsloth_proc.returncode == 1
    assert "DISCARD" in unsloth_proc.stderr

    # '--on-discard force' STILL requires --eval-report and matching checkpoint_dir.
    no_report_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.deployer",
            "package",
            "--checkpoint",
            str(ckpt),
            "--output-dir",
            str(tmp_path / "deploy_no_report"),
            "--on-discard",
            "force",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert no_report_proc.returncode == 1
    assert "eval_report_path is required" in no_report_proc.stderr

    mismatch_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.deployer",
            "package",
            "--checkpoint",
            str(ckpt),
            "--output-dir",
            str(tmp_path / "deploy_mismatch"),
            "--eval-report",
            str(unsloth_eval),
            "--on-discard",
            "force",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert mismatch_proc.returncode == 1
    assert "does not match target checkpoint" in mismatch_proc.stderr


def test_check_dvc_lock_ignores_unpulled_cached_outputs_but_flags_stale_lock() -> None:
    from scripts.check_dvc_lock import cached_output_paths, find_stale

    params = load_params(_REPO_ROOT / "params.yaml")
    dvc_doc = yaml.safe_load((_REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))
    cached = cached_output_paths(dvc_doc, params)
    model_dir = "examples/vn-groupchat-mvp/models/v{}-{}".format(
        params["data"]["version"], params["train"]["backend"]
    )
    assert cached == {model_dir}

    # Real `dvc status --json` output on a fresh clone (DVC 3.67) before `dvc pull`.
    fresh_clone = {
        "train": [{"changed outs": {model_dir: "not in cache"}}],
        "evaluate": [{"changed deps": {model_dir: "deleted"}}],
        "deploy": [{"changed deps": {model_dir: "deleted"}}],
    }
    assert find_stale(fresh_clone, cached) == []

    modified_dep = {"score": [{"changed deps": {"scripts/scorer": "modified"}}]}
    assert find_stale(modified_dep, cached) == ["score: changed deps scripts/scorer (modified)"]

    modified_param = {
        "score": [{"changed deps": {"params.yaml": {"data.threshold": "modified"}}}]
    }
    assert find_stale(modified_param, cached) == [
        "score: changed deps params.yaml:data.threshold (modified)"
    ]

    deleted_git_tracked = {
        "generate": [{"changed outs": {"examples/vn-groupchat-mvp/raw/collection_report.json": "deleted"}}]
    }
    assert find_stale(deleted_git_tracked, cached) == [
        "generate: changed outs examples/vn-groupchat-mvp/raw/collection_report.json (deleted)"
    ]
    assert find_stale({}, cached) == []


def test_check_dvc_lock_ignores_unpulled_standalone_dvc_outputs(tmp_path: Path) -> None:
    from scripts.check_dvc_lock import find_stale, standalone_output_paths

    models = tmp_path / "examples" / "demo" / "models"
    models.mkdir(parents=True)
    (models / "v9-unsloth.dvc").write_text(
        "outs:\n- md5: abc.dir\n  path: v9-unsloth\n", encoding="utf-8"
    )
    (models / "v9-uncached.dvc").write_text(
        "outs:\n- md5: def\n  path: notes.txt\n  cache: false\n", encoding="utf-8"
    )
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "untracked.dvc").write_text("outs:\n- path: x\n", encoding="utf-8")

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "examples"], cwd=tmp_path, check=True)
    cached = standalone_output_paths(tmp_path)
    assert cached == {"examples/demo/models/v9-unsloth"}

    # Real `dvc status --json` shape (DVC 3.67) for a `dvc add`-ed dir on a fresh clone.
    dvc_file = "examples/demo/models/v9-unsloth.dvc"
    fresh_clone = {dvc_file: [{"changed outs": {"examples/demo/models/v9-unsloth": "not in cache"}}]}
    assert find_stale(fresh_clone, cached) == []

    modified = {dvc_file: [{"changed outs": {"examples/demo/models/v9-unsloth": "modified"}}]}
    assert find_stale(modified, cached) == [
        f"{dvc_file}: changed outs examples/demo/models/v9-unsloth (modified)"
    ]


def test_check_dvc_lock_covers_repo_standalone_dvc_files() -> None:
    from scripts.check_dvc_lock import standalone_output_paths

    tracked = {
        p.relative_to(_REPO_ROOT).with_suffix("").as_posix()
        for p in _REPO_ROOT.glob("examples/*/models/*.dvc")
    }
    assert tracked <= standalone_output_paths(_REPO_ROOT)


def test_v120_grounding_snapshot_integrity() -> None:
    import hashlib

    mvp = _REPO_ROOT / "examples/vn-groupchat-mvp"
    v110_test = mvp / "versions/v1.1.0/test.jsonl"
    v120_dir = mvp / "versions/v1.2.0"
    manifest = json.loads((v120_dir / "manifest.json").read_text(encoding="utf-8"))

    # Frozen test must be byte-identical to v1.1.0.
    assert (v120_dir / "test.jsonl").read_bytes() == v110_test.read_bytes()
    assert manifest["frozen_test_preserved"] is True

    splits: dict[str, list[dict[str, Any]]] = {}
    for split_name in ("train", "val", "test"):
        split_path = v120_dir / f"{split_name}.jsonl"
        raw_bytes = split_path.read_bytes()
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        records = [json.loads(line) for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
        splits[split_name] = records

        assert manifest["counts"][split_name] == len(records)
        assert manifest["split_sha256"][split_name] == sha256

    assert manifest["counts"]["total"] == sum(len(v) for v in splits.values())

    test_ids = {rec["id"] for rec in splits["test"]}
    test_prompts = {(rec.get("context", ""), rec.get("question", "")) for rec in splits["test"]}
    for split_name in ("train", "val"):
        split_ids = {rec["id"] for rec in splits[split_name]}
        split_prompts = {(rec.get("context", ""), rec.get("question", "")) for rec in splits[split_name]}
        assert split_ids.isdisjoint(test_ids), f"{split_name} overlaps test IDs"
        assert split_prompts.isdisjoint(test_prompts), f"{split_name} overlaps test prompts"
    assert {rec["id"] for rec in splits["train"]}.isdisjoint({rec["id"] for rec in splits["val"]})


def test_v120_train_gpu_params_and_discard_metadata_consistent() -> None:
    params = load_params(_REPO_ROOT / "params.yaml")
    gpu_v120 = params["train_gpu_v120"]
    assert gpu_v120["replay_ratio"] == 1.0
    assert gpu_v120["previous_checkpoint"] == "examples/vn-groupchat-mvp/models/v1.1.0-unsloth"

    skill_text = (_REPO_ROOT / "skills/train-eval/SKILL.md").read_text(encoding="utf-8")
    assert "train_gpu_v120" in skill_text
    assert "--replay-ratio" in skill_text

    meta_path = _REPO_ROOT / "examples/vn-groupchat-mvp/eval/v1.2.0-unsloth-train-meta.json"
    doc = json.loads(meta_path.read_text(encoding="utf-8"))
    meta = doc["checkpoint_meta"]
    ann = doc["annotations"]
    assert doc["source"]
    assert meta["dataset_version"] == "1.2.0"
    assert meta["code_version"] == "cfc6ddd"
    assert meta["train_samples"] == 21
    assert meta["replay_samples"] == 21
    assert meta["total_effective_samples"] == 42
    assert meta["replay_ratio"] == gpu_v120["replay_ratio"]
    assert meta["hardware"]["peak_vram_gb"] > 0
    assert ann["promotion_decision"] == "DISCARD"
    assert ann["train_loss"] > 0
