"""Automated Kaggle T4 train + frozen-test eval loop (Issue #64).

Supports three subcommands:
- ``run``: Executed on a CUDA GPU host (Kaggle T4 or local GPU). Reads
  hyper-parameters from ``params.yaml`` (+ CLI overrides), optionally pulls
  DVC targets (incumbent checkpoint + data), trains with Unsloth, evaluates
  against the incumbent on the frozen test set, and writes the eval report
  JSON + wrapped train-meta JSON.
- ``package``: Builds a self-contained Kaggle kernel directory
  (``kernel-metadata.json`` + ``kernel_entry.py``) pinned to the current Git
  commit, reading secrets strictly at runtime via ``kaggle_secrets`` / env
  vars (never embedded in git or kernel files).
- ``push``: One-command local/CI launcher that packages, pushes the T4 kernel
  via ``kaggle kernels push``, polls ``kaggle kernels status`` with a queue
  timeout (printing interactive fallback instructions if QUEUED too long),
  and downloads the output artifacts on completion.
"""

from __future__ import annotations

import argparse
import importlib.metadata as importlib_metadata
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from scripts.common.params import load_params
from scripts.common.paths import find_project_root

DEFAULT_FRAMEWORK_REPO_URL = "https://github.com/2tsoftwareapp/data-centric-ml-workflow.git"
DEFAULT_REPO_URL = DEFAULT_FRAMEWORK_REPO_URL
DEFAULT_PARAMS_PATH = "params.yaml"
DEFAULT_PARAMS_SECTION = "train_gpu"
DEFAULT_TEST_PATH = "versions/v1.0.0/test.jsonl"
DEFAULT_INCUMBENT_CHECKPOINT: str | None = None
DEFAULT_DATA_DIR = "versions/v1.0.0"
DEFAULT_BUILD_ROOT = Path(".kaggle-build")

# Secret env vars that must NEVER be serialized into generated kernel files.
_SENSITIVE_ENV_KEYS: tuple[str, ...] = (
    "KAGGLE_KEY",
    "KAGGLE_API_TOKEN",
    "GITHUB_TOKEN",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "FPT_S3_ACCESS_KEY",
    "FPT_S3_SECRET_KEY",
)


@dataclass(frozen=True)
class KaggleTrainConfig:
    """Resolved train + eval configuration for a Kaggle T4 run."""

    run_id: str
    params_path: str = DEFAULT_PARAMS_PATH
    params_section: str = DEFAULT_PARAMS_SECTION
    data_dir: str = DEFAULT_DATA_DIR
    val_path: str | None = None
    test_path: str = DEFAULT_TEST_PATH
    output_dir: str = ""
    save_merged_dir: str | None = None
    previous_checkpoint: str | None = None
    incumbent_checkpoint: str | None = DEFAULT_INCUMBENT_CHECKPOINT
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    epochs: int = 3
    learning_rate: float = 2e-4
    lora_r: int = 16
    lora_alpha: int | None = None
    max_seq_length: int = 512
    replay_ratio: float = 0.1
    seed: int = 42
    min_val_samples: int = 50
    strict_val: bool = False
    early_stopping_patience: int | None = None
    eval_output: str = ""
    train_meta_output: str = ""
    eval_subset: int | None = None
    pairwise_details: bool = True
    dvc_targets: list[str] = field(default_factory=list)
    skip_dvc_pull: bool = False
    kernel_slug: str | None = None
    kernel_version: str | None = None
    dry_run: bool = False


def _framework_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _repo_root() -> Path:
    return find_project_root(fallback=_framework_root())


def _normalize_git_https_url(url: str) -> str:
    """Convert common SSH Git URLs (git@host:path or ssh://git@host/path) to HTTPS for Kaggle."""
    text = url.strip()
    scp_match = re.match(r"^git@([^:]+):(.+)$", text)
    if scp_match:
        return f"https://{scp_match.group(1)}/{scp_match.group(2)}"
    ssh_match = re.match(r"^ssh://(?:[^@]+@)?([^/]+)/(.+)$", text)
    if ssh_match:
        return f"https://{ssh_match.group(1)}/{ssh_match.group(2)}"
    return text


def _git_origin_url(cwd: Path | None = None) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "remote", "get-url", "origin"],
            cwd=cwd or _repo_root(),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return _normalize_git_https_url(out) if out else None
    except (OSError, subprocess.CalledProcessError):
        return None


def _resolve_framework_sha(explicit_sha: str | None = None) -> str:
    """Resolve pinned framework Git SHA without accidentally reading a parent project's .git."""
    if explicit_sha and explicit_sha.strip():
        return explicit_sha.strip()

    fw_root = _framework_root()
    if (fw_root / ".git").exists():
        sha = _git_head_sha(fw_root)
        if sha and sha != "HEAD":
            return sha

    try:
        dist = importlib_metadata.distribution("data-centric-ml-workflow")
        direct_url_raw = dist.read_text("direct_url.json")
        if direct_url_raw:
            direct_url = json.loads(direct_url_raw)
            commit_id = (direct_url.get("vcs_info") or {}).get("commit_id")
            if isinstance(commit_id, str) and commit_id.strip():
                return commit_id.strip()
    except (importlib_metadata.PackageNotFoundError, OSError, json.JSONDecodeError):
        pass

    raise ValueError(
        "Cannot determine pinned framework Git SHA from installed package metadata; "
        "pass --framework-sha explicitly."
    )


def _git_head_sha(cwd: Path | None = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd or _repo_root(),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out or "HEAD"
    except (OSError, subprocess.CalledProcessError):
        return "HEAD"


def _git_short_sha(cwd: Path | None = None) -> str:
    sha = _git_head_sha(cwd)
    return sha[:7] if sha != "HEAD" else "unknown"


def resolve_config(args: argparse.Namespace) -> KaggleTrainConfig:
    """Merge ``params.yaml`` section defaults with explicit CLI overrides."""
    params_path = Path(args.params_path)
    all_params = load_params(params_path)
    section = args.params_section
    if section not in all_params:
        raise KeyError(f"Section {section!r} not found in {params_path}")
    cfg = all_params[section]
    if not isinstance(cfg, dict):
        raise ValueError(f"Section {section!r} in {params_path} must be a mapping")

    run_id: str = args.run_id
    data_dir = args.data_dir or cfg.get("data_dir") or DEFAULT_DATA_DIR
    val_path = args.val_path if args.val_path is not None else cfg.get("val_path")
    # Intentionally derive output_dir from run_id (ignoring params.yaml output_dir/save_merged_dir)
    # so sweep/smoke runs never overwrite a promoted incumbent checkpoint.
    output_dir = args.output_dir or f"models/{run_id}"
    save_merged_dir = args.save_merged_dir
    previous_checkpoint = (
        args.previous_checkpoint
        if args.previous_checkpoint is not None
        else cfg.get("previous_checkpoint")
    )
    if previous_checkpoint == "":
        previous_checkpoint = None

    incumbent = (
        None
        if getattr(args, "no_incumbent", False)
        else (args.incumbent_checkpoint or previous_checkpoint or DEFAULT_INCUMBENT_CHECKPOINT)
    )

    eval_output = args.eval_output or f"eval/{run_id}-eval.json"
    train_meta_output = args.train_meta_output or f"eval/{run_id}-train-meta.json"

    lora_r = int(args.lora_r if args.lora_r is not None else cfg.get("lora_r", 16))
    lora_alpha_raw = args.lora_alpha if args.lora_alpha is not None else cfg.get("lora_alpha")
    lora_alpha = int(lora_alpha_raw) if lora_alpha_raw is not None else None

    dvc_targets: list[str] = list(args.dvc_target or [])
    if not dvc_targets and not args.skip_dvc_pull:
        for candidate in (previous_checkpoint, incumbent):
            if candidate:
                dvc_file = f"{candidate.rstrip('/')}.dvc"
                if dvc_file not in dvc_targets:
                    dvc_targets.append(dvc_file)

    return KaggleTrainConfig(
        run_id=run_id,
        params_path=str(params_path),
        params_section=section,
        data_dir=str(data_dir),
        val_path=str(val_path) if val_path else None,
        test_path=str(args.test_path),
        output_dir=str(output_dir),
        save_merged_dir=str(save_merged_dir) if save_merged_dir else None,
        previous_checkpoint=str(previous_checkpoint) if previous_checkpoint else None,
        incumbent_checkpoint=str(incumbent) if incumbent else None,
        base_model=str(args.base_model or cfg.get("base_model", "Qwen/Qwen2.5-1.5B-Instruct")),
        epochs=int(args.epochs if args.epochs is not None else cfg.get("epochs", 3)),
        learning_rate=float(
            args.learning_rate
            if args.learning_rate is not None
            else cfg.get("learning_rate", 2e-4)
        ),
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        max_seq_length=int(
            args.max_seq_length
            if args.max_seq_length is not None
            else cfg.get("max_seq_length", 512)
        ),
        replay_ratio=float(
            args.replay_ratio
            if args.replay_ratio is not None
            else cfg.get("replay_ratio", 0.1)
        ),
        seed=int(args.seed if args.seed is not None else cfg.get("seed", 42)),
        min_val_samples=int(
            args.min_val_samples
            if args.min_val_samples is not None
            else cfg.get("min_val_samples", 50)
        ),
        strict_val=bool(args.strict_val),
        early_stopping_patience=(
            int(args.early_stopping_patience)
            if args.early_stopping_patience is not None
            else (
                int(cfg["early_stopping_patience"])
                if cfg.get("early_stopping_patience") is not None
                else None
            )
        ),
        eval_output=str(eval_output),
        train_meta_output=str(train_meta_output),
        eval_subset=int(args.eval_subset) if args.eval_subset is not None else None,
        pairwise_details=not bool(getattr(args, "no_pairwise_details", False)),
        dvc_targets=dvc_targets,
        skip_dvc_pull=bool(args.skip_dvc_pull),
        kernel_slug=getattr(args, "kernel_slug", None),
        kernel_version=getattr(args, "kernel_version", None),
        dry_run=bool(getattr(args, "dry_run", False)),
    )


def build_trainer_command(cfg: KaggleTrainConfig, *, python_exe: str = sys.executable) -> list[str]:
    """Construct the ``scripts.trainer`` CLI invocation."""
    cmd = [
        python_exe,
        "-m",
        "scripts.trainer",
        "--backend",
        "unsloth",
        "--data-dir",
        cfg.data_dir,
        "--output-dir",
        cfg.output_dir,
        "--base-model",
        cfg.base_model,
        "--epochs",
        str(cfg.epochs),
        "--learning-rate",
        str(cfg.learning_rate),
        "--lora-r",
        str(cfg.lora_r),
        "--max-seq-length",
        str(cfg.max_seq_length),
        "--replay-ratio",
        str(cfg.replay_ratio),
        "--seed",
        str(cfg.seed),
        "--min-val-samples",
        str(cfg.min_val_samples),
    ]
    if cfg.lora_alpha is not None:
        cmd.extend(["--lora-alpha", str(cfg.lora_alpha)])
    if cfg.val_path:
        cmd.extend(["--val", cfg.val_path])
    if cfg.strict_val:
        cmd.append("--strict-val")
    if cfg.early_stopping_patience is not None:
        cmd.extend(["--early-stopping-patience", str(cfg.early_stopping_patience)])
    if cfg.previous_checkpoint:
        cmd.extend(["--previous-checkpoint", cfg.previous_checkpoint])
    if cfg.save_merged_dir:
        cmd.extend(["--save-merged-dir", cfg.save_merged_dir])
    return cmd


def build_evaluator_command(
    cfg: KaggleTrainConfig,
    *,
    test_path_override: str | None = None,
    python_exe: str = sys.executable,
) -> list[str]:
    """Construct the ``scripts.evaluator`` CLI invocation."""
    test_path = test_path_override or cfg.test_path
    cmd = [
        python_exe,
        "-m",
        "scripts.evaluator",
        "--checkpoint",
        cfg.output_dir,
        "--test",
        test_path,
        "--output",
        cfg.eval_output,
        "--seed",
        str(cfg.seed),
        "--no-fail-on-discard",
    ]
    if cfg.incumbent_checkpoint:
        cmd.extend(["--baseline-checkpoint", cfg.incumbent_checkpoint])
    if cfg.pairwise_details:
        cmd.append("--pairwise-details")
    if test_path_override is not None:
        cmd.append("--allow-unverified-test")
    return cmd


def _run_cmd(cmd: Sequence[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(shlex.quote(c) for c in cmd), flush=True)
    subprocess.run(list(cmd), cwd=cwd, env=env, check=True)


def _configure_and_pull_dvc(cfg: KaggleTrainConfig, *, cwd: Path) -> None:
    """Configure optional S3 DVC remote from env vars and pull requested targets."""
    if cfg.skip_dvc_pull or not cfg.dvc_targets:
        return
    existing_targets = [t for t in cfg.dvc_targets if (cwd / t).exists()]
    if not existing_targets:
        print(f"[kaggle_train] No matching .dvc files found for {cfg.dvc_targets}; skipping dvc pull.")
        return

    dvc_exe = shutil.which("dvc")
    if not dvc_exe:
        raise RuntimeError(
            "dvc CLI not found on PATH; install `dvc[s3]` or pass --skip-dvc-pull if targets are pre-mounted."
        )

    remote_url = os.environ.get("DVC_REMOTE_URL", "").strip()
    endpoint_url = os.environ.get("DVC_S3_ENDPOINT_URL", "").strip()
    if not remote_url:
        raise RuntimeError(
            f"DVC targets {existing_targets} require DVC_REMOTE_URL to pull from shared storage. "
            "Attach Kaggle UserSecret DVC_REMOTE_URL (plus DVC_S3_ENDPOINT_URL / AWS_ACCESS_KEY_ID / "
            "AWS_SECRET_ACCESS_KEY) or pass --skip-dvc-pull when targets are already local."
        )
    _run_cmd([dvc_exe, "remote", "add", "-d", "-f", "--local", "kaggle_s3", remote_url], cwd=cwd)
    if endpoint_url:
        _run_cmd(
            [dvc_exe, "remote", "modify", "--local", "kaggle_s3", "endpointurl", endpoint_url],
            cwd=cwd,
        )

    _run_cmd([dvc_exe, "pull", *existing_targets], cwd=cwd)


def wrap_train_meta(
    checkpoint_meta: dict[str, Any],
    cfg: KaggleTrainConfig,
    *,
    promotion_decision: str | None = None,
) -> dict[str, Any]:
    """Wrap raw ``checkpoint_meta.json`` into the repo's leaderboard-compatible envelope."""
    code_ver = checkpoint_meta.get("code_version") or _git_short_sha()
    source_parts = [f"Automated Kaggle T4 train loop (scripts.kaggle_train, code {code_ver})"]
    if cfg.kernel_slug:
        ver_suffix = f" v{cfg.kernel_version}" if cfg.kernel_version else ""
        source_parts.append(f"kernel {cfg.kernel_slug}{ver_suffix}")
    annotations: dict[str, Any] = {
        "run_id": cfg.run_id,
        "params_section": cfg.params_section,
        "eval_report": cfg.eval_output,
        "promotion_decision": promotion_decision,
    }
    if cfg.kernel_slug:
        annotations["kernel_slug"] = cfg.kernel_slug
    if cfg.kernel_version:
        annotations["kernel_version"] = cfg.kernel_version
    if cfg.eval_subset is not None:
        annotations["eval_subset"] = cfg.eval_subset
    return {
        "source": "; ".join(source_parts) + ".",
        "checkpoint_meta": checkpoint_meta,
        "annotations": annotations,
    }


def _slice_jsonl(src: Path, limit: int, dst: Path) -> Path:
    lines = [ln for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(lines[:limit]) + "\n", encoding="utf-8")
    return dst


def run_loop(cfg: KaggleTrainConfig, *, cwd: Path | None = None) -> dict[str, Any]:
    """Execute DVC pull -> Unsloth train -> frozen-test eval -> write train-meta wrapper."""
    workdir = (cwd or _repo_root()).resolve()
    trainer_cmd = build_trainer_command(cfg)

    if cfg.eval_subset is not None and cfg.eval_subset <= 0:
        raise ValueError("--eval-subset must be a positive integer")

    if cfg.dry_run:
        dry_test_override = f"<subset:{cfg.eval_subset}>" if cfg.eval_subset is not None else None
        eval_cmd = build_evaluator_command(cfg, test_path_override=dry_test_override)
        plan = {
            "dry_run": True,
            "config": asdict(cfg),
            "dvc_targets": [] if cfg.skip_dvc_pull else cfg.dvc_targets,
            "trainer_cmd": trainer_cmd,
            "evaluator_cmd": eval_cmd,
        }
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return plan

    temp_dir: Path | None = None
    try:
        _configure_and_pull_dvc(cfg, cwd=workdir)

        train_split = workdir / cfg.data_dir / "train.jsonl"
        if not train_split.is_file():
            raise FileNotFoundError(
                f"Training split not found: {train_split}. "
                "Ensure --project-repo-url points to your project repository (e.g. vitext) "
                "or pass a valid --data-dir."
            )
        raw_test_file = workdir / cfg.test_path
        if not raw_test_file.is_file():
            raise FileNotFoundError(
                f"Test split not found: {raw_test_file}. Pass a valid --test-path."
            )

        test_override: str | None = None
        if cfg.eval_subset is not None:
            temp_dir = Path(tempfile.mkdtemp(prefix="dcmw_smoke_test_"))
            sliced = _slice_jsonl(raw_test_file, cfg.eval_subset, temp_dir / "test_subset.jsonl")
            test_override = str(sliced)

        eval_cmd = build_evaluator_command(cfg, test_path_override=test_override)
        _run_cmd(trainer_cmd, cwd=workdir)
        _run_cmd(eval_cmd, cwd=workdir)

        ckpt_meta_path = workdir / cfg.output_dir / "checkpoint_meta.json"
        ckpt_meta = json.loads(ckpt_meta_path.read_text(encoding="utf-8"))

        eval_report_path = workdir / cfg.eval_output
        eval_report = json.loads(eval_report_path.read_text(encoding="utf-8"))
        promotion_decision = (eval_report.get("promotion") or {}).get("decision")

        wrapped = wrap_train_meta(ckpt_meta, cfg, promotion_decision=promotion_decision)
        meta_out_path = workdir / cfg.train_meta_output
        meta_out_path.parent.mkdir(parents=True, exist_ok=True)
        meta_out_path.write_text(
            json.dumps(wrapped, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        summary = {
            "run_id": cfg.run_id,
            "promotion_decision": promotion_decision,
            "eval_output": str(eval_report_path),
            "train_meta_output": str(meta_out_path),
            "metrics": eval_report.get("metrics"),
            "bridge": eval_report.get("bridge"),
        }
        print("KAGGLE_TRAIN_DONE", flush=True)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return summary
    finally:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)


def _assert_no_secrets(content: str) -> None:
    for key in _SENSITIVE_ENV_KEYS:
        val = os.environ.get(key, "").strip()
        if val and len(val) >= 6 and val in content:
            raise RuntimeError(f"Refusing to emit kernel file containing secret env var {key}")


def _render_kernel_entry(
    cfg: KaggleTrainConfig,
    *,
    project_repo_url: str,
    project_sha: str,
    framework_repo_url: str,
    framework_sha: str,
    kernel_slug: str,
    export_adapter: bool = False,
) -> str:
    """Render a self-contained Python entry script for Kaggle T4 execution."""
    run_args = [
        "run",
        "--run-id",
        cfg.run_id,
        "--params-path",
        cfg.params_path,
        "--params-section",
        cfg.params_section,
        "--data-dir",
        cfg.data_dir,
        "--test-path",
        cfg.test_path,
        "--output-dir",
        cfg.output_dir,
        "--base-model",
        cfg.base_model,
        "--epochs",
        str(cfg.epochs),
        "--learning-rate",
        str(cfg.learning_rate),
        "--lora-r",
        str(cfg.lora_r),
        "--max-seq-length",
        str(cfg.max_seq_length),
        "--replay-ratio",
        str(cfg.replay_ratio),
        "--seed",
        str(cfg.seed),
        "--min-val-samples",
        str(cfg.min_val_samples),
        "--eval-output",
        cfg.eval_output,
        "--train-meta-output",
        cfg.train_meta_output,
        "--kernel-slug",
        kernel_slug,
    ]
    if cfg.lora_alpha is not None:
        run_args.extend(["--lora-alpha", str(cfg.lora_alpha)])
    if cfg.val_path:
        run_args.extend(["--val-path", cfg.val_path])
    if cfg.strict_val:
        run_args.append("--strict-val")
    if cfg.early_stopping_patience is not None:
        run_args.extend(["--early-stopping-patience", str(cfg.early_stopping_patience)])
    if cfg.previous_checkpoint:
        run_args.extend(["--previous-checkpoint", cfg.previous_checkpoint])
    if cfg.save_merged_dir:
        run_args.extend(["--save-merged-dir", cfg.save_merged_dir])
    if cfg.incumbent_checkpoint:
        run_args.extend(["--incumbent-checkpoint", cfg.incumbent_checkpoint])
    else:
        run_args.append("--no-incumbent")
    if cfg.eval_subset is not None:
        run_args.extend(["--eval-subset", str(cfg.eval_subset)])
    if not cfg.pairwise_details:
        run_args.append("--no-pairwise-details")
    if cfg.skip_dvc_pull:
        run_args.append("--skip-dvc-pull")
    for target in cfg.dvc_targets:
        run_args.extend(["--dvc-target", target])

    eval_basename = Path(cfg.eval_output).name
    meta_basename = Path(cfg.train_meta_output).name

    return f'''"""Auto-generated Kaggle T4 train+eval kernel entry (Issue #64).

Pinned framework commit: {framework_sha} ({framework_repo_url})
Pinned project commit:   {project_sha} ({project_repo_url})
Run ID: {cfg.run_id}
Kernel: {kernel_slug}

Secrets (optional) are read at runtime from Kaggle UserSecrets and never stored in this script:
  - GITHUB_TOKEN (only needed when project_repo_url is a private GitHub repository)
  - DVC_REMOTE_URL, DVC_S3_ENDPOINT_URL, AWS_ACCESS_KEY_ID / FPT_S3_ACCESS_KEY, AWS_SECRET_ACCESS_KEY / FPT_S3_SECRET_KEY
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

FRAMEWORK_REPO_URL = {framework_repo_url!r}
FRAMEWORK_SHA = {framework_sha!r}
PROJECT_REPO_URL = {project_repo_url!r}
PROJECT_SHA = {project_sha!r}
WORK = Path("/kaggle/working")
REPO = Path("/tmp/dcmw-project")
RUN_ARGS = {run_args!r}
RUN_ID = {cfg.run_id!r}
OUTPUT_REL = {cfg.output_dir!r}
EVAL_REL = {cfg.eval_output!r}
META_REL = {cfg.train_meta_output!r}
EVAL_OUT_NAME = {eval_basename!r}
META_OUT_NAME = {meta_basename!r}
FORCE_EXPORT_ADAPTER = {bool(export_adapter)!r}


def sh(cmd: list[str] | str, **kw) -> None:
    print("+", cmd, flush=True)
    subprocess.run(cmd, check=True, shell=isinstance(cmd, str), **kw)


def _git_clone_project(url: str, dest: Path) -> None:
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    env = dict(os.environ)
    if token and url.startswith("https://"):
        basic = base64.b64encode(f"x-access-token:{{token}}".encode("utf-8")).decode("ascii")
        env["GIT_CONFIG_COUNT"] = "1"
        env["GIT_CONFIG_KEY_0"] = "http.extraHeader"
        env["GIT_CONFIG_VALUE_0"] = f"Authorization: Basic {{basic}}"
    cmd = ["git", "clone", "-q", url, str(dest)]
    print(f"+ git clone -q {{url}} {{dest}}", flush=True)
    try:
        subprocess.run(cmd, check=True, env=env)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"git clone {{url}} failed (exit {{exc.returncode}})") from None


def load_kaggle_secrets() -> None:
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore
    except Exception:
        return
    client = UserSecretsClient()
    mapping = [
        ("GITHUB_TOKEN", "GITHUB_TOKEN"),
        ("DVC_REMOTE_URL", "DVC_REMOTE_URL"),
        ("DVC_S3_ENDPOINT_URL", "DVC_S3_ENDPOINT_URL"),
        ("AWS_ACCESS_KEY_ID", "AWS_ACCESS_KEY_ID"),
        ("AWS_SECRET_ACCESS_KEY", "AWS_SECRET_ACCESS_KEY"),
        ("FPT_S3_ACCESS_KEY", "AWS_ACCESS_KEY_ID"),
        ("FPT_S3_SECRET_KEY", "AWS_SECRET_ACCESS_KEY"),
    ]
    for secret_name, env_name in mapping:
        if os.environ.get(env_name):
            continue
        try:
            val = client.get_secret(secret_name)
            if val:
                os.environ[env_name] = val
        except Exception:
            pass


def ensure_deps() -> None:
    try:
        import unsloth  # noqa: F401
    except Exception:
        sh([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "unsloth", "trl", "peft", "accelerate", "bitsandbytes"])
        sh([sys.executable, "-m", "pip", "install", "-q", "unsloth_zoo", "xformers", "datasets", "pyyaml"])
    if shutil.which("dvc") is None:
        sh([sys.executable, "-m", "pip", "install", "-q", "dvc[s3]"])
    sh([sys.executable, "-m", "pip", "install", "-q", "--no-deps", f"git+{{FRAMEWORK_REPO_URL}}@{{FRAMEWORK_SHA}}"])


def main() -> None:
    sh("nvidia-smi")
    load_kaggle_secrets()
    ensure_deps()

    shutil.rmtree(REPO, ignore_errors=True)
    try:
        _git_clone_project(PROJECT_REPO_URL, REPO)
        sh(["git", "-C", str(REPO), "checkout", "-q", PROJECT_SHA])
        sh(["git", "-C", str(REPO), "rev-parse", "HEAD"])

        cmd = [sys.executable, "-m", "scripts.kaggle_train", *RUN_ARGS]
        sh(cmd, cwd=REPO)

        for rel, out_name in ((EVAL_REL, EVAL_OUT_NAME), (META_REL, META_OUT_NAME)):
            src = REPO / rel
            if src.exists():
                dst = WORK / out_name
                shutil.copy2(src, dst)
                print(f"[kaggle_entry] Exported {{dst}}", flush=True)

        decision = None
        eval_src = REPO / EVAL_REL
        if eval_src.exists():
            try:
                decision = (json.loads(eval_src.read_text(encoding="utf-8")).get("promotion") or {{}}).get("decision")
            except Exception:
                decision = None

        adapter_src = REPO / OUTPUT_REL
        if adapter_src.is_dir() and (FORCE_EXPORT_ADAPTER or decision == "KEEP"):
            adapter_dst = WORK / RUN_ID
            shutil.rmtree(adapter_dst, ignore_errors=True)
            shutil.copytree(
                adapter_src,
                adapter_dst,
                ignore=shutil.ignore_patterns("checkpoint-*", "optimizer.pt", "scheduler.pt", "rng_state*.pth"),
            )
            print(f"[kaggle_entry] Exported adapter {{adapter_dst}} (decision={{decision}})", flush=True)
    finally:
        shutil.rmtree(REPO, ignore_errors=True)


if __name__ == "__main__":
    main()
'''


def package_kernel(
    cfg: KaggleTrainConfig,
    *,
    kaggle_username: str,
    kernel_slug: str,
    build_dir: Path,
    repo_url: str | None = None,
    repo_sha: str | None = None,
    framework_repo_url: str = DEFAULT_FRAMEWORK_REPO_URL,
    framework_sha: str | None = None,
    dataset_sources: Sequence[str] = (),
    title: str | None = None,
    export_adapter: bool = False,
) -> Path:
    """Create ``kernel-metadata.json`` and ``kernel_entry.py`` ready for ``kaggle kernels push``."""
    full_slug = kernel_slug if "/" in kernel_slug else f"{kaggle_username}/{kernel_slug}"
    short_slug = full_slug.split("/", 1)[1]
    proj_url = _normalize_git_https_url(repo_url) if repo_url else (_git_origin_url(_repo_root()) or "")
    fw_url_norm = _normalize_git_https_url(framework_repo_url).rstrip("/").removesuffix(".git").lower()
    proj_url_norm = proj_url.rstrip("/").removesuffix(".git").lower()
    if not proj_url or (proj_url_norm == fw_url_norm and not (_repo_root() / cfg.data_dir / "train.jsonl").is_file()):
        raise ValueError(
            "Project repo URL resolves to the framework repository (which contains no dataset). "
            "Pass --project-repo-url <your-project-repo-url> (e.g. https://github.com/2tsoftwareapp/vitext.git)."
        )
    proj_sha = repo_sha or _git_head_sha(_repo_root())
    fw_sha = _resolve_framework_sha(framework_sha)

    build_dir.mkdir(parents=True, exist_ok=True)
    entry_code = _render_kernel_entry(
        cfg,
        project_repo_url=proj_url,
        project_sha=proj_sha,
        framework_repo_url=framework_repo_url,
        framework_sha=fw_sha,
        kernel_slug=full_slug,
        export_adapter=export_adapter,
    )
    _assert_no_secrets(entry_code)

    metadata = {
        "id": full_slug,
        "title": title or short_slug,
        "code_file": "kernel_entry.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": list(dataset_sources),
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    meta_json = json.dumps(metadata, indent=2) + "\n"
    _assert_no_secrets(meta_json)

    (build_dir / "kernel_entry.py").write_text(entry_code, encoding="utf-8")
    (build_dir / "kernel-metadata.json").write_text(meta_json, encoding="utf-8")
    return build_dir


_STATUS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"KernelWorkerStatus\.([A-Za-z_]+)"),
    re.compile(r'\bstatus\s*[:=]\s*["\']?([A-Za-z_]+)["\']?', re.IGNORECASE),
    re.compile(r'\bhas status\s+["\']([A-Za-z_]+)["\']', re.IGNORECASE),
)


def _parse_kaggle_status(output: str) -> str:
    for pattern in _STATUS_PATTERNS:
        match = pattern.search(output)
        if match:
            token = match.group(1).lower()
            if token in {"complete", "completed"}:
                return "complete"
            if token in {"error", "failed"}:
                return "error"
            if token.startswith("cancel"):
                return "cancel"
            if token in {"running", "queued"}:
                return token
    return "unknown"


def push_and_collect(
    cfg: KaggleTrainConfig,
    *,
    kaggle_username: str,
    kernel_slug: str,
    build_dir: Path,
    download_dir: Path,
    repo_url: str | None = None,
    repo_sha: str | None = None,
    framework_repo_url: str = DEFAULT_FRAMEWORK_REPO_URL,
    framework_sha: str | None = None,
    dataset_sources: Sequence[str] = (),
    poll_interval_sec: int = 30,
    queue_timeout_sec: int = 900,
    max_wait_sec: int = 7200,
    no_wait: bool = False,
    export_adapter: bool = False,
) -> dict[str, Any]:
    """Package, push kernel to Kaggle T4, poll status, and download artifacts."""
    full_slug = kernel_slug if "/" in kernel_slug else f"{kaggle_username}/{kernel_slug}"
    package_kernel(
        cfg,
        kaggle_username=kaggle_username,
        kernel_slug=full_slug,
        build_dir=build_dir,
        repo_url=repo_url,
        repo_sha=repo_sha,
        framework_repo_url=framework_repo_url,
        framework_sha=framework_sha,
        dataset_sources=dataset_sources,
        export_adapter=export_adapter,
    )

    kaggle_exe = shutil.which("kaggle")
    if not kaggle_exe:
        raise RuntimeError(
            "kaggle CLI not found on PATH. Install via `pip install kaggle` or `uvx kaggle`, "
            "and place your API token in ~/.kaggle/kaggle.json (chmod 600)."
        )

    push_proc = subprocess.run(
        [kaggle_exe, "kernels", "push", "-p", str(build_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    push_stdout = (push_proc.stdout or "") + (push_proc.stderr or "")
    print(push_stdout.strip(), flush=True)

    if no_wait:
        return {"status": "pushed", "kernel_slug": full_slug, "build_dir": str(build_dir)}

    started = time.monotonic()
    queued_since: float | None = None
    consecutive_unknown = 0
    last_state = "unknown"

    while True:
        status_proc = subprocess.run(
            [kaggle_exe, "kernels", "status", full_slug],
            capture_output=True,
            text=True,
            check=True,
        )
        raw_status = ((status_proc.stdout or "") + (status_proc.stderr or "")).strip()
        last_state = _parse_kaggle_status(raw_status)
        elapsed = time.monotonic() - started
        print(f"[kaggle_train] status={last_state} ({elapsed:.0f}s): {raw_status}", flush=True)

        if last_state == "complete":
            break
        if last_state in {"error", "cancel"}:
            raise RuntimeError(f"Kaggle kernel {full_slug} ended with status={last_state}: {raw_status}")
        if last_state == "unknown":
            consecutive_unknown += 1
            if consecutive_unknown >= 3:
                raise RuntimeError(
                    f"Kaggle kernel {full_slug} returned unparseable status 3 times in a row: {raw_status}"
                )
        else:
            consecutive_unknown = 0

        if last_state == "queued":
            if queued_since is None:
                queued_since = time.monotonic()
            elif (time.monotonic() - queued_since) >= queue_timeout_sec:
                print(
                    f"\n[kaggle_train] Kernel {full_slug} stayed QUEUED for >= {queue_timeout_sec}s.\n"
                    f"Interactive fallback:\n"
                    f"  1. Open https://www.kaggle.com/code/{full_slug}\n"
                    f"  2. Enable Accelerator: GPU T4 x2 + Internet ON\n"
                    f"  3. Run {build_dir / 'kernel_entry.py'} interactively in a cell\n"
                    f"  4. Copy /kaggle/working/{Path(cfg.eval_output).name} and "
                    f"/kaggle/working/{Path(cfg.train_meta_output).name} back into {Path(cfg.eval_output).parent}/\n",
                    file=sys.stderr,
                )
                return {
                    "status": "queued_timeout",
                    "kernel_slug": full_slug,
                    "entry_script": str(build_dir / "kernel_entry.py"),
                }
        else:
            queued_since = None

        if elapsed >= max_wait_sec:
            raise TimeoutError(f"Kaggle kernel {full_slug} exceeded max_wait_sec={max_wait_sec}")
        time.sleep(poll_interval_sec)

    download_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [kaggle_exe, "kernels", "output", full_slug, "-p", str(download_dir)],
        check=True,
    )
    return {
        "status": "complete",
        "kernel_slug": full_slug,
        "download_dir": str(download_dir),
    }


def _add_common_run_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--run-id", required=True, help="Unique run ID (e.g. v1.3.0-unsloth-smoke).")
    parser.add_argument("--params-path", default=DEFAULT_PARAMS_PATH, help="Path to params.yaml.")
    parser.add_argument(
        "--params-section",
        default=DEFAULT_PARAMS_SECTION,
        help="params.yaml section to load defaults from (default: train_gpu).",
    )
    parser.add_argument("--data-dir", default=None, help="Dataset version directory (default: v1.1.0).")
    parser.add_argument("--val-path", default=None, help="Explicit validation JSONL path.")
    parser.add_argument("--test-path", default=DEFAULT_TEST_PATH, help="Frozen test JSONL path.")
    parser.add_argument("--output-dir", default=None, help="Candidate checkpoint output directory.")
    parser.add_argument("--save-merged-dir", default=None, help="Optional merged 16-bit checkpoint dir.")
    parser.add_argument("--previous-checkpoint", default=None, help="Previous checkpoint for continue-train.")
    parser.add_argument(
        "--incumbent-checkpoint",
        default=DEFAULT_INCUMBENT_CHECKPOINT,
        help="Incumbent checkpoint for side-by-side bridge eval.",
    )
    parser.add_argument(
        "--no-incumbent",
        action="store_true",
        help="Disable bridge evaluation against an incumbent checkpoint.",
    )
    parser.add_argument("--base-model", default=None, help="Base HuggingFace model ID.")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    parser.add_argument("--learning-rate", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--lora-r", type=int, default=None, help="Override LoRA rank.")
    parser.add_argument("--lora-alpha", type=int, default=None, help="Override LoRA alpha.")
    parser.add_argument("--max-seq-length", type=int, default=None, help="Override max sequence length.")
    parser.add_argument("--replay-ratio", type=float, default=None, help="Override replay ratio.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--min-val-samples", type=int, default=None, help="Min val samples warning threshold.")
    parser.add_argument("--strict-val", action="store_true", help="Fail if val samples < min-val-samples.")
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=None,
        help="Optional val_loss early-stopping patience in epochs (forwards to scripts.trainer).",
    )
    parser.add_argument("--eval-output", default=None, help="Path to write eval report JSON.")
    parser.add_argument("--train-meta-output", default=None, help="Path to write wrapped train-meta JSON.")
    parser.add_argument(
        "--eval-subset",
        type=int,
        default=None,
        help="Evaluate only the first N test turns (smoke tests only; sets --allow-unverified-test).",
    )
    parser.add_argument("--no-pairwise-details", action="store_true", help="Omit per-turn pairwise details.")
    parser.add_argument(
        "--dvc-target",
        action="append",
        default=None,
        help="Repeatable .dvc target to pull before training (default: auto-derived from checkpoints).",
    )
    parser.add_argument("--skip-dvc-pull", action="store_true", help="Skip `dvc pull` step.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m scripts.kaggle_train",
        description="Automated Kaggle T4 train+eval loop (package, push/poll, or run on GPU).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run DVC pull -> Unsloth train -> frozen-test eval on GPU.")
    _add_common_run_args(run_p)
    run_p.add_argument("--kernel-slug", default=None, help="Optional Kaggle kernel slug for annotations.")
    run_p.add_argument("--kernel-version", default=None, help="Optional Kaggle kernel version for annotations.")
    run_p.add_argument("--dry-run", action="store_true", help="Print resolved commands without executing.")

    pkg_p = sub.add_parser("package", help="Generate Kaggle kernel-metadata.json + kernel_entry.py.")
    _add_common_run_args(pkg_p)
    pkg_p.add_argument("--kaggle-username", default=os.environ.get("KAGGLE_USERNAME", ""), help="Kaggle username.")
    pkg_p.add_argument("--kernel-slug", required=True, help="Kaggle kernel slug (e.g. dcmw-train-eval).")
    pkg_p.add_argument("--build-dir", default=None, help="Output directory for packaged kernel files.")
    pkg_p.add_argument(
        "--project-repo-url",
        "--repo-url",
        dest="repo_url",
        default=None,
        help="Project Git repository URL containing datasets/params/DVC (default: active repo origin).",
    )
    pkg_p.add_argument(
        "--project-sha",
        "--repo-sha",
        dest="repo_sha",
        default=None,
        help="Project Git commit SHA to pin (default: active project HEAD).",
    )
    pkg_p.add_argument(
        "--framework-repo-url",
        default=DEFAULT_FRAMEWORK_REPO_URL,
        help="Framework Git repository URL for pip install inside Kaggle kernel.",
    )
    pkg_p.add_argument(
        "--framework-sha",
        default=None,
        help="Framework Git commit SHA to pin (default: installed framework HEAD).",
    )
    pkg_p.add_argument("--dataset-source", action="append", default=[], help="Optional Kaggle dataset slug(s).")
    pkg_p.add_argument(
        "--export-adapter",
        action="store_true",
        help="Always export adapter directory to /kaggle/working/<run_id> (by default exported automatically on KEEP).",
    )

    push_p = sub.add_parser("push", help="Package, push to Kaggle T4, poll, and download outputs.")
    _add_common_run_args(push_p)
    push_p.add_argument("--kaggle-username", default=os.environ.get("KAGGLE_USERNAME", ""), help="Kaggle username.")
    push_p.add_argument("--kernel-slug", required=True, help="Kaggle kernel slug (e.g. dcmw-train-eval).")
    push_p.add_argument("--build-dir", default=None, help="Directory for packaged kernel files.")
    push_p.add_argument(
        "--download-dir",
        default=None,
        help="Directory to download Kaggle kernel output artifacts into (default: kaggle-output/<run_id>).",
    )
    push_p.add_argument(
        "--project-repo-url",
        "--repo-url",
        dest="repo_url",
        default=None,
        help="Project Git repository URL containing datasets/params/DVC (default: active repo origin).",
    )
    push_p.add_argument(
        "--project-sha",
        "--repo-sha",
        dest="repo_sha",
        default=None,
        help="Project Git commit SHA to pin (default: active project HEAD).",
    )
    push_p.add_argument(
        "--framework-repo-url",
        default=DEFAULT_FRAMEWORK_REPO_URL,
        help="Framework Git repository URL for pip install inside Kaggle kernel.",
    )
    push_p.add_argument(
        "--framework-sha",
        default=None,
        help="Framework Git commit SHA to pin (default: installed framework HEAD).",
    )
    push_p.add_argument("--dataset-source", action="append", default=[], help="Optional Kaggle dataset slug(s).")
    push_p.add_argument("--poll-interval-sec", type=int, default=30, help="Status poll interval (seconds).")
    push_p.add_argument("--queue-timeout-sec", type=int, default=900, help="Fallback timeout when QUEUED (seconds).")
    push_p.add_argument("--max-wait-sec", type=int, default=7200, help="Overall max wait timeout (seconds).")
    push_p.add_argument("--no-wait", action="store_true", help="Exit immediately after `kaggle kernels push`.")
    push_p.add_argument(
        "--export-adapter",
        action="store_true",
        help="Always export adapter directory to /kaggle/working/<run_id> (by default exported automatically on KEEP).",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        cfg = resolve_config(args)
        if args.command == "run":
            run_loop(cfg)
            return 0

        username = args.kaggle_username.strip()
        if "/" not in args.kernel_slug and not username:
            raise ValueError(
                "Pass --kaggle-username (or set KAGGLE_USERNAME, or pass --kernel-slug <user>/<slug>)."
            )
        short_slug = args.kernel_slug.split("/", 1)[-1]
        build_dir = Path(args.build_dir) if args.build_dir else (DEFAULT_BUILD_ROOT / short_slug)

        if args.command == "package":
            out = package_kernel(
                cfg,
                kaggle_username=username,
                kernel_slug=args.kernel_slug,
                build_dir=build_dir,
                repo_url=args.repo_url,
                repo_sha=args.repo_sha,
                framework_repo_url=args.framework_repo_url,
                framework_sha=args.framework_sha,
                dataset_sources=args.dataset_source,
                export_adapter=args.export_adapter,
            )
            print(f"Packaged Kaggle kernel in {out}")
            return 0

        download_dir = Path(args.download_dir) if args.download_dir else (Path("kaggle-output") / cfg.run_id)
        result = push_and_collect(
            cfg,
            kaggle_username=username,
            kernel_slug=args.kernel_slug,
            build_dir=build_dir,
            download_dir=download_dir,
            repo_url=args.repo_url,
            repo_sha=args.repo_sha,
            framework_repo_url=args.framework_repo_url,
            framework_sha=args.framework_sha,
            dataset_sources=args.dataset_source,
            poll_interval_sec=args.poll_interval_sec,
            queue_timeout_sec=args.queue_timeout_sec,
            max_wait_sec=args.max_wait_sec,
            no_wait=args.no_wait,
            export_adapter=args.export_adapter,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["status"] in {"complete", "pushed"} else 2
    except (OSError, ValueError, KeyError, RuntimeError, TimeoutError, subprocess.CalledProcessError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
