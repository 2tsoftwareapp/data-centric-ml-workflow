"""Auto-generated Kaggle T4 train+eval kernel entry (Issue #64).

Pinned commit: b27d2eeb9f5d1c9859db7cb74f740b4241b8fb93
Run ID: v1.2.0-unsloth-smoke
Kernel: truongdq/dcmw-train-eval-smoke

Secrets (optional, only needed for `dvc pull` from FPT/S3 remote) are read at
runtime from Kaggle UserSecrets and never stored in this script:
  - DVC_REMOTE_URL
  - DVC_S3_ENDPOINT_URL
  - AWS_ACCESS_KEY_ID (or FPT_S3_ACCESS_KEY)
  - AWS_SECRET_ACCESS_KEY (or FPT_S3_SECRET_KEY)
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

REPO_URL = 'https://github.com/2tsoftwareapp/data-centric-ml-workflow.git'
REPO_SHA = 'b27d2eeb9f5d1c9859db7cb74f740b4241b8fb93'
WORK = Path("/kaggle/working")
REPO = WORK / "repo"
RUN_ARGS = ['run', '--run-id', 'v1.2.0-unsloth-smoke', '--params-path', 'params.yaml', '--params-section', 'train_gpu', '--data-dir', 'examples/vn-groupchat-mvp/versions/v1.2.0', '--test-path', 'examples/vn-groupchat-mvp/versions/v1.1.0/test.jsonl', '--output-dir', 'examples/vn-groupchat-mvp/models/v1.2.0-unsloth-smoke', '--base-model', 'Qwen/Qwen2.5-1.5B-Instruct', '--epochs', '1', '--learning-rate', '0.0002', '--lora-r', '16', '--max-seq-length', '512', '--replay-ratio', '0.1', '--seed', '42', '--min-val-samples', '50', '--eval-output', 'examples/vn-groupchat-mvp/eval/v1.2.0-unsloth-smoke-eval.json', '--train-meta-output', 'examples/vn-groupchat-mvp/eval/v1.2.0-unsloth-smoke-train-meta.json', '--kernel-slug', 'truongdq/dcmw-train-eval-smoke', '--val-path', 'examples/vn-groupchat-mvp/versions/v1.1.0/val.jsonl', '--incumbent-checkpoint', 'examples/vn-groupchat-mvp/models/v1.0.0-baseline', '--eval-subset', '15', '--skip-dvc-pull']
EVAL_REL = 'examples/vn-groupchat-mvp/eval/v1.2.0-unsloth-smoke-eval.json'
META_REL = 'examples/vn-groupchat-mvp/eval/v1.2.0-unsloth-smoke-train-meta.json'
EVAL_OUT_NAME = 'v1.2.0-unsloth-smoke-eval.json'
META_OUT_NAME = 'v1.2.0-unsloth-smoke-train-meta.json'


def sh(cmd: list[str] | str, **kw) -> None:
    print("+", cmd, flush=True)
    subprocess.run(cmd, check=True, shell=isinstance(cmd, str), **kw)


def load_kaggle_secrets() -> None:
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore
    except Exception:
        return
    client = UserSecretsClient()
    mapping = [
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


def main() -> None:
    sh("nvidia-smi")
    load_kaggle_secrets()
    ensure_deps()

    shutil.rmtree(REPO, ignore_errors=True)
    sh(["git", "clone", "-q", REPO_URL, str(REPO)])
    sh(["git", "-C", str(REPO), "checkout", "-q", REPO_SHA])
    sh(["git", "-C", str(REPO), "rev-parse", "HEAD"])

    cmd = [sys.executable, "-m", "scripts.kaggle_train", *RUN_ARGS]
    sh(cmd, cwd=REPO)

    for rel, out_name in ((EVAL_REL, EVAL_OUT_NAME), (META_REL, META_OUT_NAME)):
        src = REPO / rel
        if src.exists():
            dst = WORK / out_name
            shutil.copy2(src, dst)
            print(f"[kaggle_entry] Exported {dst}", flush=True)


if __name__ == "__main__":
    main()
