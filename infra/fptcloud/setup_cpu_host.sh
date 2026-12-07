#!/usr/bin/env bash
set -euo pipefail

# Idempotent bootstrap script for an FPT Cloud General Instance (CPU, Ubuntu 22.04/24.04).
# Installs:
#   - Build tools & Python venv (repo dev deps + dvc[s3])
#   - llama.cpp (convert_hf_to_gguf.py + llama-quantize) for GGUF conversion/quantization
#   - Ollama for local/staging model serving & latency benchmarking

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv}"
OLLAMA_HOST="${OLLAMA_HOST:-127.0.0.1:11434}"

SKIP_APT=false
SKIP_LLAMA_CPP=false
SKIP_OLLAMA=false
SKIP_PYTHON=false
DRY_RUN=false

usage() {
  cat <<'EOF'
Usage: setup_cpu_host.sh [OPTIONS]

Bootstrap an FPT Cloud CPU instance (Ubuntu 22.04/24.04) for DVC artifact sync,
GGUF quantization (llama.cpp), and Ollama inference benchmarking.

Options:
  --llama-cpp-dir <dir>   Target directory for llama.cpp (default: $HOME/llama.cpp)
  --venv-dir <dir>        Python virtualenv directory (default: <repo>/.venv)
  --skip-apt              Skip apt-get package installation
  --skip-llama-cpp        Skip cloning/building llama.cpp
  --skip-ollama           Skip installing/starting Ollama
  --skip-python           Skip creating Python venv and installing pip dependencies
  --dry-run               Print commands without executing them
  -h, --help              Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --llama-cpp-dir)
      [[ $# -ge 2 ]] || { echo "Error: --llama-cpp-dir requires a path." >&2; exit 2; }
      LLAMA_CPP_DIR="$2"
      shift 2
      ;;
    --venv-dir)
      [[ $# -ge 2 ]] || { echo "Error: --venv-dir requires a path." >&2; exit 2; }
      VENV_DIR="$2"
      shift 2
      ;;
    --skip-apt)
      SKIP_APT=true
      shift
      ;;
    --skip-llama-cpp)
      SKIP_LLAMA_CPP=true
      shift
      ;;
    --skip-ollama)
      SKIP_OLLAMA=true
      shift
      ;;
    --skip-python)
      SKIP_PYTHON=true
      shift
      ;;
    --dry-run)
      DRY_RUN=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

run_cmd() {
  if [[ "$DRY_RUN" == true ]]; then
    echo "[dry-run] $*"
  else
    "$@"
  fi
}

SUDO=""
if [[ "$(id -u)" -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
  SUDO="sudo"
fi

echo "==> [1/4] System packages"
if [[ "$SKIP_APT" == true ]]; then
  echo "Skipping apt-get (--skip-apt)."
elif command -v apt-get >/dev/null 2>&1 || [[ "$DRY_RUN" == true ]]; then
  run_cmd ${SUDO:+$SUDO} apt-get update -y
  run_cmd ${SUDO:+$SUDO} apt-get install -y \
    git curl ca-certificates build-essential cmake pkg-config \
    python3 python3-venv python3-pip jq
else
  echo "Warning: apt-get not found; ensure git, curl, cmake, build-essential, and python3-venv are installed." >&2
fi

echo "==> [2/4] Python virtualenv & DVC[s3]"
if [[ "$SKIP_PYTHON" == true ]]; then
  echo "Skipping Python setup (--skip-python)."
else
  if [[ ! -d "$VENV_DIR" || "$DRY_RUN" == true ]]; then
    run_cmd python3 -m venv "$VENV_DIR"
  fi
  run_cmd "$VENV_DIR/bin/python" -m pip install --upgrade pip
  run_cmd "$VENV_DIR/bin/python" -m pip install -r "$REPO_ROOT/requirements-dev.txt" "dvc[s3]>=3.0,<4"
fi

echo "==> [3/4] llama.cpp (convert_hf_to_gguf.py + llama-quantize)"
if [[ "$SKIP_LLAMA_CPP" == true ]]; then
  echo "Skipping llama.cpp (--skip-llama-cpp)."
else
  if [[ ! -d "$LLAMA_CPP_DIR/.git" ]]; then
    run_cmd git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_CPP_DIR"
  else
    echo "llama.cpp already present at $LLAMA_CPP_DIR"
  fi
  NPROC="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 2)"
  run_cmd cmake -S "$LLAMA_CPP_DIR" -B "$LLAMA_CPP_DIR/build" -DGGML_CUDA=OFF
  run_cmd cmake --build "$LLAMA_CPP_DIR/build" --target llama-quantize -j "$NPROC"
  if [[ "$SKIP_PYTHON" == false ]]; then
    run_cmd "$VENV_DIR/bin/python" -m pip install -r "$LLAMA_CPP_DIR/requirements/requirements-convert_hf_to_gguf.txt"
  fi
fi

echo "==> [4/4] Ollama"
if [[ "$SKIP_OLLAMA" == true ]]; then
  echo "Skipping Ollama (--skip-ollama)."
else
  if ! command -v ollama >/dev/null 2>&1 || [[ "$DRY_RUN" == true ]]; then
    if [[ "$DRY_RUN" == true ]]; then
      echo "[dry-run] curl -fsSL https://ollama.com/install.sh | sh"
    else
      curl -fsSL https://ollama.com/install.sh | sh
    fi
  else
    echo "Ollama already installed: $(ollama --version)"
  fi
  if command -v systemctl >/dev/null 2>&1 && [[ "$DRY_RUN" == false ]]; then
    ${SUDO:+$SUDO} systemctl enable --now ollama || true
  fi
  echo "Ollama host default: $OLLAMA_HOST"
fi

echo ""
echo "Host setup complete."
echo "Next steps:"
echo "  1. source \"$VENV_DIR/bin/activate\""
echo "  2. ./infra/fptcloud/configure_dvc_remote.sh --env-file infra/fptcloud/.env"
echo "  3. ./infra/fptcloud/deploy_and_benchmark.sh --env-file infra/fptcloud/.env --pull"
