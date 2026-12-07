#!/usr/bin/env bash
set -euo pipefail

# Idempotent bootstrap script for an FPT Cloud General Instance (CPU, Ubuntu 22.04/24.04).
# Installs:
#   - Build tools & Python venv (repo dev deps + dvc[s3])
#   - llama.cpp pinned to LLAMA_CPP_REF (convert_hf_to_gguf.py + llama-quantize)
#   - Ollama (optionally pinned via OLLAMA_VERSION) configured with OLLAMA_HOST

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
# shellcheck source=infra/fptcloud/_load_env.sh
source "$SCRIPT_DIR/_load_env.sh"

ENV_FILE=""
CLI_LLAMA_CPP_DIR=""
CLI_LLAMA_CPP_REF=""
CLI_VENV_DIR=""
CLI_OLLAMA_HOST=""
CLI_OLLAMA_VERSION=""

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
  --env-file <path>         Load environment variables from a .env file (data-only parser)
  --llama-cpp-dir <dir>     Target directory for llama.cpp (default: $HOME/llama.cpp)
  --llama-cpp-ref <ref>     Git tag or commit SHA to pin llama.cpp (default: b5092)
  --venv-dir <dir>          Python virtualenv directory (default: <repo>/.venv)
  --ollama-host <host>      Ollama bind address applied to systemd service (default: 127.0.0.1:11434)
  --ollama-version <ver>    Optional Ollama version to pin (e.g. 0.6.5)
  --skip-apt                Skip apt-get package installation
  --skip-llama-cpp          Skip cloning/building llama.cpp
  --skip-ollama             Skip installing/starting Ollama
  --skip-python             Skip creating Python venv and installing pip dependencies
  --dry-run                 Print commands without executing them
  -h, --help                Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --env-file)
      [[ $# -ge 2 ]] || { echo "Error: --env-file requires a path." >&2; exit 2; }
      ENV_FILE="$2"
      shift 2
      ;;
    --llama-cpp-dir)
      [[ $# -ge 2 ]] || { echo "Error: --llama-cpp-dir requires a path." >&2; exit 2; }
      CLI_LLAMA_CPP_DIR="$2"
      shift 2
      ;;
    --llama-cpp-ref)
      [[ $# -ge 2 ]] || { echo "Error: --llama-cpp-ref requires a git ref." >&2; exit 2; }
      CLI_LLAMA_CPP_REF="$2"
      shift 2
      ;;
    --venv-dir)
      [[ $# -ge 2 ]] || { echo "Error: --venv-dir requires a path." >&2; exit 2; }
      CLI_VENV_DIR="$2"
      shift 2
      ;;
    --ollama-host)
      [[ $# -ge 2 ]] || { echo "Error: --ollama-host requires a value." >&2; exit 2; }
      CLI_OLLAMA_HOST="$2"
      shift 2
      ;;
    --ollama-version)
      [[ $# -ge 2 ]] || { echo "Error: --ollama-version requires a version." >&2; exit 2; }
      CLI_OLLAMA_VERSION="$2"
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

if [[ -n "$ENV_FILE" ]]; then
  load_env_file "$ENV_FILE"
elif [[ -f "$SCRIPT_DIR/.env" ]]; then
  load_env_file "$SCRIPT_DIR/.env"
fi

LLAMA_CPP_DIR="${CLI_LLAMA_CPP_DIR:-${LLAMA_CPP_DIR:-$HOME/llama.cpp}}"
LLAMA_CPP_REF="${CLI_LLAMA_CPP_REF:-${LLAMA_CPP_REF:-b5092}}"
VENV_DIR="${CLI_VENV_DIR:-${VENV_DIR:-$REPO_ROOT/.venv}}"
OLLAMA_HOST="${CLI_OLLAMA_HOST:-${OLLAMA_HOST:-127.0.0.1:11434}}"
OLLAMA_VERSION="${CLI_OLLAMA_VERSION:-${OLLAMA_VERSION:-}}"

if [[ ! "$LLAMA_CPP_REF" =~ ^[A-Za-z0-9._/][A-Za-z0-9._/-]*$ ]]; then
  echo "Error: Invalid LLAMA_CPP_REF: '$LLAMA_CPP_REF'" >&2
  exit 1
fi
if [[ -n "$OLLAMA_VERSION" && ! "$OLLAMA_VERSION" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "Error: Invalid OLLAMA_VERSION: '$OLLAMA_VERSION'" >&2
  exit 1
fi
if [[ ! "$OLLAMA_HOST" =~ ^[]A-Za-z0-9.:/_\[-]+$ ]]; then
  echo "Error: Invalid OLLAMA_HOST: '$OLLAMA_HOST'" >&2
  exit 1
fi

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

echo "==> [3/4] llama.cpp pinned to $LLAMA_CPP_REF (convert_hf_to_gguf.py + llama-quantize)"
if [[ "$SKIP_LLAMA_CPP" == true ]]; then
  echo "Skipping llama.cpp (--skip-llama-cpp)."
else
  if [[ ! -d "$LLAMA_CPP_DIR/.git" ]]; then
    if [[ -d "$LLAMA_CPP_DIR" && -n "$(ls -A "$LLAMA_CPP_DIR")" ]]; then
      echo "Error: LLAMA_CPP_DIR '$LLAMA_CPP_DIR' already exists, is non-empty, and is not a Git repository." >&2
      exit 1
    fi
    run_cmd mkdir -p "$LLAMA_CPP_DIR"
    run_cmd git -C "$LLAMA_CPP_DIR" init
    run_cmd git -C "$LLAMA_CPP_DIR" remote add origin https://github.com/ggml-org/llama.cpp.git
  fi
  run_cmd git -C "$LLAMA_CPP_DIR" fetch --depth 1 origin -- "$LLAMA_CPP_REF"
  run_cmd git -C "$LLAMA_CPP_DIR" checkout --detach FETCH_HEAD
  NPROC="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 2)"
  run_cmd cmake -S "$LLAMA_CPP_DIR" -B "$LLAMA_CPP_DIR/build" -DGGML_CUDA=OFF
  run_cmd cmake --build "$LLAMA_CPP_DIR/build" --target llama-quantize -j "$NPROC"
  if [[ "$SKIP_PYTHON" == false ]]; then
    run_cmd "$VENV_DIR/bin/python" -m pip install -r "$LLAMA_CPP_DIR/requirements/requirements-convert_hf_to_gguf.txt"
  fi
fi

echo "==> [4/4] Ollama (OLLAMA_HOST=$OLLAMA_HOST${OLLAMA_VERSION:+, version=$OLLAMA_VERSION})"
if [[ "$SKIP_OLLAMA" == true ]]; then
  echo "Skipping Ollama (--skip-ollama)."
else
  if ! command -v ollama >/dev/null 2>&1 || [[ "$DRY_RUN" == true ]]; then
    if [[ "$DRY_RUN" == true ]]; then
      if [[ -n "$OLLAMA_VERSION" ]]; then
        echo "[dry-run] curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION=$OLLAMA_VERSION sh"
      else
        echo "[dry-run] curl -fsSL https://ollama.com/install.sh | sh"
      fi
    else
      if [[ -n "$OLLAMA_VERSION" ]]; then
        curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION="$OLLAMA_VERSION" sh
      else
        curl -fsSL https://ollama.com/install.sh | sh
      fi
    fi
  else
    echo "Ollama already installed: $(ollama --version)"
  fi

  if command -v systemctl >/dev/null 2>&1 || [[ "$DRY_RUN" == true ]]; then
    OVERRIDE_DIR="/etc/systemd/system/ollama.service.d"
    OVERRIDE_FILE="$OVERRIDE_DIR/override.conf"
    run_cmd ${SUDO:+$SUDO} mkdir -p "$OVERRIDE_DIR"
    if [[ "$DRY_RUN" == true ]]; then
      echo "[dry-run] write $OVERRIDE_FILE with Environment=\"OLLAMA_HOST=$OLLAMA_HOST\""
    else
      printf '[Service]\nEnvironment="OLLAMA_HOST=%s"\n' "$OLLAMA_HOST" | ${SUDO:+$SUDO} tee "$OVERRIDE_FILE" >/dev/null
    fi
    run_cmd ${SUDO:+$SUDO} systemctl daemon-reload
    run_cmd ${SUDO:+$SUDO} systemctl enable --now ollama
    run_cmd ${SUDO:+$SUDO} systemctl restart ollama
    if [[ "$DRY_RUN" == true ]]; then
      echo "[dry-run] systemctl is-active --quiet ollama"
    elif ! systemctl is-active --quiet ollama; then
      echo "Error: ollama systemd service failed to start." >&2
      ${SUDO:+$SUDO} systemctl status ollama --no-pager >&2 || true
      exit 1
    fi
  fi
fi

echo ""
echo "Host setup complete."
echo "Next steps:"
echo "  1. source \"$VENV_DIR/bin/activate\""
echo "  2. ./infra/fptcloud/configure_dvc_remote.sh --env-file infra/fptcloud/.env"
echo "  3. ./infra/fptcloud/deploy_and_benchmark.sh --env-file infra/fptcloud/.env --pull"
