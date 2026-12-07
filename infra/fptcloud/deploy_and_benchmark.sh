#!/usr/bin/env bash
set -euo pipefail

# End-to-end GGUF packaging + Ollama registration + latency benchmark runner
# for an FPT Cloud CPU Instance.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

ENV_FILE=""
DEPLOY_VERSION="${DEPLOY_VERSION:-v1.1.0}"
MODEL_NAME="${MODEL_NAME:-vn-groupchat-mvp}"
QUANTIZATION="${QUANTIZATION:-Q4_K_M}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-}"
DEPLOY_DIR="${DEPLOY_DIR:-}"
BENCH_INPUT="${BENCH_INPUT:-}"
BENCH_OUTPUT="${BENCH_OUTPUT:-}"
BENCH_LIMIT="${BENCH_LIMIT:-50}"
TARGET_P95_MS="${TARGET_P95_MS:-1500}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"

DO_PULL=false
SKIP_CONVERT=false
SKIP_DEMO=false
DRY_RUN=false

usage() {
  cat <<'EOF'
Usage: deploy_and_benchmark.sh [OPTIONS]

Pull checkpoint (optional), convert & quantize to GGUF + register with Ollama,
then run scripts.deployer benchmark and demo on a CPU host.

Options:
  --env-file <path>         Load environment variables from a .env file
  --version <ver>           Dataset/deploy version (default: v1.1.0)
  --checkpoint <dir>        Path to merged HF checkpoint directory
  --deploy-dir <dir>        Output dir containing Modelfile & convert_and_quantize.sh
  --model-name <name>       Ollama model name (default: vn-groupchat-mvp)
  --quantization <quant>    GGUF quantization level (default: Q4_K_M)
  --input <jsonl>           Benchmark JSONL dataset (default: frozen test.jsonl for --version)
  --output <json>           Latency report output path
  --limit <n>               Number of benchmark queries (default: 50)
  --target-p95-ms <ms>      p95 latency gate in ms (default: 1500)
  --pull                    Run `dvc pull` before packaging
  --skip-convert            Skip convert_and_quantize.sh (model already registered in Ollama)
  --skip-demo               Skip single-turn demo check after benchmark
  --dry-run                 Validate arguments and print commands without executing
  -h, --help                Show this help message
EOF
}

# Preserve explicit CLI overrides over env file values
CLI_DEPLOY_VERSION=""
CLI_MODEL_NAME=""
CLI_QUANTIZATION=""
CLI_CHECKPOINT_DIR=""
CLI_DEPLOY_DIR=""
CLI_BENCH_INPUT=""
CLI_BENCH_OUTPUT=""
CLI_BENCH_LIMIT=""
CLI_TARGET_P95_MS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --env-file)
      [[ $# -ge 2 ]] || { echo "Error: --env-file requires a path." >&2; exit 2; }
      ENV_FILE="$2"
      shift 2
      ;;
    --version)
      [[ $# -ge 2 ]] || { echo "Error: --version requires a value." >&2; exit 2; }
      CLI_DEPLOY_VERSION="$2"
      shift 2
      ;;
    --checkpoint)
      [[ $# -ge 2 ]] || { echo "Error: --checkpoint requires a path." >&2; exit 2; }
      CLI_CHECKPOINT_DIR="$2"
      shift 2
      ;;
    --deploy-dir)
      [[ $# -ge 2 ]] || { echo "Error: --deploy-dir requires a path." >&2; exit 2; }
      CLI_DEPLOY_DIR="$2"
      shift 2
      ;;
    --model-name)
      [[ $# -ge 2 ]] || { echo "Error: --model-name requires a value." >&2; exit 2; }
      CLI_MODEL_NAME="$2"
      shift 2
      ;;
    --quantization)
      [[ $# -ge 2 ]] || { echo "Error: --quantization requires a value." >&2; exit 2; }
      CLI_QUANTIZATION="$2"
      shift 2
      ;;
    --input)
      [[ $# -ge 2 ]] || { echo "Error: --input requires a path." >&2; exit 2; }
      CLI_BENCH_INPUT="$2"
      shift 2
      ;;
    --output)
      [[ $# -ge 2 ]] || { echo "Error: --output requires a path." >&2; exit 2; }
      CLI_BENCH_OUTPUT="$2"
      shift 2
      ;;
    --limit)
      [[ $# -ge 2 ]] || { echo "Error: --limit requires an integer." >&2; exit 2; }
      CLI_BENCH_LIMIT="$2"
      shift 2
      ;;
    --target-p95-ms)
      [[ $# -ge 2 ]] || { echo "Error: --target-p95-ms requires a number." >&2; exit 2; }
      CLI_TARGET_P95_MS="$2"
      shift 2
      ;;
    --pull)
      DO_PULL=true
      shift
      ;;
    --skip-convert)
      SKIP_CONVERT=true
      shift
      ;;
    --skip-demo)
      SKIP_DEMO=true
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
  if [[ ! -f "$ENV_FILE" ]]; then
    echo "Error: env file not found: $ENV_FILE" >&2
    exit 1
  fi
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
elif [[ -f "$SCRIPT_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$SCRIPT_DIR/.env"
  set +a
fi

DEPLOY_VERSION="${CLI_DEPLOY_VERSION:-${DEPLOY_VERSION:-v1.1.0}}"
MODEL_NAME="${CLI_MODEL_NAME:-${MODEL_NAME:-vn-groupchat-mvp}}"
QUANTIZATION="${CLI_QUANTIZATION:-${QUANTIZATION:-Q4_K_M}}"
CHECKPOINT_DIR="${CLI_CHECKPOINT_DIR:-${CHECKPOINT_DIR:-$REPO_ROOT/examples/vn-groupchat-mvp/models/${DEPLOY_VERSION}-merged}}"
DEPLOY_DIR="${CLI_DEPLOY_DIR:-${DEPLOY_DIR:-$REPO_ROOT/examples/vn-groupchat-mvp/deploy/${DEPLOY_VERSION}}}"
BENCH_INPUT="${CLI_BENCH_INPUT:-${BENCH_INPUT:-$REPO_ROOT/examples/vn-groupchat-mvp/versions/${DEPLOY_VERSION}/test.jsonl}}"
BENCH_OUTPUT="${CLI_BENCH_OUTPUT:-${BENCH_OUTPUT:-${DEPLOY_DIR}/latency_report_ollama_cpu.json}}"
BENCH_LIMIT="${CLI_BENCH_LIMIT:-${BENCH_LIMIT:-50}}"
TARGET_P95_MS="${CLI_TARGET_P95_MS:-${TARGET_P95_MS:-1500}}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"

if [[ ! "$BENCH_LIMIT" =~ ^[1-9][0-9]*$ ]]; then
  echo "Error: --limit must be a positive integer, got '$BENCH_LIMIT'." >&2
  exit 1
fi

run_cmd() {
  if [[ "$DRY_RUN" == true ]]; then
    echo "[dry-run] $*"
  else
    "$@"
  fi
}

cd "$REPO_ROOT"

if [[ "$DO_PULL" == true ]]; then
  echo "==> [1/4] Pulling DVC artifacts"
  run_cmd dvc pull
else
  echo "==> [1/4] Skipping dvc pull (pass --pull to sync from FPT Object Storage)"
fi

if [[ "$SKIP_CONVERT" == false ]]; then
  echo "==> [2/4] Packaging, converting to GGUF ($QUANTIZATION), and registering in Ollama"
  if [[ "$DRY_RUN" == false && ! -d "$CHECKPOINT_DIR" ]]; then
    echo "Error: Checkpoint directory not found: $CHECKPOINT_DIR" >&2
    echo "Export a merged Hugging Face checkpoint from GPU training (--backend unsloth) and pull it via DVC first." >&2
    exit 1
  fi
  if [[ ! -x "$DEPLOY_DIR/convert_and_quantize.sh" ]]; then
    run_cmd python3 -m scripts.deployer package \
      --checkpoint "$CHECKPOINT_DIR" \
      --output-dir "$DEPLOY_DIR" \
      --model-name "$MODEL_NAME" \
      --quantization "$QUANTIZATION"
  fi
  run_cmd env \
    CHECKPOINT_DIR="$CHECKPOINT_DIR" \
    OUTPUT_DIR="$DEPLOY_DIR" \
    MODEL_NAME="$MODEL_NAME" \
    QUANTIZATION="$QUANTIZATION" \
    LLAMA_CPP_DIR="$LLAMA_CPP_DIR" \
    bash "$DEPLOY_DIR/convert_and_quantize.sh"
else
  echo "==> [2/4] Skipping GGUF conversion (--skip-convert)"
fi

echo "==> [3/4] Benchmarking Ollama model '$MODEL_NAME' on CPU host"
if [[ "$DRY_RUN" == false && ! -f "$BENCH_INPUT" ]]; then
  echo "Error: Benchmark input file not found: $BENCH_INPUT" >&2
  exit 1
fi
run_cmd python3 -m scripts.deployer benchmark \
  --backend ollama \
  --model-name "$MODEL_NAME" \
  --input "$BENCH_INPUT" \
  --output "$BENCH_OUTPUT" \
  --limit "$BENCH_LIMIT" \
  --target-p95-ms "$TARGET_P95_MS"

if [[ "$SKIP_DEMO" == false ]]; then
  echo "==> [4/4] Running single-turn demo check"
  run_cmd python3 -m scripts.deployer demo \
    --backend ollama \
    --model-name "$MODEL_NAME" \
    --tone informal \
    --context "An: Tối nay nhóm mình ăn gì đây mọi người? | Bình: Lẩu Thái đi, lâu rồi chưa ăn." \
    --question "Mấy giờ tập trung được?"
else
  echo "==> [4/4] Skipping demo (--skip-demo)"
fi

echo ""
echo "Done. Latency report: $BENCH_OUTPUT"
