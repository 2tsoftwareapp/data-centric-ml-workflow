#!/usr/bin/env bash
set -euo pipefail

# End-to-end GGUF packaging + Ollama registration + latency benchmark runner
# for an FPT Cloud CPU Instance.
#
# Writes generated GGUF, Modelfile, and benchmark reports into a dedicated
# git-ignored output directory (`infra/fptcloud/out/<version>` by default) so
# committed DVC stage outputs under `examples/vn-groupchat-mvp/deploy/` stay clean.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
# shellcheck source=infra/fptcloud/_load_env.sh
source "$SCRIPT_DIR/_load_env.sh"

ENV_FILE=""
DEPLOY_VERSION="${DEPLOY_VERSION:-v1.1.0}"
MODEL_NAME="${MODEL_NAME:-vn-groupchat-mvp}"
QUANTIZATION="${QUANTIZATION:-Q4_K_M}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-}"
DEPLOY_DIR="${DEPLOY_DIR:-}"
EVAL_REPORT="${EVAL_REPORT:-}"
ON_DISCARD="${ON_DISCARD:-fail}"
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

Pull checkpoint (optional), run promotion-gated packaging (`scripts.deployer package`),
convert & quantize to GGUF + register with Ollama, then run `scripts.deployer benchmark`
(enforcing `passed_gate == true`) and `demo` on a CPU host.

Options:
  --env-file <path>         Load environment variables from a .env file (data-only parser)
  --version <ver>           Dataset/deploy version (default: v1.1.0)
  --checkpoint <dir>        Path to merged HF checkpoint directory
                            (default: examples/vn-groupchat-mvp/models/<version>-unsloth-merged)
  --deploy-dir <dir>        Git-ignored output dir for GGUF/Modelfile/reports
                            (default: infra/fptcloud/out/<version>)
  --eval-report <path>      Evaluator report of the adapter whose merge is --checkpoint
                            (default: examples/vn-groupchat-mvp/eval/<version>-unsloth-eval.json)
  --on-discard <policy>     Policy when eval decision is DISCARD: fail|allow-baseline|force
                            (default: fail)
  --model-name <name>       Ollama model name (default: vn-groupchat-mvp)
  --quantization <quant>    GGUF quantization level (default: Q4_K_M)
  --input <jsonl>           Benchmark JSONL dataset (default: frozen test.jsonl for --version)
  --output <json>           Latency report output path
  --limit <n>               Number of benchmark queries (default: 50)
  --target-p95-ms <ms>      p95 latency gate in ms (default: 1500)
  --pull                    Run `dvc pull` before packaging
  --skip-convert            Skip package + convert_and_quantize.sh (model already in Ollama)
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
CLI_EVAL_REPORT=""
CLI_ON_DISCARD=""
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
    --eval-report)
      [[ $# -ge 2 ]] || { echo "Error: --eval-report requires a path." >&2; exit 2; }
      CLI_EVAL_REPORT="$2"
      shift 2
      ;;
    --on-discard)
      [[ $# -ge 2 ]] || { echo "Error: --on-discard requires a value." >&2; exit 2; }
      CLI_ON_DISCARD="$2"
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
  load_env_file "$ENV_FILE"
elif [[ -f "$SCRIPT_DIR/.env" ]]; then
  load_env_file "$SCRIPT_DIR/.env"
fi

DEPLOY_VERSION="${CLI_DEPLOY_VERSION:-${DEPLOY_VERSION:-v1.1.0}}"
MODEL_NAME="${CLI_MODEL_NAME:-${MODEL_NAME:-vn-groupchat-mvp}}"
QUANTIZATION="${CLI_QUANTIZATION:-${QUANTIZATION:-Q4_K_M}}"
CHECKPOINT_DIR="${CLI_CHECKPOINT_DIR:-${CHECKPOINT_DIR:-$REPO_ROOT/examples/vn-groupchat-mvp/models/${DEPLOY_VERSION}-unsloth-merged}}"
DEPLOY_DIR="${CLI_DEPLOY_DIR:-${DEPLOY_DIR:-$REPO_ROOT/infra/fptcloud/out/${DEPLOY_VERSION}}}"
EVAL_REPORT="${CLI_EVAL_REPORT:-${EVAL_REPORT:-$REPO_ROOT/examples/vn-groupchat-mvp/eval/${DEPLOY_VERSION}-unsloth-eval.json}}"
ON_DISCARD="${CLI_ON_DISCARD:-${ON_DISCARD:-fail}}"
BENCH_INPUT="${CLI_BENCH_INPUT:-${BENCH_INPUT:-$REPO_ROOT/examples/vn-groupchat-mvp/versions/${DEPLOY_VERSION}/test.jsonl}}"
BENCH_OUTPUT="${CLI_BENCH_OUTPUT:-${BENCH_OUTPUT:-${DEPLOY_DIR}/latency_report_ollama_cpu.json}}"
BENCH_LIMIT="${CLI_BENCH_LIMIT:-${BENCH_LIMIT:-50}}"
TARGET_P95_MS="${CLI_TARGET_P95_MS:-${TARGET_P95_MS:-1500}}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
LLAMA_CPP_REF="${LLAMA_CPP_REF:-b5092}"

if [[ ! "$BENCH_LIMIT" =~ ^[1-9][0-9]*$ ]]; then
  echo "Error: --limit must be a positive integer, got '$BENCH_LIMIT'." >&2
  exit 1
fi
case "$ON_DISCARD" in
  fail|allow-baseline|force) ;;
  *)
    echo "Error: --on-discard must be one of fail|allow-baseline|force, got '$ON_DISCARD'." >&2
    exit 1
    ;;
esac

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
  # The KEEP gate may come from the LoRA adapter the merged checkpoint was built
  # from (its checkpoint_meta.json records merged_checkpoint_dir), so pull both.
  PULL_TARGETS=("$CHECKPOINT_DIR")
  if [[ -f "$EVAL_REPORT" ]]; then
    EVAL_CKPT="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("checkpoint_dir") or "")' "$EVAL_REPORT")"
    if [[ -n "$EVAL_CKPT" && "$EVAL_CKPT" != "$CHECKPOINT_DIR" ]]; then
      PULL_TARGETS+=("$EVAL_CKPT")
    fi
  fi
  run_cmd dvc pull "${PULL_TARGETS[@]}"
else
  echo "==> [1/4] Skipping dvc pull (pass --pull to sync from FPT Object Storage)"
fi

if [[ "$SKIP_CONVERT" == false ]]; then
  echo "==> [2/4] Promotion-gated packaging, GGUF conversion ($QUANTIZATION), and Ollama registration"
  if [[ "$DRY_RUN" == false && ! -d "$CHECKPOINT_DIR" ]]; then
    echo "Error: Checkpoint directory not found: $CHECKPOINT_DIR" >&2
    echo "Export a merged Hugging Face checkpoint from GPU training (--backend unsloth), track it with DVC (dvc add + dvc push), and pull it first." >&2
    exit 1
  fi
  if [[ "$DRY_RUN" == false && ! -f "$EVAL_REPORT" ]]; then
    echo "Error: Eval report not found: $EVAL_REPORT" >&2
    echo "Pass --eval-report <path> pointing to the KEEP-gated evaluator report JSON." >&2
    exit 1
  fi
  run_cmd mkdir -p "$DEPLOY_DIR"
  run_cmd python3 -m scripts.deployer package \
    --checkpoint "$CHECKPOINT_DIR" \
    --output-dir "$DEPLOY_DIR" \
    --eval-report "$EVAL_REPORT" \
    --on-discard "$ON_DISCARD" \
    --model-name "$MODEL_NAME" \
    --quantization "$QUANTIZATION"
  run_cmd env \
    CHECKPOINT_DIR="$CHECKPOINT_DIR" \
    OUTPUT_DIR="$DEPLOY_DIR" \
    MODEL_NAME="$MODEL_NAME" \
    QUANTIZATION="$QUANTIZATION" \
    LLAMA_CPP_DIR="$LLAMA_CPP_DIR" \
    bash "$DEPLOY_DIR/convert_and_quantize.sh"
  if [[ "$DRY_RUN" == true ]]; then
    echo "[dry-run] write $DEPLOY_DIR/build_provenance.json (llama_cpp_ref=$LLAMA_CPP_REF)"
  else
    LLAMA_CPP_COMMIT="$(git -C "$LLAMA_CPP_DIR" rev-parse HEAD 2>/dev/null || echo unknown)"
    python3 - "$DEPLOY_DIR/build_provenance.json" "$DEPLOY_VERSION" "$MODEL_NAME" "$QUANTIZATION" "$CHECKPOINT_DIR" "$EVAL_REPORT" "$LLAMA_CPP_REF" "$LLAMA_CPP_COMMIT" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

out_path = Path(sys.argv[1])
payload = {
    "created_at": datetime.now(timezone.utc).isoformat(),
    "deploy_version": sys.argv[2],
    "model_name": sys.argv[3],
    "quantization": sys.argv[4],
    "checkpoint_dir": sys.argv[5],
    "eval_report": sys.argv[6],
    "llama_cpp_ref": sys.argv[7],
    "llama_cpp_commit": sys.argv[8],
}
out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY
  fi
else
  echo "==> [2/4] Skipping GGUF conversion (--skip-convert)"
fi

echo "==> [3/4] Benchmarking Ollama model '$MODEL_NAME' on CPU host (gate: p95 < ${TARGET_P95_MS}ms)"
if [[ "$DRY_RUN" == false && ! -f "$BENCH_INPUT" ]]; then
  echo "Error: Benchmark input file not found: $BENCH_INPUT" >&2
  exit 1
fi
run_cmd mkdir -p "$(dirname "$BENCH_OUTPUT")"
run_cmd python3 -m scripts.deployer benchmark \
  --backend ollama \
  --model-name "$MODEL_NAME" \
  --input "$BENCH_INPUT" \
  --output "$BENCH_OUTPUT" \
  --limit "$BENCH_LIMIT" \
  --target-p95-ms "$TARGET_P95_MS"

if [[ "$DRY_RUN" == true ]]; then
  echo "[dry-run] verify passed_gate == true in $BENCH_OUTPUT"
else
  python3 - "$BENCH_OUTPUT" <<'PY'
import json
import sys
from pathlib import Path

report_path = Path(sys.argv[1])
report = json.loads(report_path.read_text(encoding="utf-8"))
passed = report.get("passed_gate") is True
p95 = report.get("p95_ms")
target = report.get("target_p95_ms")
if not passed:
    print(
        f"Error: Latency gate FAILED (p95_ms={p95} >= target_p95_ms={target}, report={report_path}).",
        file=sys.stderr,
    )
    raise SystemExit(2)
print(f"Latency gate PASSED (p95_ms={p95} < target_p95_ms={target}).")
PY
fi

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
