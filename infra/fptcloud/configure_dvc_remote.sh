#!/usr/bin/env bash
set -euo pipefail

# Configure local (git-ignored) DVC remote to use FPT Object Storage (S3-compatible).
# Writes ONLY to `.dvc/config.local` via `dvc remote modify --local`, never `.dvc/config`.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

REMOTE_NAME="localstore"
ENV_FILE=""
PERSIST_CREDS=false
DRY_RUN=false

usage() {
  cat <<'EOF'
Usage: configure_dvc_remote.sh [OPTIONS]

Configure DVC's local (git-ignored) remote for FPT Object Storage (S3-compatible).

Options:
  --remote <name>       DVC remote name to modify locally (default: localstore)
  --env-file <path>     Load environment variables from a .env file
  --persist-creds       Also store AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY in .dvc/config.local
  --dry-run             Validate inputs and print commands without modifying DVC config
  -h, --help            Show this help message

Required environment variables (or in --env-file):
  FPT_S3_BUCKET         Bucket name in FPT Object Storage
  FPT_S3_ENDPOINT_URL   S3 endpoint URL (e.g. https://s3-han02.fptcloud.com)

Optional environment variables:
  FPT_S3_PREFIX         Key prefix inside the bucket (default: data-centric-ml-workflow/dvc)
  FPT_S3_REGION         Optional S3 region
  AWS_ACCESS_KEY_ID     Required with --persist-creds (or exported in shell for dvc push/pull)
  AWS_SECRET_ACCESS_KEY Required with --persist-creds (or exported in shell for dvc push/pull)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --remote)
      [[ $# -ge 2 ]] || { echo "Error: --remote requires a value." >&2; exit 2; }
      REMOTE_NAME="$2"
      shift 2
      ;;
    --env-file)
      [[ $# -ge 2 ]] || { echo "Error: --env-file requires a path." >&2; exit 2; }
      ENV_FILE="$2"
      shift 2
      ;;
    --persist-creds)
      PERSIST_CREDS=true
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

FPT_S3_BUCKET="${FPT_S3_BUCKET:-}"
FPT_S3_PREFIX="${FPT_S3_PREFIX:-data-centric-ml-workflow/dvc}"
FPT_S3_ENDPOINT_URL="${FPT_S3_ENDPOINT_URL:-}"
FPT_S3_REGION="${FPT_S3_REGION:-}"

if [[ -z "$FPT_S3_BUCKET" ]]; then
  echo "Error: FPT_S3_BUCKET is required." >&2
  exit 1
fi
if [[ "$FPT_S3_BUCKET" == */* || "$FPT_S3_BUCKET" == *" "* ]]; then
  echo "Error: FPT_S3_BUCKET must be a bare bucket name without slashes or spaces: '$FPT_S3_BUCKET'" >&2
  exit 1
fi
if [[ -z "$FPT_S3_ENDPOINT_URL" ]]; then
  echo "Error: FPT_S3_ENDPOINT_URL is required (e.g. https://s3-han02.fptcloud.com)." >&2
  exit 1
fi
if [[ ! "$FPT_S3_ENDPOINT_URL" =~ ^https?://[^[:space:]]+$ ]]; then
  echo "Error: FPT_S3_ENDPOINT_URL must start with http:// or https://: '$FPT_S3_ENDPOINT_URL'" >&2
  exit 1
fi
if [[ ! "$REMOTE_NAME" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "Error: Invalid --remote name: '$REMOTE_NAME'" >&2
  exit 1
fi

# Strip leading/trailing slashes from prefix
FPT_S3_PREFIX="${FPT_S3_PREFIX#/}"
FPT_S3_PREFIX="${FPT_S3_PREFIX%/}"

if [[ -n "$FPT_S3_PREFIX" ]]; then
  REMOTE_URL="s3://${FPT_S3_BUCKET}/${FPT_S3_PREFIX}"
else
  REMOTE_URL="s3://${FPT_S3_BUCKET}"
fi

if [[ "$PERSIST_CREDS" == true ]]; then
  if [[ -z "${AWS_ACCESS_KEY_ID:-}" || -z "${AWS_SECRET_ACCESS_KEY:-}" ]]; then
    echo "Error: --persist-creds requires AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY." >&2
    exit 1
  fi
fi

run_cmd() {
  if [[ "$DRY_RUN" == true ]]; then
    echo "[dry-run] $*"
  else
    "$@"
  fi
}

if [[ "$DRY_RUN" == false ]] && ! command -v dvc >/dev/null 2>&1; then
  echo "Error: 'dvc' is not installed. Install with: python3 -m pip install 'dvc[s3]>=3.0,<4'" >&2
  exit 1
fi

cd "$REPO_ROOT"

run_cmd dvc remote modify --local "$REMOTE_NAME" url "$REMOTE_URL"
run_cmd dvc remote modify --local "$REMOTE_NAME" endpointurl "$FPT_S3_ENDPOINT_URL"

if [[ -n "$FPT_S3_REGION" ]]; then
  run_cmd dvc remote modify --local "$REMOTE_NAME" region "$FPT_S3_REGION"
fi

if [[ "$PERSIST_CREDS" == true ]]; then
  if [[ "$DRY_RUN" == true ]]; then
    echo "[dry-run] dvc remote modify --local $REMOTE_NAME access_key_id <redacted>"
    echo "[dry-run] dvc remote modify --local $REMOTE_NAME secret_access_key <redacted>"
  else
    dvc remote modify --local "$REMOTE_NAME" access_key_id "$AWS_ACCESS_KEY_ID"
    dvc remote modify --local "$REMOTE_NAME" secret_access_key "$AWS_SECRET_ACCESS_KEY"
  fi
fi

echo "Configured local DVC remote '$REMOTE_NAME':"
echo "  url         = $REMOTE_URL"
echo "  endpointurl = $FPT_S3_ENDPOINT_URL"
if [[ -n "$FPT_S3_REGION" ]]; then
  echo "  region      = $FPT_S3_REGION"
fi
echo ""
echo "Next steps:"
echo "  1. Export AWS_ACCESS_KEY_ID & AWS_SECRET_ACCESS_KEY (unless --persist-creds was used)"
echo "  2. Run: dvc push   # or dvc pull"
echo "  3. For GitHub Actions CI, set repository secrets:"
echo "       DVC_REMOTE_URL=$REMOTE_URL"
echo "       DVC_REMOTE_ENDPOINT_URL=$FPT_S3_ENDPOINT_URL"
echo "       AWS_ACCESS_KEY_ID=<your-access-key>"
echo "       AWS_SECRET_ACCESS_KEY=<your-secret-key>"
