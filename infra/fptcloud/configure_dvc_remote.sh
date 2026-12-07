#!/usr/bin/env bash
set -euo pipefail

# Configure local (git-ignored) DVC remote to use FPT Object Storage (S3-compatible).
# Writes ONLY to `.dvc/config.local`, never committed `.dvc/config`.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
# shellcheck source=infra/fptcloud/_load_env.sh
source "$SCRIPT_DIR/_load_env.sh"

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
  --env-file <path>     Load environment variables from a .env file (data-only parser)
  --persist-creds       Also store AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY in .dvc/config.local (chmod 600)
  --dry-run             Validate inputs and print commands without modifying DVC config
  -h, --help            Show this help message

Required environment variables (or in --env-file):
  FPT_S3_BUCKET         Bucket name in FPT Object Storage
  FPT_S3_ENDPOINT_URL   S3 endpoint URL (e.g. https://s3-han02.fptcloud.com)

Optional environment variables:
  FPT_S3_PREFIX         Key prefix inside the bucket (default: data-centric-ml-workflow/dvc)
  FPT_S3_REGION         Optional S3 region (empty unsets any stale local region)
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
  load_env_file "$ENV_FILE"
elif [[ -f "$SCRIPT_DIR/.env" ]]; then
  load_env_file "$SCRIPT_DIR/.env"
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

# Strip all leading and trailing slashes from prefix
while [[ "$FPT_S3_PREFIX" == /* ]]; do
  FPT_S3_PREFIX="${FPT_S3_PREFIX#/}"
done
while [[ "$FPT_S3_PREFIX" == */ ]]; do
  FPT_S3_PREFIX="${FPT_S3_PREFIX%/}"
done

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
else
  if [[ "$DRY_RUN" == true ]]; then
    echo "[dry-run] dvc remote modify --local --unset $REMOTE_NAME region"
  elif [[ -f "$REPO_ROOT/.dvc/config.local" ]] && grep -qE '^[[:space:]]*region[[:space:]]*=' "$REPO_ROOT/.dvc/config.local"; then
    dvc remote modify --local --unset "$REMOTE_NAME" region
  fi
fi

if [[ "$PERSIST_CREDS" == true ]]; then
  if [[ "$DRY_RUN" == true ]]; then
    echo "[dry-run] write access_key_id and secret_access_key from env into .dvc/config.local (chmod 600; not passed via CLI args)"
  else
    # Write credentials directly from environment into .dvc/config.local (chmod 600)
    # so secrets never appear in `ps` or `/proc/<pid>/cmdline`.
    REMOTE_NAME="$REMOTE_NAME" python3 - "$REPO_ROOT/.dvc/config.local" <<'PY'
import configparser
import os
import sys
from pathlib import Path

config_path = Path(sys.argv[1])
remote_name = os.environ["REMOTE_NAME"]
section = f'\'remote "{remote_name}"\''

config_path.parent.mkdir(parents=True, exist_ok=True)
parser = configparser.RawConfigParser()
if config_path.exists():
    parser.read(config_path, encoding="utf-8")

# Match DVC's existing section header if already present with or without quotes
target_section = None
for existing in parser.sections():
    if existing == section or existing == f'remote "{remote_name}"':
        target_section = existing
        break
if target_section is None:
    target_section = section
    parser.add_section(target_section)

parser.set(target_section, "access_key_id", os.environ["AWS_ACCESS_KEY_ID"])
parser.set(target_section, "secret_access_key", os.environ["AWS_SECRET_ACCESS_KEY"])

fd = os.open(config_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w", encoding="utf-8") as handle:
    parser.write(handle)
os.chmod(config_path, 0o600)
PY
  fi
fi

echo "Configured local DVC remote '$REMOTE_NAME':"
echo "  url         = $REMOTE_URL"
echo "  endpointurl = $FPT_S3_ENDPOINT_URL"
if [[ -n "$FPT_S3_REGION" ]]; then
  echo "  region      = $FPT_S3_REGION"
else
  echo "  region      = (unset)"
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
