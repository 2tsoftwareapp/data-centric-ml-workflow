#!/usr/bin/env bash
# Data-only .env loader for infra/fptcloud scripts.
# Never executes shell code (no `source` / `eval`), and never clobbers
# non-empty environment variables with blank entries from a template file.

load_env_file() {
  local env_file="$1"
  if [[ ! -f "$env_file" ]]; then
    echo "Error: env file not found: $env_file" >&2
    return 1
  fi

  local line key val
  while IFS= read -r line || [[ -n "$line" ]]; do
    # Strip trailing CR (CRLF files)
    line="${line%$'\r'}"
    # Skip blank lines and comments
    [[ "$line" =~ ^[[:space:]]*$ ]] && continue
    [[ "$line" =~ ^[[:space:]]*# ]] && continue

    # Strip optional leading "export "
    if [[ "$line" =~ ^[[:space:]]*export[[:space:]]+(.+)$ ]]; then
      line="${BASH_REMATCH[1]}"
    fi

    # Must be KEY=VALUE
    if [[ ! "$line" =~ ^[[:space:]]*([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]]; then
      echo "Error: invalid line in env file '$env_file': $line" >&2
      return 1
    fi

    key="${BASH_REMATCH[1]}"
    val="${BASH_REMATCH[2]}"

    # Trim leading/trailing whitespace around unquoted values
    if [[ "$val" =~ ^\"(.*)\"[[:space:]]*$ ]]; then
      val="${BASH_REMATCH[1]}"
    elif [[ "$val" =~ ^\'(.*)\'[[:space:]]*$ ]]; then
      val="${BASH_REMATCH[1]}"
    else
      # Strip inline comments preceded by whitespace for unquoted values
      val="${val%%[[:space:]]#*}"
      # Trim leading/trailing whitespace
      val="${val#"${val%%[![:space:]]*}"}"
      val="${val%"${val##*[![:space:]]}"}"
    fi

    # Safely expand leading $HOME or ${HOME} without eval
    if [[ "$val" == '$HOME' || "$val" == '${HOME}' ]]; then
      val="$HOME"
    elif [[ "$val" == '$HOME/'* ]]; then
      val="${HOME}/${val#\$HOME/}"
    elif [[ "$val" == '${HOME}/'* ]]; then
      val="${HOME}/${val#\$\{HOME\}/}"
    fi

    # Preserve an already-exported non-empty value if the env file leaves it blank
    if [[ -z "$val" && -n "${!key:-}" ]]; then
      continue
    fi

    printf -v "$key" '%s' "$val"
    export "$key"
  done < "$env_file"
}
