#!/usr/bin/env bash
# Data-only .env loader for infra/fptcloud scripts.
# Never executes shell code (no `source` / `eval`), never prints raw line
# contents on parse error, and never clobbers non-empty exported variables
# with blank entries from a template file.

load_env_file() {
  local __fpt_env_file="$1"
  if [[ ! -f "$__fpt_env_file" ]]; then
    echo "Error: env file not found: $__fpt_env_file" >&2
    return 1
  fi

  local __fpt_env_line __fpt_env_key __fpt_env_val __fpt_env_quote
  local __fpt_env_lineno=0
  while IFS= read -r __fpt_env_line || [[ -n "$__fpt_env_line" ]]; do
    __fpt_env_lineno=$((__fpt_env_lineno + 1))
    # Strip trailing CR (CRLF files)
    __fpt_env_line="${__fpt_env_line%$'\r'}"
    # Skip blank lines and comments
    [[ "$__fpt_env_line" =~ ^[[:space:]]*$ ]] && continue
    [[ "$__fpt_env_line" =~ ^[[:space:]]*# ]] && continue

    # Strip optional leading "export "
    if [[ "$__fpt_env_line" =~ ^[[:space:]]*export[[:space:]]+(.+)$ ]]; then
      __fpt_env_line="${BASH_REMATCH[1]}"
    fi

    # Must be KEY=VALUE
    if [[ ! "$__fpt_env_line" =~ ^[[:space:]]*([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]]; then
      echo "Error: invalid line in env file '$__fpt_env_file' at line $__fpt_env_lineno" >&2
      return 1
    fi

    __fpt_env_key="${BASH_REMATCH[1]}"
    __fpt_env_val="${BASH_REMATCH[2]}"
    __fpt_env_quote="none"

    # Trim leading whitespace before checking quote style
    __fpt_env_val="${__fpt_env_val#"${__fpt_env_val%%[![:space:]]*}"}"

    if [[ "$__fpt_env_val" =~ ^\"([^\"]*)\"([[:space:]]*(#.*)?)?$ ]]; then
      __fpt_env_val="${BASH_REMATCH[1]}"
      __fpt_env_quote="double"
    elif [[ "$__fpt_env_val" =~ ^\'([^\']*)\'([[:space:]]*(#.*)?)?$ ]]; then
      __fpt_env_val="${BASH_REMATCH[1]}"
      __fpt_env_quote="single"
    else
      # Strip inline comments preceded by whitespace for unquoted values
      __fpt_env_val="${__fpt_env_val%%[[:space:]]#*}"
      # Trim trailing whitespace
      __fpt_env_val="${__fpt_env_val%"${__fpt_env_val##*[![:space:]]}"}"
    fi

    # Safely expand leading $HOME or ${HOME} only for unquoted values
    # The single-quoted patterns match the literal text `$HOME` on purpose.
    # shellcheck disable=SC2016
    if [[ "$__fpt_env_quote" == "none" ]]; then
      if [[ "$__fpt_env_val" == '$HOME' || "$__fpt_env_val" == '${HOME}' ]]; then
        __fpt_env_val="$HOME"
      elif [[ "$__fpt_env_val" == '$HOME/'* ]]; then
        __fpt_env_val="${HOME}/${__fpt_env_val#\$HOME/}"
      elif [[ "$__fpt_env_val" == '${HOME}/'* ]]; then
        __fpt_env_val="${HOME}/${__fpt_env_val#\$\{HOME\}/}"
      fi
    fi

    # Preserve an already-exported non-empty value if the env file leaves it blank
    if [[ -z "$__fpt_env_val" && -n "${!__fpt_env_key:-}" ]]; then
      continue
    fi

    printf -v "$__fpt_env_key" '%s' "$__fpt_env_val"
    # Exporting the variable *named by* the key is intended.
    # shellcheck disable=SC2163
    export "$__fpt_env_key"
  done < "$__fpt_env_file"
}
