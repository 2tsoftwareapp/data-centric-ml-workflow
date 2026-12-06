from __future__ import annotations

from pathlib import Path
from typing import Any

DEFAULT_PARAMS_PATH = Path(__file__).resolve().parents[2] / "params.yaml"


def _parse_scalar(raw: str) -> Any:
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    lower = value.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower in ("null", "none", "~"):
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Minimal stdlib fallback parser for two-level key-value params.yaml."""
    result: dict[str, Any] = {}
    current_section: dict[str, Any] | None = None
    for raw_line in text.splitlines():
        stripped = raw_line.split("#", 1)[0].rstrip()
        if not stripped.strip():
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        key, sep, rest = stripped.strip().partition(":")
        if not sep:
            raise ValueError(f"Unsupported YAML line: {raw_line!r}")
        key = key.strip()
        rest = rest.strip()
        if indent == 0:
            if rest == "":
                section: dict[str, Any] = {}
                result[key] = section
                current_section = section
            else:
                result[key] = _parse_scalar(rest)
                current_section = None
        else:
            if current_section is None:
                raise ValueError(f"Indented YAML entry without parent section: {raw_line!r}")
            current_section[key] = _parse_scalar(rest)
    return result


def load_params(path: Path | str | None = None) -> dict[str, Any]:
    """Load pipeline parameters from params.yaml."""
    params_path = Path(path) if path is not None else DEFAULT_PARAMS_PATH
    text = params_path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        return _parse_simple_yaml(text)
    loaded = yaml.safe_load(text)
    if not isinstance(loaded, dict):
        raise ValueError(f"{params_path}: expected top-level mapping, got {type(loaded).__name__}")
    return loaded
