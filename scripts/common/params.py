from __future__ import annotations

import importlib.resources as importlib_resources
import logging
import re
from pathlib import Path
from typing import Any

from scripts.common.paths import find_project_root

DEFAULT_PARAMS_PATH = Path(__file__).resolve().parents[2] / "params.yaml"
DEFAULT_INFERENCE_SEED = 42

_INT_RE = re.compile(r"^[+-]?(?:0|[1-9][0-9]*)$")
_FLOAT_RE = re.compile(r"^[+-]?(?:[0-9]+\.[0-9]*(?:[eE][+-]?[0-9]+)?|\.[0-9]+(?:[eE][+-]?[0-9]+)?)$")


def _strip_comment(raw_line: str) -> str:
    """Strip YAML comments starting at col 0 or preceded by whitespace outside quotes."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(raw_line):
        if escaped:
            escaped = False
            continue
        if in_double and ch == "\\":
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            continue
        if ch == "#" and not in_single and not in_double:
            if idx == 0 or raw_line[idx - 1].isspace():
                return raw_line[:idx].rstrip()
    return raw_line.rstrip()


def _parse_scalar(raw: str) -> Any:
    value = raw.strip()
    if value.startswith(("[", "{")):
        raise ValueError(f"Unsupported YAML flow collection in fallback parser: {value!r}")
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    lower = value.lower()
    if lower in ("true", "yes", "on"):
        return True
    if lower in ("false", "no", "off"):
        return False
    if lower in ("null", "~"):
        return None
    if _INT_RE.match(value):
        return int(value)
    if _FLOAT_RE.match(value):
        return float(value)
    return value


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Minimal stdlib fallback parser for two-level key-value params.yaml."""
    result: dict[str, Any] = {}
    current_section: dict[str, Any] | None = None
    section_indent: int | None = None
    for raw_line in text.splitlines():
        cleaned = _strip_comment(raw_line)
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        key, sep, rest = cleaned.strip().partition(":")
        if not sep:
            raise ValueError(f"Unsupported YAML line: {raw_line!r}")
        key = key.strip()
        rest = rest.strip()
        if indent == 0:
            if rest == "":
                section: dict[str, Any] = {}
                result[key] = section
                current_section = section
                section_indent = None
            else:
                result[key] = _parse_scalar(rest)
                current_section = None
                section_indent = None
        else:
            if current_section is None:
                raise ValueError(f"Indented YAML entry without parent section: {raw_line!r}")
            if section_indent is None:
                section_indent = indent
            elif indent != section_indent:
                raise ValueError(
                    f"Unsupported nesting depth in fallback parser (expected indent {section_indent}, got {indent}): {raw_line!r}"
                )
            if rest == "":
                raise ValueError(
                    f"Unsupported nested mapping under indented key {key!r} in fallback parser"
                )
            current_section[key] = _parse_scalar(rest)
    if not result:
        raise ValueError("Expected non-empty top-level YAML mapping")
    return result


def load_params(path: Path | str | None = None) -> dict[str, Any]:
    """Load pipeline parameters from an explicit path, project-root params.yaml, or bundled defaults."""
    source_label: str
    if path is not None:
        params_path = Path(path)
        source_label = str(params_path)
        text = params_path.read_text(encoding="utf-8")
    else:
        project_params = find_project_root(fallback=DEFAULT_PARAMS_PATH.parent) / "params.yaml"
        if project_params.is_file():
            source_label = str(project_params)
            text = project_params.read_text(encoding="utf-8")
        elif DEFAULT_PARAMS_PATH.is_file():
            source_label = str(DEFAULT_PARAMS_PATH)
            text = DEFAULT_PARAMS_PATH.read_text(encoding="utf-8")
        else:
            bundled = importlib_resources.files("scripts.common").joinpath("default_params.yaml")
            source_label = "scripts/common/default_params.yaml"
            text = bundled.read_text(encoding="utf-8")
    logging.getLogger(__name__).info("Loading params from %s", source_label)
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        return _parse_simple_yaml(text)
    loaded = yaml.safe_load(text)
    if not isinstance(loaded, dict) or not loaded:
        raise ValueError(
            f"{source_label}: expected non-empty top-level mapping, got {type(loaded).__name__}"
        )
    return loaded
