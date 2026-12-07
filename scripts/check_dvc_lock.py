"""Fail when `dvc.lock` is stale relative to code, params, or Git-tracked data.

Reads `dvc status --json` from stdin. Outputs declared `cache: true` in
`dvc.yaml` and outputs of standalone `*.dvc` files created by `dvc add`
(model checkpoints) are exempt from `deleted` / `not in cache` because they are
intentionally absent from a clone until `dvc pull` is run.
Every other difference, including a missing Git-tracked (`cache: false`) file,
means the lock file is stale.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from scripts.common.params import load_params
from scripts.common.paths import find_project_root

_REPO_ROOT = find_project_root(fallback=Path(__file__).resolve().parents[1])
_INTERP_RE = re.compile(r"\$\{([A-Za-z0-9_.-]+)\}")
_ABSENT_STATES = frozenset({"deleted", "not in cache"})


def cached_output_paths(dvc_doc: dict[str, Any], params: dict[str, Any]) -> set[str]:
    def resolve(match: re.Match[str]) -> str:
        value: Any = params
        for part in match.group(1).split("."):
            value = value[part]
        return str(value)

    cached: set[str] = set()
    for stage in dvc_doc["stages"].values():
        for out in stage.get("outs", []):
            if isinstance(out, dict):
                (path, opts), = out.items()
                is_cached = (opts or {}).get("cache", True)
            else:
                path, is_cached = out, True
            if is_cached:
                cached.add(_INTERP_RE.sub(resolve, path))
    return cached


def standalone_output_paths(repo_root: Path, dvc_files: list[str] | None = None) -> set[str]:
    """Collect cached outputs of Git-tracked standalone `*.dvc` files (from `dvc add`)."""
    import yaml

    if dvc_files is None:
        proc = subprocess.run(
            ["git", "ls-files", "-z", "--", "*.dvc"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            print(
                f"Warning: `git ls-files` failed ({proc.stderr.strip()}); "
                "standalone .dvc outputs are not exempted.",
                file=sys.stderr,
            )
        dvc_files = [name for name in proc.stdout.split("\0") if name] if proc.returncode == 0 else []

    cached: set[str] = set()
    for name in dvc_files:
        rel = Path(name)
        dvc_file = repo_root / rel
        if rel.parts[0] == ".dvc" or not dvc_file.is_file():
            continue
        doc = yaml.safe_load(dvc_file.read_text(encoding="utf-8")) or {}
        for out in doc.get("outs", []):
            if isinstance(out, dict) and out.get("cache", True) and out.get("path"):
                cached.add((rel.parent / out["path"]).as_posix())
    return cached


def find_stale(status: dict[str, Any], cached_paths: set[str]) -> list[str]:
    stale: list[str] = []
    for stage, entries in status.items():
        for entry in entries:
            if not isinstance(entry, dict):
                stale.append(f"{stage}: {entry}")
                continue
            for kind, changes in entry.items():
                if not isinstance(changes, dict):
                    stale.append(f"{stage}: {kind}")
                    continue
                for path, state in changes.items():
                    if isinstance(state, dict):
                        for param_key, param_state in state.items():
                            stale.append(f"{stage}: {kind} {path}:{param_key} ({param_state})")
                        continue
                    if isinstance(state, str) and state in _ABSENT_STATES and path in cached_paths:
                        continue
                    stale.append(f"{stage}: {kind} {path} ({state})")
    return stale


def main() -> int:
    import yaml

    try:
        status = json.load(sys.stdin)
    except json.JSONDecodeError as exc:
        print(f"Error: expected `dvc status --json` on stdin ({exc})", file=sys.stderr)
        return 1
    project_root = find_project_root(fallback=_REPO_ROOT)
    dvc_yaml_path = project_root / "dvc.yaml"
    if not dvc_yaml_path.is_file():
        print(
            f"Error: dvc.yaml not found at {dvc_yaml_path}. "
            "Run from a DVC project root or set DCMW_PROJECT_ROOT.",
            file=sys.stderr,
        )
        return 1
    dvc_doc = yaml.safe_load(dvc_yaml_path.read_text(encoding="utf-8"))
    cached_paths = cached_output_paths(dvc_doc, load_params()) | standalone_output_paths(project_root)
    stale = find_stale(status, cached_paths)
    if stale:
        print("dvc.lock is stale; run `dvc repro` and commit dvc.lock:", file=sys.stderr)
        for line in stale:
            print(f"  - {line}", file=sys.stderr)
        return 1
    print("dvc.lock is up to date.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
