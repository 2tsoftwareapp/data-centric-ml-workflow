from __future__ import annotations

import os
from pathlib import Path

_PROJECT_MARKERS: tuple[str, ...] = ("dvc.yaml", "params.yaml")


def find_project_root(
    start: Path | None = None,
    *,
    fallback: Path | None = None,
) -> Path:
    """Resolve the active ML project root (supports installed framework dependency usage).

    Resolution order:
    1. ``DCMW_PROJECT_ROOT`` environment variable (if set).
    2. Nearest ancestor of ``start`` (default: ``Path.cwd()``) containing ``dvc.yaml``
       or ``params.yaml``.
    3. Nearest ancestor containing a ``.git`` directory (ignoring submodule ``.git``
       files so running inside a ``framework/`` submodule resolves the parent project).
    4. ``fallback`` (typically the framework repository root) or ``Path.cwd()``.
    """
    env_root = os.environ.get("DCMW_PROJECT_ROOT", "").strip()
    if env_root:
        return Path(env_root).resolve()

    cur = (start or Path.cwd()).resolve()
    ancestors = (cur, *cur.parents)

    for candidate in ancestors:
        if any((candidate / marker).exists() for marker in _PROJECT_MARKERS):
            return candidate

    for candidate in ancestors:
        if (candidate / ".git").is_dir():
            return candidate

    if fallback is not None:
        return fallback.resolve()
    return cur
