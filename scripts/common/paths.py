from __future__ import annotations

import os
from pathlib import Path

_ROOT_MARKERS: tuple[str, ...] = ("dvc.yaml", "params.yaml", ".git")


def find_project_root(
    start: Path | None = None,
    *,
    fallback: Path | None = None,
) -> Path:
    """Resolve the active ML project root (supports installed framework dependency usage).

    Resolution order:
    1. ``DCMW_PROJECT_ROOT`` environment variable (if set).
    2. Nearest ancestor of ``start`` (default: ``Path.cwd()``) containing ``dvc.yaml``,
       ``params.yaml``, or ``.git``.
    3. ``fallback`` (typically the framework repository root) or ``Path.cwd()``.
    """
    env_root = os.environ.get("DCMW_PROJECT_ROOT", "").strip()
    if env_root:
        return Path(env_root).resolve()

    cur = (start or Path.cwd()).resolve()
    for candidate in (cur, *cur.parents):
        if any((candidate / marker).exists() for marker in _ROOT_MARKERS):
            return candidate

    if fallback is not None:
        return fallback.resolve()
    return cur
