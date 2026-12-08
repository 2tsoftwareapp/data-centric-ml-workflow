from __future__ import annotations

import logging
import os
from pathlib import Path

_PROJECT_MARKERS: tuple[str, ...] = ("dvc.yaml", "params.yaml")


def _is_submodule(path: Path) -> bool:
    """True for a git submodule checkout (``.git`` file pointing into ``.git/modules/``).

    Linked worktrees also use a ``.git`` file but point into ``.git/worktrees/``.
    """
    gitfile = path / ".git"
    return gitfile.is_file() and "/modules/" in gitfile.read_text(encoding="utf-8")


def find_project_root(
    start: Path | None = None,
    *,
    fallback: Path | None = None,
) -> Path:
    """Resolve the active ML project root (supports installed framework dependency usage).

    Resolution order:
    1. ``DCMW_PROJECT_ROOT`` environment variable (if set).
    2. Nearest ancestor of ``start`` (default: ``Path.cwd()``) containing ``dvc.yaml``
       or ``params.yaml``. A submodule that has these markers yields to an enclosing
       project that has them too (logged as a warning).
    3. Nearest ancestor containing a ``.git`` directory (ignoring submodule ``.git``
       files so running inside a ``framework/`` submodule resolves the parent project).
    4. ``fallback`` (typically the framework repository root) or ``Path.cwd()``.
    """
    env_root = os.environ.get("DCMW_PROJECT_ROOT", "").strip()
    if env_root:
        return Path(env_root).resolve()

    cur = (start or Path.cwd()).resolve()
    ancestors = (cur, *cur.parents)

    marked = [c for c in ancestors if any((c / marker).exists() for marker in _PROJECT_MARKERS)]
    if marked:
        root = next((c for c in marked if not _is_submodule(c)), marked[0])
        if root != marked[0]:
            logging.getLogger(__name__).warning(
                "Using project root %s; ignoring params.yaml/dvc.yaml of submodule %s", root, marked[0]
            )
        return root

    for candidate in ancestors:
        if (candidate / ".git").is_dir():
            return candidate

    if fallback is not None:
        return fallback.resolve()
    return cur
