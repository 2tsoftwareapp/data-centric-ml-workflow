from __future__ import annotations

import logging
import os
from pathlib import Path

_PROJECT_MARKERS: tuple[str, ...] = ("dvc.yaml", "params.yaml")


def _is_submodule(path: Path) -> bool:
    """True for a git submodule checkout (``.git`` file pointing into ``<repo>/.git/modules/``).

    Linked worktrees also use a ``.git`` file but point into ``.git/worktrees/<name>``.
    """
    try:
        raw = (path / ".git").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return False
    parts = Path(raw.strip().removeprefix("gitdir:").strip()).parts
    if ".git" not in parts:
        return False
    tail = parts[parts.index(".git") + 1 :]
    # The second form is a submodule inside a linked worktree of the superproject.
    return tail[:1] == ("modules",) or (tail[:1] == ("worktrees",) and tail[2:3] == ("modules",))


def find_project_root(
    start: Path | None = None,
    *,
    fallback: Path | None = None,
) -> Path:
    """Resolve the active ML project root (supports installed framework dependency usage).

    Resolution order:
    1. ``DCMW_PROJECT_ROOT`` environment variable (if set).
    2. Nearest ancestor of ``start`` (default: ``Path.cwd()``) containing ``dvc.yaml``
       or ``params.yaml``. A submodule that has these markers yields to a directory
       of its enclosing repository that has them too (logged as a warning).
    3. Nearest ancestor containing a ``.git`` directory (``.git`` files are skipped).
    4. ``fallback`` (typically the framework repository root) or ``Path.cwd()``.
    """
    env_root = os.environ.get("DCMW_PROJECT_ROOT", "").strip()
    if env_root:
        return Path(env_root).resolve()

    cur = (start or Path.cwd()).resolve()
    ancestors = (cur, *cur.parents)

    marked = [c for c in ancestors if any((c / marker).exists() for marker in _PROJECT_MARKERS)]
    if marked:
        root = marked[0]
        if _is_submodule(root):
            # Never look above the repository that hosts the submodule.
            host = next((p for p in root.parents if (p / ".git").exists() and not _is_submodule(p)), None)
            if host is not None:
                root = next(
                    (c for c in marked[1:] if c.is_relative_to(host) and not _is_submodule(c)), root
                )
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
