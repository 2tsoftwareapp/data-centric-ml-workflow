"""Fail when `dvc.lock` is stale relative to code, params, or Git-tracked data.

Reads `dvc status --json` from stdin. Entries reported as `deleted` are ignored
because DVC-cached outputs (model checkpoints) are intentionally absent from a
clone until `dvc pull` is run; every other difference means the lock file is stale.
"""

from __future__ import annotations

import json
import sys
from typing import Any


def find_stale(status: dict[str, Any]) -> list[str]:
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
                    if state != "deleted":
                        stale.append(f"{stage}: {kind} {path} ({state})")
    return stale


def main() -> int:
    try:
        status = json.load(sys.stdin)
    except json.JSONDecodeError as exc:
        print(f"Error: expected `dvc status --json` on stdin ({exc})", file=sys.stderr)
        return 1
    stale = find_stale(status)
    if stale:
        print("dvc.lock is stale; run `dvc repro` and commit dvc.lock:", file=sys.stderr)
        for line in stale:
            print(f"  - {line}", file=sys.stderr)
        return 1
    print("dvc.lock is up to date.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
