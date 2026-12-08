from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=False)


@pytest.mark.skipif(not (ROOT / ".git").exists(), reason="not a git checkout")
def test_local_audit_is_ignored_and_untracked() -> None:
    assert _git("check-ignore", "-q", ".local-audit/x.jsonl").returncode == 0
    tracked = _git("ls-files", "--", ".local-audit", "*/.local-audit/*")
    assert tracked.returncode == 0, tracked.stderr
    assert tracked.stdout == "", "blind audit files must never be committed"
