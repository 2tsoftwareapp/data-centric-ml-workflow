from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


@pytest.mark.parametrize("case", ["match", "mismatch", "missing", "empty_pointer"])
def test_verify_downloaded_gguf(tmp_path: Path, case: str) -> None:
    gguf = tmp_path / "model.gguf"
    pointer = gguf.with_suffix(".gguf.dvc")
    expected = hashlib.md5(b"published weights", usedforsecurity=False).hexdigest()
    outs = [] if case == "empty_pointer" else [{"path": gguf.name, "md5": expected}]
    pointer.write_text(yaml.safe_dump({"outs": outs}), encoding="utf-8")
    if case in {"match", "mismatch"}:
        gguf.write_bytes(b"published weights" if case == "match" else b"different weights")

    result = subprocess.run(
        [sys.executable, "-m", "scripts.check_gguf_checksum", str(pointer)],
        capture_output=True,
        text=True,
    )
    if case == "match":
        assert result.returncode == 0
        assert "MD5 verified" in result.stdout
    else:
        assert result.returncode == 1
        assert "Traceback" not in result.stderr
