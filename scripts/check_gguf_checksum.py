"""Verify a downloaded GGUF against its DVC pointer."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import yaml


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pointer", type=Path, help="Path to the GGUF's .dvc file")
    pointer = parser.parse_args().pointer

    try:
        (output,) = yaml.safe_load(pointer.read_text(encoding="utf-8"))["outs"]
        gguf = pointer.parent / output["path"]
        expected_md5 = output["md5"]
        digest = hashlib.md5(usedforsecurity=False)
        with gguf.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        actual_md5 = digest.hexdigest()
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as exc:
        parser.exit(1, f"Could not verify {pointer}: {exc}\n")

    if actual_md5 != expected_md5:
        parser.exit(1, f"{gguf}: expected MD5 {expected_md5}, got {actual_md5}\n")
    print(f"{gguf}: MD5 verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
