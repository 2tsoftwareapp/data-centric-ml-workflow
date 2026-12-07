from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

SEMVER_PATTERN = re.compile(r"^\d+\.\d+\.\d+$")


def _is_valid_positive_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0.0
    )


def _is_plain_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class SplitConfig:
    version: str
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42
    stratify_by: str = "tone"

    def __post_init__(self) -> None:
        if not isinstance(self.version, str) or not SEMVER_PATTERN.match(self.version):
            raise ValueError(
                f"version must match SemVer 'MAJOR.MINOR.PATCH' without leading 'v', "
                f"got {self.version!r}"
            )

        for name, ratio in (
            ("train_ratio", self.train_ratio),
            ("val_ratio", self.val_ratio),
            ("test_ratio", self.test_ratio),
        ):
            if not _is_valid_positive_number(ratio):
                raise ValueError(f"{name} must be a positive finite number, got {ratio!r}")

        ratio_sum = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(ratio_sum - 1.0) > 1e-6:
            raise ValueError(
                f"train_ratio + val_ratio + test_ratio must equal 1.0 (within 1e-6), "
                f"got {ratio_sum:.8f}"
            )

        if not _is_plain_int(self.seed):
            raise ValueError(f"seed must be a plain int, got {self.seed!r}")

        if not isinstance(self.stratify_by, str) or not self.stratify_by.strip():
            raise ValueError(f"stratify_by must be a non-empty string, got {self.stratify_by!r}")


@dataclass(frozen=True)
class SplitResult:
    train: list[dict[str, Any]]
    val: list[dict[str, Any]]
    test: list[dict[str, Any]]
    frozen_test_preserved: bool


@dataclass(frozen=True)
class VersionManifest:
    version: str
    source_path: str
    source_sha256: str
    seed: int
    stratify_by: str
    frozen_test_preserved: bool
    counts: dict[str, int]
    split_sha256: dict[str, str]
    tone_distribution: dict[str, dict[str, int]]
    note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
            "seed": self.seed,
            "stratify_by": self.stratify_by,
            "frozen_test_preserved": self.frozen_test_preserved,
            "counts": dict(self.counts),
            "split_sha256": dict(self.split_sha256),
            "tone_distribution": {
                split_name: dict(dist)
                for split_name, dist in self.tone_distribution.items()
            },
            "note": self.note,
        }
