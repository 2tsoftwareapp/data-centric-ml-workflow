from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

ALLOWED_TONES: frozenset[str] = frozenset({"informal", "formal", "teencode"})


def _is_valid_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class CleanerConfig:
    near_dedup_threshold: float = 0.50
    mask_pii: bool = True
    normalize_nfc: bool = True
    allowed_tones: frozenset[str] = ALLOWED_TONES
    min_reply_chars: int = 1

    def __post_init__(self) -> None:
        if not _is_valid_number(self.near_dedup_threshold) or not (
            0.0 < self.near_dedup_threshold <= 1.0
        ):
            raise ValueError(
                "near_dedup_threshold must be in (0.0, 1.0], "
                f"got {self.near_dedup_threshold!r}"
            )

        if (
            isinstance(self.min_reply_chars, bool)
            or not isinstance(self.min_reply_chars, int)
            or self.min_reply_chars < 1
        ):
            raise ValueError(
                f"min_reply_chars must be an integer >= 1, got {self.min_reply_chars!r}"
            )

        if (
            not isinstance(self.allowed_tones, (frozenset, set))
            or not self.allowed_tones
            or any(not isinstance(t, str) or not t.strip() for t in self.allowed_tones)
        ):
            raise ValueError("allowed_tones must be a non-empty set of non-empty strings")


@dataclass(frozen=True)
class ProcessingReport:
    total_input: int
    kept: int
    dropped: int
    drop_rate: float
    dropped_reasons: dict[str, int]
    pii_masked_counts: dict[str, int]
    nfc_normalized_count: int
    exact_duplicates_removed: int
    near_duplicates_removed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_input": self.total_input,
            "kept": self.kept,
            "dropped": self.dropped,
            "drop_rate": round(self.drop_rate, 4),
            "dropped_reasons": dict(self.dropped_reasons),
            "pii_masked_counts": dict(self.pii_masked_counts),
            "nfc_normalized_count": self.nfc_normalized_count,
            "exact_duplicates_removed": self.exact_duplicates_removed,
            "near_duplicates_removed": self.near_duplicates_removed,
        }
