from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

DEFAULT_WEIGHTS: dict[str, float] = {
    "relevance": 0.35,
    "completeness": 0.25,
    "uniqueness": 0.20,
    "style": 0.20,
}

DEFAULT_DIMENSION_FLOORS: dict[str, float] = {
    "relevance": 0.40,
    "completeness": 0.50,
    "uniqueness": 0.50,
    "style": 0.50,
}

KNOWN_DIMENSIONS: frozenset[str] = frozenset(DEFAULT_WEIGHTS)


def _is_valid_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _first_text(data: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = data.get(key)
        if value is not None:
            return str(value).strip()
    return ""


@dataclass(frozen=True)
class Sample:
    raw: dict[str, Any]
    context: str
    question: str
    reply: str
    tone: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Sample:
        if not isinstance(data, dict):
            raise ValueError(f"Sample data must be a dict, got {type(data).__name__}")

        context = _first_text(data, ("context",))
        question = _first_text(data, ("question", "input", "prompt"))
        reply = _first_text(data, ("reply", "output", "response"))

        raw_tone = data.get("tone")
        tone = str(raw_tone).strip() if raw_tone is not None and str(raw_tone).strip() else None

        return cls(
            raw=dict(data),
            context=context,
            question=question,
            reply=reply,
            tone=tone,
        )


@dataclass(frozen=True)
class ScorerConfig:
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    threshold: float = 0.65
    dimension_floors: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_DIMENSION_FLOORS)
    )
    min_reply_chars: int = 4
    max_reply_chars: int = 300

    def __post_init__(self) -> None:
        if not _is_valid_number(self.threshold) or not (0.0 <= self.threshold <= 1.0):
            raise ValueError(f"threshold must be between 0.0 and 1.0, got {self.threshold!r}")

        if not isinstance(self.weights, dict) or not self.weights:
            raise ValueError("weights must be a non-empty dict")

        for dim, weight in self.weights.items():
            if dim not in KNOWN_DIMENSIONS:
                raise ValueError(
                    f"Unknown dimension in weights: {dim!r}. Known: {sorted(KNOWN_DIMENSIONS)}"
                )
            if not _is_valid_number(weight) or weight <= 0.0:
                raise ValueError(f"Weight for {dim!r} must be a positive number, got {weight!r}")

        if not isinstance(self.dimension_floors, dict):
            raise ValueError("dimension_floors must be a dict")

        for dim, floor in self.dimension_floors.items():
            if dim not in KNOWN_DIMENSIONS:
                raise ValueError(
                    f"Unknown dimension in dimension_floors: {dim!r}. "
                    f"Known: {sorted(KNOWN_DIMENSIONS)}"
                )
            if not _is_valid_number(floor) or not (0.0 <= floor <= 1.0):
                raise ValueError(
                    f"Floor for {dim!r} must be between 0.0 and 1.0, got {floor!r}"
                )

        if (
            isinstance(self.min_reply_chars, bool)
            or isinstance(self.max_reply_chars, bool)
            or not isinstance(self.min_reply_chars, int)
            or not isinstance(self.max_reply_chars, int)
            or self.min_reply_chars < 0
            or self.min_reply_chars > self.max_reply_chars
        ):
            raise ValueError(
                f"Invalid reply length bounds: min_reply_chars={self.min_reply_chars!r}, "
                f"max_reply_chars={self.max_reply_chars!r}"
            )


@dataclass(frozen=True)
class DimensionResult:
    name: str
    score: float
    reason: str | None = None


@dataclass(frozen=True)
class ScoredSample:
    sample: Sample
    dimensions: dict[str, float]
    composite_score: float
    kept: bool
    reject_reasons: tuple[str, ...]

    def to_record(self) -> dict[str, Any]:
        return {
            **self.sample.raw,
            "quality_score": round(self.composite_score, 4),
            "dimension_scores": {k: round(v, 4) for k, v in self.dimensions.items()},
            "kept": self.kept,
            "reject_reasons": list(self.reject_reasons),
        }


@dataclass(frozen=True)
class QualityReport:
    total: int
    kept: int
    rejected: int
    reject_rate: float
    threshold: float
    mean_score: float
    min_score: float
    max_score: float
    dimension_means: dict[str, float]
    reject_reason_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "kept": self.kept,
            "rejected": self.rejected,
            "reject_rate": round(self.reject_rate, 4),
            "threshold": round(self.threshold, 4),
            "mean_score": round(self.mean_score, 4),
            "min_score": round(self.min_score, 4),
            "max_score": round(self.max_score, 4),
            "dimension_means": {k: round(v, 4) for k, v in self.dimension_means.items()},
            "reject_reason_counts": dict(self.reject_reason_counts),
        }
