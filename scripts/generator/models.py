from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from scripts.common.text import DEFAULT_NEAR_DUP_THRESHOLD

ALLOWED_TONES: tuple[str, ...] = ("informal", "formal", "teencode")
REQUIRED_RECORD_FIELDS: tuple[str, ...] = (
    "id",
    "context",
    "question",
    "reply",
    "tone",
    "source",
)
MIN_REPLY_CHARS = 4
MAX_REPLY_CHARS = 300
MIN_CONTEXT_TURNS_LIMIT = 2
MAX_CONTEXT_TURNS_LIMIT = 5


def _is_plain_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class GeneratorConfig:
    count: int = 600
    seed: int = 42
    tones: tuple[str, ...] = ALLOWED_TONES
    min_context_turns: int = 2
    max_context_turns: int = 5
    source: str = "synthetic-template-v1"
    id_prefix: str = "gc"
    max_reply_similarity: float = DEFAULT_NEAR_DUP_THRESHOLD

    def __post_init__(self) -> None:
        if not _is_plain_int(self.count) or self.count < 1:
            raise ValueError(f"count must be an integer >= 1, got {self.count!r}")

        if not _is_plain_int(self.seed):
            raise ValueError(f"seed must be an integer, got {self.seed!r}")

        if not isinstance(self.tones, tuple) or not self.tones:
            raise ValueError("tones must be a non-empty tuple of allowed tones")

        invalid_tones = [
            tone for tone in self.tones if not isinstance(tone, str) or tone not in ALLOWED_TONES
        ]
        if invalid_tones:
            raise ValueError(
                f"Unknown tones: {invalid_tones!r}. Allowed: {ALLOWED_TONES}"
            )

        if (
            not _is_plain_int(self.min_context_turns)
            or not _is_plain_int(self.max_context_turns)
            or self.min_context_turns < MIN_CONTEXT_TURNS_LIMIT
            or self.max_context_turns > MAX_CONTEXT_TURNS_LIMIT
            or self.min_context_turns > self.max_context_turns
        ):
            raise ValueError(
                "Context turn bounds must satisfy "
                f"{MIN_CONTEXT_TURNS_LIMIT} <= min_context_turns <= max_context_turns <= "
                f"{MAX_CONTEXT_TURNS_LIMIT}, got min={self.min_context_turns!r}, "
                f"max={self.max_context_turns!r}"
            )

        if (
            isinstance(self.max_reply_similarity, bool)
            or not isinstance(self.max_reply_similarity, (int, float))
            or (
                isinstance(self.max_reply_similarity, float)
                and not math.isfinite(self.max_reply_similarity)
            )
            or not (0.0 < self.max_reply_similarity <= 1.0)
        ):
            raise ValueError(
                "max_reply_similarity must be a finite float in (0.0, 1.0], "
                f"got {self.max_reply_similarity!r}"
            )

        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError(f"source must be a non-empty string, got {self.source!r}")

        if not isinstance(self.id_prefix, str) or not self.id_prefix.strip():
            raise ValueError(f"id_prefix must be a non-empty string, got {self.id_prefix!r}")


@dataclass(frozen=True)
class GeneratedSample:
    id: str
    context: str
    question: str
    reply: str
    tone: str
    topic: str
    context_turns: int
    source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "context": self.context,
            "question": self.question,
            "reply": self.reply,
            "tone": self.tone,
            "topic": self.topic,
            "context_turns": self.context_turns,
            "source": self.source,
        }


def validate_record(record: dict[str, Any]) -> None:
    if not isinstance(record, dict):
        raise ValueError(f"Record must be a dict, got {type(record).__name__}")

    for field_name in REQUIRED_RECORD_FIELDS:
        value = record.get(field_name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"Field {field_name!r} must be a non-empty string, got {value!r}"
            )

    tone = record["tone"]
    if tone not in ALLOWED_TONES:
        raise ValueError(f"Invalid tone {tone!r}; allowed: {ALLOWED_TONES}")

    reply_len = len(record["reply"].strip())
    if not (MIN_REPLY_CHARS <= reply_len <= MAX_REPLY_CHARS):
        raise ValueError(
            f"Field 'reply' length must be between {MIN_REPLY_CHARS} and "
            f"{MAX_REPLY_CHARS} chars, got {reply_len}"
        )


@dataclass(frozen=True)
class CollectionReport:
    total: int
    valid: int
    source: str
    seed: int
    min_context_turns: int
    max_context_turns: int
    unique_replies: int
    tone_counts: dict[str, int]
    topic_counts: dict[str, int]
    context_turns_counts: dict[int, int]
    distinct_1: float = 0.0
    distinct_2: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "valid": self.valid,
            "source": self.source,
            "seed": self.seed,
            "min_context_turns": self.min_context_turns,
            "max_context_turns": self.max_context_turns,
            "unique_replies": self.unique_replies,
            "distinct_1": round(self.distinct_1, 4),
            "distinct_2": round(self.distinct_2, 4),
            "tone_counts": dict(self.tone_counts),
            "topic_counts": dict(self.topic_counts),
            "context_turns_counts": {
                str(k): v for k, v in sorted(self.context_turns_counts.items())
            },
        }
