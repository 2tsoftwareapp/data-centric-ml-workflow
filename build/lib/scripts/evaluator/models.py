from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from scripts.common.params import DEFAULT_INFERENCE_SEED


if TYPE_CHECKING:
    from .judge import PairwiseTurn


def _is_valid_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


VALID_INFER_BACKENDS: tuple[str, ...] = ("checkpoint", "ollama", "llama-cli")


@dataclass(frozen=True)
class EvalConfig:
    checkpoint_dir: str
    test_path: str
    baseline_checkpoint_dir: str | None = None
    max_p95_latency_ms: float = 1500.0
    min_win_rate: float = 0.55
    min_quality_score: float = 0.65
    max_empty_rate: float = 0.01
    max_off_topic_rate: float = 0.05
    max_dup_rate: float = 0.03
    allow_unverified_test: bool = False
    infer_backend: str = "checkpoint"
    model_name: str | None = None
    gguf_path: str | None = None
    seed: int | None = DEFAULT_INFERENCE_SEED
    dataset_version: str | None = None
    versions_root: str | None = None
    judge: str | None = None
    pairwise_details: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.checkpoint_dir, str) or not self.checkpoint_dir.strip():
            raise ValueError("checkpoint_dir must be a non-empty string")
        if not isinstance(self.test_path, str) or not self.test_path.strip():
            raise ValueError("test_path must be a non-empty string")
        if self.baseline_checkpoint_dir is not None and (
            not isinstance(self.baseline_checkpoint_dir, str)
            or not self.baseline_checkpoint_dir.strip()
        ):
            raise ValueError("baseline_checkpoint_dir must be None or a non-empty string")
        if not _is_valid_number(self.max_p95_latency_ms) or self.max_p95_latency_ms <= 0.0:
            raise ValueError(
                f"max_p95_latency_ms must be > 0, got {self.max_p95_latency_ms!r}"
            )
        for field_name in (
            "min_win_rate",
            "min_quality_score",
            "max_empty_rate",
            "max_off_topic_rate",
            "max_dup_rate",
        ):
            val = getattr(self, field_name)
            if not _is_valid_number(val) or not (0.0 <= val <= 1.0):
                raise ValueError(f"{field_name} must be between 0.0 and 1.0, got {val!r}")
        if self.infer_backend not in VALID_INFER_BACKENDS:
            raise ValueError(
                f"infer_backend must be one of {VALID_INFER_BACKENDS}, got {self.infer_backend!r}"
            )
        if self.infer_backend == "ollama" and (
            not isinstance(self.model_name, str) or not self.model_name.strip()
        ):
            raise ValueError("model_name is required when infer_backend='ollama'")
        if self.infer_backend == "llama-cli" and (
            not isinstance(self.gguf_path, str) or not self.gguf_path.strip()
        ):
            raise ValueError("gguf_path is required when infer_backend='llama-cli'")
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0
        ):
            raise ValueError(f"seed must be a non-negative integer or None, got {self.seed!r}")
        if self.dataset_version is not None and (
            not isinstance(self.dataset_version, str) or not self.dataset_version.strip()
        ):
            raise ValueError("dataset_version must be None or a non-empty string")
        if self.judge is not None:
            if not isinstance(self.judge, str) or not self.judge.strip():
                raise ValueError("judge model must be non-empty")
            if self.infer_backend == "ollama" and self.model_name is not None:
                if self.judge.removesuffix(":latest") == self.model_name.removesuffix(":latest"):
                    raise ValueError("judge and candidate must use separate Ollama models")
        if (self.judge is not None or self.pairwise_details) and self.baseline_checkpoint_dir is None:
            raise ValueError("judge and pairwise details require a baseline checkpoint")
        if self.versions_root is not None and (
            not isinstance(self.versions_root, str) or not self.versions_root.strip()
        ):
            raise ValueError("versions_root must be None or a non-empty string")


@dataclass(frozen=True)
class EvalMetrics:
    num_samples: int
    mean_quality_score: float
    mean_token_f1: float
    dimension_means: dict[str, float]
    empty_rate: float
    off_topic_rate: float
    dup_rate: float
    latency_p50_ms: float
    latency_p95_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_samples": self.num_samples,
            "mean_quality_score": round(self.mean_quality_score, 4),
            "mean_token_f1": round(self.mean_token_f1, 4),
            "dimension_means": {k: round(v, 4) for k, v in self.dimension_means.items()},
            "empty_rate": round(self.empty_rate, 4),
            "off_topic_rate": round(self.off_topic_rate, 4),
            "dup_rate": round(self.dup_rate, 4),
            "latency_p50_ms": round(self.latency_p50_ms, 4),
            "latency_p95_ms": round(self.latency_p95_ms, 4),
        }


@dataclass(frozen=True)
class BridgeComparison:
    baseline_checkpoint_dir: str
    baseline_metrics: EvalMetrics
    candidate_wins: int
    baseline_wins: int
    ties: int
    candidate_win_rate: float
    baseline_win_rate: float
    tie_rate: float
    quality_delta: float
    token_f1_delta: float
    win_rate_ci95: tuple[float, float] | None = None
    quality_delta_ci95: tuple[float, float] | None = None
    token_f1_delta_ci95: tuple[float, float] | None = None
    bootstrap_resamples: int | None = None
    bootstrap_seed: int | None = None
    by_tone: dict[str, dict[str, Any]] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "baseline_checkpoint_dir": self.baseline_checkpoint_dir,
            "baseline_metrics": self.baseline_metrics.to_dict(),
            "candidate_wins": self.candidate_wins,
            "baseline_wins": self.baseline_wins,
            "ties": self.ties,
            "candidate_win_rate": round(self.candidate_win_rate, 4),
            "baseline_win_rate": round(self.baseline_win_rate, 4),
            "tie_rate": round(self.tie_rate, 4),
            "quality_delta": round(self.quality_delta, 4),
            "token_f1_delta": round(self.token_f1_delta, 4),
        }
        if self.win_rate_ci95 is not None:
            payload["win_rate_ci95"] = [round(self.win_rate_ci95[0], 4), round(self.win_rate_ci95[1], 4)]
        if self.quality_delta_ci95 is not None:
            payload["quality_delta_ci95"] = [
                round(self.quality_delta_ci95[0], 4),
                round(self.quality_delta_ci95[1], 4),
            ]
        if self.token_f1_delta_ci95 is not None:
            payload["token_f1_delta_ci95"] = [
                round(self.token_f1_delta_ci95[0], 4),
                round(self.token_f1_delta_ci95[1], 4),
            ]
        if self.bootstrap_resamples is not None:
            payload["bootstrap_resamples"] = self.bootstrap_resamples
        if self.bootstrap_seed is not None:
            payload["bootstrap_seed"] = self.bootstrap_seed
        if self.by_tone is not None:
            payload["by_tone"] = self.by_tone
        return payload


@dataclass(frozen=True)
class PromotionDecision:
    decision: str
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.decision not in ("KEEP", "DISCARD"):
            raise ValueError(f"decision must be 'KEEP' or 'DISCARD', got {self.decision!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class EvalReport:
    checkpoint_dir: str
    test_path: str
    metrics: EvalMetrics
    promotion: PromotionDecision
    bridge: BridgeComparison | None = None
    test_sha256: str = ""
    frozen_test_verified: bool | None = None
    frozen_test_source: str | None = None
    infer_backend: str = "checkpoint"
    model_name: str | None = None
    seed: int | None = None
    ollama_metadata: dict[str, str | float | int | bool | None] = field(default_factory=dict)
    pairwise_details: list[PairwiseTurn] | None = None
    judge: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "checkpoint_dir": self.checkpoint_dir,
            "test_path": self.test_path,
            "test_sha256": self.test_sha256,
            "frozen_test_verified": self.frozen_test_verified,
            "frozen_test_source": self.frozen_test_source,
            "metrics": self.metrics.to_dict(),
            "bridge": self.bridge.to_dict() if self.bridge is not None else None,
            "promotion": self.promotion.to_dict(),
        }
        if self.pairwise_details is not None:
            payload["pairwise_details"] = self.pairwise_details
        if self.judge is not None:
            payload["judge"] = self.judge
        if self.infer_backend != "checkpoint":
            payload["inference"] = {
                "backend": self.infer_backend,
                "model_name": self.model_name,
                "seed": self.seed,
                **self.ollama_metadata,
            }
        return payload
