from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from scripts.common.params import DEFAULT_INFERENCE_SEED

VALID_QUANTIZATIONS: tuple[str, ...] = ("Q4_K_M", "Q5_K_M", "Q8_0", "F16")
VALID_BACKENDS: tuple[str, ...] = ("local", "ollama", "llama-cli")
DEFAULT_TEMPERATURE = 0.4
DEFAULT_NUM_PREDICT = 128
VALID_ON_DISCARD_POLICIES: tuple[str, ...] = ("fail", "allow-baseline", "force")
BACKEND_MODEL_TYPES: dict[str, str] = {
    "local": "baseline-tfidf-lookup",
    "ollama": "gguf-ollama",
    "llama-cli": "gguf-llama-cli",
}


def _validate_non_empty_str(value: str | None, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def _validate_max_reply_chars(value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 20:
        raise ValueError(f"max_reply_chars must be an integer >= 20, got {value!r}")


def _validate_timeout_sec(value: float) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"timeout_sec must be a finite number > 0, got {value!r}")


def _validate_seed(value: int | None) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"seed must be a non-negative integer or None, got {value!r}")


def _validate_temperature(value: float) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"temperature must be a finite number >= 0, got {value!r}")


def _validate_num_predict(value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"num_predict must be an integer >= 1, got {value!r}")


@dataclass(frozen=True)
class PackageConfig:
    checkpoint_dir: str
    output_dir: str
    model_name: str = "vn-groupchat-mvp"
    quantization: str = "Q4_K_M"
    max_reply_chars: int = 300
    eval_report_path: str | None = None
    force: bool = False
    on_discard: str = "fail"

    def __post_init__(self) -> None:
        _validate_non_empty_str(self.checkpoint_dir, "checkpoint_dir")
        _validate_non_empty_str(self.output_dir, "output_dir")
        _validate_non_empty_str(self.model_name, "model_name")
        if self.quantization not in VALID_QUANTIZATIONS:
            raise ValueError(
                f"quantization must be one of {VALID_QUANTIZATIONS}, got {self.quantization!r}"
            )
        if self.on_discard not in VALID_ON_DISCARD_POLICIES:
            raise ValueError(
                f"on_discard must be one of {VALID_ON_DISCARD_POLICIES}, got {self.on_discard!r}"
            )
        _validate_max_reply_chars(self.max_reply_chars)


@dataclass(frozen=True)
class PackageArtifact:
    model_name: str
    quantization: str
    source_checkpoint: str
    output_dir: str
    modelfile_path: str
    quantize_script_path: str
    manifest_path: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "quantization": self.quantization,
            "source_checkpoint": self.source_checkpoint,
            "output_dir": self.output_dir,
            "modelfile_path": self.modelfile_path,
            "quantize_script_path": self.quantize_script_path,
            "manifest_path": self.manifest_path,
        }


@dataclass(frozen=True)
class InferenceConfig:
    backend: str = "local"
    checkpoint_dir: str | None = None
    model_name: str | None = None
    gguf_path: str | None = None
    max_reply_chars: int = 300
    timeout_sec: float = 30.0
    seed: int | None = DEFAULT_INFERENCE_SEED
    temperature: float = DEFAULT_TEMPERATURE
    num_predict: int = DEFAULT_NUM_PREDICT

    def __post_init__(self) -> None:
        if self.backend not in VALID_BACKENDS:
            raise ValueError(
                f"backend must be one of {VALID_BACKENDS}, got {self.backend!r}"
            )
        _validate_max_reply_chars(self.max_reply_chars)
        _validate_timeout_sec(self.timeout_sec)
        _validate_seed(self.seed)
        _validate_temperature(self.temperature)
        _validate_num_predict(self.num_predict)

        if self.backend == "local":
            _validate_non_empty_str(self.checkpoint_dir, "checkpoint_dir")
        elif self.backend == "ollama":
            _validate_non_empty_str(self.model_name, "model_name")
        elif self.backend == "llama-cli":
            _validate_non_empty_str(self.gguf_path, "gguf_path")


@dataclass(frozen=True)
class InferenceResult:
    reply: str
    latency_ms: float
    backend: str
    truncated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "reply": self.reply,
            "latency_ms": self.latency_ms,
            "backend": self.backend,
            "truncated": self.truncated,
        }


@dataclass(frozen=True)
class LatencyReport:
    backend: str
    model_type: str
    num_queries: int
    p50_ms: float
    p95_ms: float
    mean_ms: float
    max_ms: float
    target_p95_ms: float
    passed_gate: bool
    platform: str
    hardware: dict[str, Any] | None = None
    seed: int | None = None
    temperature: float | None = None
    num_predict: int | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "backend": self.backend,
            "model_type": self.model_type,
            "num_queries": self.num_queries,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "mean_ms": self.mean_ms,
            "max_ms": self.max_ms,
            "target_p95_ms": self.target_p95_ms,
            "passed_gate": self.passed_gate,
            "platform": self.platform,
        }
        if self.hardware is not None:
            payload["hardware"] = self.hardware
        if self.seed is not None:
            payload["seed"] = self.seed
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.num_predict is not None:
            payload["num_predict"] = self.num_predict
        return payload
