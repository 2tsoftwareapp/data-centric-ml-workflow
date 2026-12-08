from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

VALID_BACKENDS: frozenset[str] = frozenset({"baseline", "unsloth"})


def _is_valid_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_valid_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class TrainConfig:
    data_dir: str
    output_dir: str
    backend: str = "baseline"
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    epochs: int = 3
    learning_rate: float = 2e-4
    lora_r: int = 16
    lora_alpha: int | None = None
    max_seq_length: int = 512
    replay_ratio: float = 0.1
    previous_checkpoint: str | None = None
    seed: int = 42
    save_merged_dir: str | None = None
    meta_output: str | None = None
    val_path: str | None = None
    min_val_samples: int = 50
    strict_val: bool = False
    early_stopping_patience: int | None = None

    @property
    def effective_lora_alpha(self) -> int:
        return self.lora_alpha if self.lora_alpha is not None else self.lora_r

    def __post_init__(self) -> None:
        if not isinstance(self.data_dir, str) or not self.data_dir.strip():
            raise ValueError("data_dir must be a non-empty string")
        if not isinstance(self.output_dir, str) or not self.output_dir.strip():
            raise ValueError("output_dir must be a non-empty string")
        if self.backend not in VALID_BACKENDS:
            raise ValueError(
                f"backend must be one of {sorted(VALID_BACKENDS)}, got {self.backend!r}"
            )
        if not isinstance(self.base_model, str) or not self.base_model.strip():
            raise ValueError("base_model must be a non-empty string")
        if not _is_valid_int(self.epochs) or self.epochs < 1:
            raise ValueError(f"epochs must be an integer >= 1, got {self.epochs!r}")
        if not _is_valid_number(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate!r}")
        if not _is_valid_int(self.lora_r) or self.lora_r < 1:
            raise ValueError(f"lora_r must be an integer >= 1, got {self.lora_r!r}")
        if self.lora_alpha is not None and (not _is_valid_int(self.lora_alpha) or self.lora_alpha < 1):
            raise ValueError(f"lora_alpha must be None or an integer >= 1, got {self.lora_alpha!r}")
        if self.meta_output is not None and (
            not isinstance(self.meta_output, str) or not self.meta_output.strip()
        ):
            raise ValueError("meta_output must be None or a non-empty string")
        if not _is_valid_int(self.max_seq_length) or self.max_seq_length < 64:
            raise ValueError(
                f"max_seq_length must be an integer >= 64, got {self.max_seq_length!r}"
            )
        if not _is_valid_number(self.replay_ratio) or self.replay_ratio < 0.0:
            raise ValueError(
                f"replay_ratio must be a finite number >= 0.0, got {self.replay_ratio!r}"
            )
        if self.previous_checkpoint is not None and (
            not isinstance(self.previous_checkpoint, str) or not self.previous_checkpoint.strip()
        ):
            raise ValueError("previous_checkpoint must be None or a non-empty string")
        if not _is_valid_int(self.seed):
            raise ValueError(f"seed must be an integer, got {self.seed!r}")
        if self.val_path is not None and (
            not isinstance(self.val_path, str) or not self.val_path.strip()
        ):
            raise ValueError("val_path must be None or a non-empty string")
        if not _is_valid_int(self.min_val_samples) or self.min_val_samples < 0:
            raise ValueError(
                f"min_val_samples must be an integer >= 0, got {self.min_val_samples!r}"
            )
        if not isinstance(self.strict_val, bool):
            raise ValueError(f"strict_val must be a bool, got {self.strict_val!r}")
        if self.early_stopping_patience is not None:
            if not _is_valid_int(self.early_stopping_patience) or self.early_stopping_patience < 1:
                raise ValueError(
                    "early_stopping_patience must be None or an integer >= 1, "
                    f"got {self.early_stopping_patience!r}"
                )
            if self.backend != "unsloth":
                raise ValueError(
                    "early_stopping_patience is only supported with backend='unsloth'"
                )
        if self.save_merged_dir is not None:
            if not isinstance(self.save_merged_dir, str) or not self.save_merged_dir.strip():
                raise ValueError("save_merged_dir must be None or a non-empty string")
            if self.backend != "unsloth":
                raise ValueError(
                    "save_merged_dir is only supported with backend='unsloth'"
                )
            resolved_out = Path(self.output_dir).resolve()
            resolved_merged = Path(self.save_merged_dir).resolve()
            if (
                resolved_merged == resolved_out
                or resolved_out in resolved_merged.parents
                or resolved_merged in resolved_out.parents
            ):
                raise ValueError(
                    "save_merged_dir must be distinct from and non-overlapping with output_dir "
                    "to preserve the LoRA adapter"
                )


@dataclass(frozen=True)
class TrainMetadata:
    backend: str
    base_model: str
    data_dir: str
    output_dir: str
    dataset_version: str | None
    train_samples: int
    val_samples: int
    replay_samples: int
    total_effective_samples: int
    epochs: int
    learning_rate: float
    lora_r: int
    max_seq_length: int
    replay_ratio: float
    previous_checkpoint: str | None
    seed: int
    training_time_sec: float
    created_at: str
    artifact_files: tuple[str, ...]
    code_version: str | None = None
    hardware: dict[str, Any] | None = None
    packages: dict[str, str | None] | None = None
    trainer_import_source: str | None = None
    merged_checkpoint_dir: str | None = None
    lora_alpha: int | None = None
    val_path: str | None = None
    val_sha256: str | None = None
    train_loss: float | None = None
    train_loss_history: tuple[dict[str, Any], ...] = ()
    val_loss: float | None = None
    val_loss_history: tuple[dict[str, Any], ...] = ()
    early_stopping_patience: int | None = None
    best_epoch: float | None = None
    final_val_loss: float | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "backend": self.backend,
            "base_model": self.base_model,
            "data_dir": self.data_dir,
            "output_dir": self.output_dir,
            "dataset_version": self.dataset_version,
            "code_version": self.code_version,
            "train_samples": self.train_samples,
            "val_samples": self.val_samples,
            "replay_samples": self.replay_samples,
            "total_effective_samples": self.total_effective_samples,
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha if self.lora_alpha is not None else self.lora_r,
            "max_seq_length": self.max_seq_length,
            "replay_ratio": self.replay_ratio,
            "previous_checkpoint": self.previous_checkpoint,
            "seed": self.seed,
            "training_time_sec": round(self.training_time_sec, 4),
            "train_loss": round(self.train_loss, 6) if self.train_loss is not None else None,
            "train_loss_history": list(self.train_loss_history),
            "val_loss": round(self.val_loss, 6) if self.val_loss is not None else None,
            "val_loss_history": list(self.val_loss_history),
            "created_at": self.created_at,
            "artifact_files": list(self.artifact_files),
            "packages": self.packages,
            "trainer_import_source": self.trainer_import_source,
        }
        if self.val_path is not None:
            payload["val_path"] = self.val_path
        if self.val_sha256 is not None:
            payload["val_sha256"] = self.val_sha256
        if self.hardware is not None:
            payload["hardware"] = self.hardware
        if self.merged_checkpoint_dir is not None:
            payload["merged_checkpoint_dir"] = self.merged_checkpoint_dir
        if self.early_stopping_patience is not None:
            payload["early_stopping_patience"] = self.early_stopping_patience
        if self.best_epoch is not None:
            payload["best_epoch"] = round(self.best_epoch, 4)
        if self.final_val_loss is not None:
            payload["final_val_loss"] = round(self.final_val_loss, 6)
        return payload
