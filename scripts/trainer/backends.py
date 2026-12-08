from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import math
import platform
import random
import re
import shutil
import subprocess
import time
import warnings
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
from itertools import chain
from pathlib import Path
from typing import Any

from .models import TrainConfig, TrainMetadata

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_TIME_RE = re.compile(r"\b\d{1,2}h(?:\d{2})?\b", re.IGNORECASE)
_AMOUNT_RE = re.compile(r"\b\d+\s*(?:nghìn|ngàn|triệu|tr|k)\b", re.IGNORECASE)
_PERSON_RE = re.compile(r"\b(?:bạn|anh|chị)\s+[A-ZÀ-Ỹ][a-zà-ỹ]+\b")

TONE_INSTRUCTIONS: dict[str, str] = {
    "formal": "Trả lời lịch sự, rõ ràng, phù hợp trao đổi công việc.",
    "informal": "Trả lời tự nhiên, thân thiện như đồng nghiệp trong nhóm chat.",
    "teencode": "Trả lời ngắn gọn, tự nhiên theo phong cách chat thân mật có dùng teencode nhẹ.",
}

DEFAULT_SYSTEM_PROMPT = (
    "Bạn là thành viên trong một nhóm chat tiếng Việt. "
    "Hãy đọc ngữ cảnh và câu hỏi rồi trả lời ngắn gọn, đúng trọng tâm và tự nhiên."
)

TRAINING_PACKAGES = ("trl", "unsloth", "transformers", "peft", "torch")


def _collect_package_versions() -> dict[str, str | None]:
    """Return installed training package versions, using null for missing packages."""
    versions: dict[str, str | None] = {}
    for package in TRAINING_PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def build_system_prompt(tone: str | None = None) -> str:
    """Build the Vietnamese group-chat system prompt with optional tone guidance."""
    norm_tone = tone.strip().lower() if isinstance(tone, str) and tone.strip() else None
    if norm_tone and norm_tone in TONE_INSTRUCTIONS:
        return f"{DEFAULT_SYSTEM_PROMPT} {TONE_INSTRUCTIONS[norm_tone]}"
    return DEFAULT_SYSTEM_PROMPT


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def _extract_field(record: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = record.get(key)
        if value is not None:
            text = str(value).strip()
            if text:
                return text
    return ""


def _extract_tone(record: dict[str, Any]) -> str | None:
    raw_tone = record.get("tone")
    if raw_tone is None:
        return None
    tone = str(raw_tone).strip().lower()
    return tone or None


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON ({exc.msg})") from exc
            if not isinstance(parsed, dict):
                raise ValueError(
                    f"{path}:{lineno}: expected JSON object, got {type(parsed).__name__}"
                )
            records.append(parsed)
    return records


def format_chat_sample(record: dict[str, Any]) -> dict[str, Any]:
    """Format a Vietnamese group-chat record into ChatML messages for SFT."""
    if not isinstance(record, dict):
        raise ValueError(f"record must be a dict, got {type(record).__name__}")

    context = _extract_field(record, ("context",))
    question = _extract_field(record, ("question", "input", "prompt"))
    reply = _extract_field(record, ("reply", "output", "response"))
    tone = _extract_tone(record)

    system_content = build_system_prompt(tone)

    user_parts: list[str] = []
    if context:
        user_parts.append(f"Ngữ cảnh: {context}")
    if question:
        user_parts.append(f"Câu hỏi: {question}")
    user_content = "\n".join(user_parts) if user_parts else "Hãy phản hồi tin nhắn trong nhóm."

    return {
        "messages": [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": reply},
        ]
    }


def _normalize_reply(record: dict[str, Any]) -> str:
    reply = _extract_field(record, ("reply", "output", "response"))
    return " ".join(reply.lower().split())


def _extract_id(record: dict[str, Any]) -> str:
    raw_id = record.get("id")
    return str(raw_id).strip() if raw_id is not None else ""


def _select_replay_records(
    train_records: Sequence[dict[str, Any]],
    replay_records: Sequence[dict[str, Any]] | None,
    replay_ratio: float,
    seed: int,
    excluded_records: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    if not replay_records or replay_ratio <= 0.0:
        return []

    excluded_ids: set[str] = set()
    excluded_replies: set[str] = set()
    for rec in chain(train_records, excluded_records or ()):
        rec_id = _extract_id(rec)
        if rec_id:
            excluded_ids.add(rec_id)
        norm_reply = _normalize_reply(rec)
        if norm_reply:
            excluded_replies.add(norm_reply)

    candidates: list[dict[str, Any]] = []
    for rec in replay_records:
        rec_id = _extract_id(rec)
        if rec_id and rec_id in excluded_ids:
            continue
        norm_reply = _normalize_reply(rec)
        if norm_reply and norm_reply in excluded_replies:
            continue
        candidates.append(dict(rec))

    if not candidates:
        return []

    target_count = max(1, int(round(len(train_records) * replay_ratio)))
    target_count = min(target_count, len(candidates))

    rng = random.Random(seed)
    indices = list(range(len(candidates)))
    rng.shuffle(indices)
    selected_indices = sorted(indices[:target_count])
    return [candidates[idx] for idx in selected_indices]


class BaselineModel:
    """Lightweight, deterministic TF-IDF + tone-matched Vietnamese group-chat responder."""

    def __init__(self) -> None:
        self.entries: list[dict[str, Any]] = []
        self.idf: dict[str, float] = {}
        self.doc_norms: list[float] = []
        self.inverted_index: dict[str, list[tuple[int, float]]] = {}
        self.reply_inverted_index: dict[str, list[tuple[int, float]]] = {}
        self.replay_count: int = 0
        self.seed: int = 42

    def fit(
        self,
        train_records: Sequence[dict[str, Any]],
        replay_records: Sequence[dict[str, Any]] | None = None,
        replay_ratio: float = 0.1,
        seed: int = 42,
        excluded_records: Sequence[dict[str, Any]] | None = None,
    ) -> BaselineModel:
        if not train_records:
            raise ValueError("train_records must not be empty")

        selected_replay = _select_replay_records(
            train_records=train_records,
            replay_records=replay_records,
            replay_ratio=replay_ratio,
            seed=seed,
            excluded_records=excluded_records,
        )
        self.replay_count = len(selected_replay)
        self.seed = seed

        combined: list[dict[str, Any]] = []
        for rec in train_records:
            entry = self._normalize_entry(rec, is_replay=False)
            if entry["reply"]:
                combined.append(entry)
        for rec in selected_replay:
            entry = self._normalize_entry(rec, is_replay=True)
            if entry["reply"]:
                combined.append(entry)

        if not combined:
            raise ValueError("No training records with non-empty replies found")

        self.entries = combined
        self._build_index()
        return self

    @staticmethod
    def _normalize_entry(record: dict[str, Any], *, is_replay: bool) -> dict[str, Any]:
        return {
            "id": str(record.get("id", "")),
            "context": _extract_field(record, ("context",)),
            "question": _extract_field(record, ("question", "input", "prompt")),
            "reply": _extract_field(record, ("reply", "output", "response")),
            "tone": _extract_tone(record),
            "topic": str(record.get("topic", "")).strip() or None,
            "is_replay": is_replay,
        }

    @staticmethod
    def _query_term_counts(context: str, question: str) -> Counter[str]:
        # Weight question tokens higher than context tokens for sharper intent matching.
        counts: Counter[str] = Counter()
        for tok in _tokenize(context):
            counts[tok] += 1
        for tok in _tokenize(question):
            counts[tok] += 2
        return counts

    def _build_index(self) -> None:
        num_docs = len(self.entries)
        doc_freq: Counter[str] = Counter()
        doc_tfs: list[Counter[str]] = []
        reply_tfs: list[Counter[str]] = []

        for entry in self.entries:
            tf = self._query_term_counts(entry["context"], entry["question"])
            r_tf = Counter(_tokenize(entry["reply"]))
            doc_tfs.append(tf)
            reply_tfs.append(r_tf)
            for tok in set(tf) | set(r_tf):
                doc_freq[tok] += 1

        self.idf = {
            tok: math.log((num_docs + 1.0) / (df + 1.0)) + 1.0
            for tok, df in doc_freq.items()
        }

        inverted: dict[str, list[tuple[int, float]]] = defaultdict(list)
        reply_inverted: dict[str, list[tuple[int, float]]] = defaultdict(list)
        doc_norms: list[float] = []

        for doc_idx, (tf, r_tf) in enumerate(zip(doc_tfs, reply_tfs)):
            norm_sq = 0.0
            weights: list[tuple[str, float]] = []
            for tok, count in tf.items():
                w = (1.0 + math.log(count)) * self.idf[tok]
                weights.append((tok, w))
                norm_sq += w * w
            norm = math.sqrt(norm_sq) if norm_sq > 0.0 else 1.0
            doc_norms.append(norm)
            for tok, w in weights:
                inverted[tok].append((doc_idx, w / norm))

            r_norm_sq = 0.0
            r_weights: list[tuple[str, float]] = []
            for tok, count in r_tf.items():
                w = (1.0 + math.log(count)) * self.idf[tok]
                r_weights.append((tok, w))
                r_norm_sq += w * w
            r_norm = math.sqrt(r_norm_sq) if r_norm_sq > 0.0 else 1.0
            for tok, w in r_weights:
                reply_inverted[tok].append((doc_idx, w / r_norm))

        self.doc_norms = doc_norms
        self.inverted_index = dict(inverted)
        self.reply_inverted_index = dict(reply_inverted)

    def predict(self, context: str, question: str, tone: str | None = None) -> str:
        if not self.entries:
            raise RuntimeError("BaselineModel must be fitted or loaded before calling predict()")

        norm_tone = tone.strip().lower() if isinstance(tone, str) and tone.strip() else None
        query_tf = self._query_term_counts(context or "", question or "")

        scores: dict[int, float] = defaultdict(float)
        q_norm_sq = 0.0
        q_weights: list[tuple[str, float]] = []
        for tok, count in query_tf.items():
            idf = self.idf.get(tok)
            if idf is None:
                continue
            w = (1.0 + math.log(count)) * idf
            q_weights.append((tok, w))
            q_norm_sq += w * w

        if q_norm_sq > 0.0:
            q_norm = math.sqrt(q_norm_sq)
            for tok, w in q_weights:
                qw = w / q_norm
                for doc_idx, dw in self.inverted_index.get(tok, ()):
                    scores[doc_idx] += 0.65 * qw * dw
                for doc_idx, rw in self.reply_inverted_index.get(tok, ()):
                    scores[doc_idx] += 0.35 * qw * rw

        if scores:
            def _total_score(idx: int) -> float:
                bonus = 0.35 if norm_tone and self.entries[idx]["tone"] == norm_tone else 0.0
                return scores[idx] + bonus

            ranked = sorted(
                scores.keys(),
                key=lambda idx: (-_total_score(idx), idx),
            )
            best_score = _total_score(ranked[0])
            close_candidates = [
                idx
                for idx in ranked[:5]
                if best_score - _total_score(idx) <= 0.08
            ]
            if len(close_candidates) > 1:
                digest = hashlib.sha256(
                    f"{context}|{question}|{norm_tone or ''}".encode("utf-8")
                ).digest()
                pick = int.from_bytes(digest[:4], "big") % len(close_candidates)
                best_idx = close_candidates[pick]
            else:
                best_idx = ranked[0]
        else:
            best_idx = 0
            if norm_tone:
                for idx, entry in enumerate(self.entries):
                    if entry["tone"] == norm_tone:
                        best_idx = idx
                        break

        reply = self.entries[best_idx]["reply"]
        return self._adapt_reply(reply, context or "", question or "")

    @staticmethod
    def _adapt_reply(reply: str, context: str, question: str) -> str:
        """Align explicit time, amount, and person mentions with the query when unambiguous."""
        query_text = f"{question} {context}"
        adapted = reply
        for pattern in (_TIME_RE, _AMOUNT_RE, _PERSON_RE):
            q_matches = pattern.findall(query_text)
            r_matches = pattern.findall(adapted)
            if q_matches and r_matches and q_matches[0].lower() != r_matches[0].lower():
                adapted = pattern.sub(q_matches[0], adapted, count=1)
        return adapted

    def save(self, output_dir: str | Path) -> Path:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        model_path = out_path / "model.json"
        payload = {
            "format_version": 1,
            "model_type": "baseline_tfidf",
            "seed": self.seed,
            "replay_count": self.replay_count,
            "entries": self.entries,
        }
        with model_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        return model_path

    @classmethod
    def load(cls, checkpoint_dir: str | Path) -> BaselineModel:
        ckpt_path = Path(checkpoint_dir)
        model_path = ckpt_path / "model.json" if ckpt_path.is_dir() else ckpt_path
        if not model_path.exists():
            raise FileNotFoundError(f"Baseline checkpoint not found: {model_path}")

        with model_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)

        entries = payload.get("entries")
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"Invalid baseline model file (missing entries): {model_path}")

        model = cls()
        model.seed = int(payload.get("seed", 42))
        model.replay_count = int(payload.get("replay_count", 0))
        model.entries = entries
        model._build_index()
        return model


def _load_previous_replay_records(previous_checkpoint: str | None) -> list[dict[str, Any]]:
    if not previous_checkpoint:
        return []

    prev_path = Path(previous_checkpoint)
    if not prev_path.exists():
        raise FileNotFoundError(f"Previous checkpoint not found: {prev_path}")

    model_json = prev_path / "model.json" if prev_path.is_dir() else prev_path
    if model_json.exists() and model_json.name == "model.json":
        with model_json.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        entries = payload.get("entries", [])
        if isinstance(entries, list):
            return [dict(item) for item in entries if isinstance(item, dict)]

    replay_jsonl = prev_path / "replay_buffer.jsonl" if prev_path.is_dir() else None
    if replay_jsonl is not None and replay_jsonl.exists():
        return _load_jsonl(replay_jsonl)

    return []


def _load_dataset_version(data_dir: Path) -> str | None:
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.exists():
        return None
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    version = manifest.get("version")
    return str(version) if version is not None else None


def _get_code_version() -> str | None:
    """Short HEAD sha, suffixed with `-dirty` when tracked files have uncommitted changes.

    Only already-tracked files flip the suffix (`git status --porcelain
    --untracked-files=no`): a brand-new file that has not been `git add`ed
    does not make the version dirty.
    """

    def _git(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args], capture_output=True, text=True, check=False, timeout=5
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    version = _git("rev-parse", "--short", "HEAD")
    if not version:
        return None
    if _git("status", "--porcelain", "--untracked-files=no"):
        version = f"{version}-dirty"
    return version


def _collect_hardware_info(*, include_gpu: bool = False) -> dict[str, Any]:
    """Capture host and optional CUDA GPU/VRAM telemetry for checkpoint provenance."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cuda_available": False,
    }
    if not include_gpu or importlib.util.find_spec("torch") is None:
        return info
    try:
        import torch  # type: ignore[import-not-found]
        if not torch.cuda.is_available():
            return info
        device_idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(device_idx)
        info["cuda_available"] = True
        info["gpu_count"] = int(torch.cuda.device_count())
        info["gpu_name"] = str(props.name)
        info["vram_gb"] = round(float(props.total_memory) / (1024**3), 2)
        peak_bytes = float(torch.cuda.max_memory_allocated(device_idx))
        if peak_bytes > 0.0:
            info["peak_vram_gb"] = round(peak_bytes / (1024**3), 2)
    except Exception:
        return info
    return info


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_val_train_disjoint(
    train_records: Sequence[dict[str, Any]],
    val_records: Sequence[dict[str, Any]],
    val_path: Path,
) -> None:
    if not val_records:
        return
    train_ids = {_extract_id(r) for r in train_records if _extract_id(r)}
    val_ids = {_extract_id(r) for r in val_records if _extract_id(r)}
    overlap_ids = sorted(train_ids & val_ids)
    if overlap_ids:
        raise ValueError(
            f"Validation split ({val_path}) shares {len(overlap_ids)} ID(s) with train.jsonl "
            f"(e.g. {overlap_ids[:3]}). Refusing to train with leaking validation data."
        )
    train_prompts = {
        (_extract_field(r, ("context",)), _extract_field(r, ("question", "input", "prompt")))
        for r in train_records
    }
    val_prompts = {
        (_extract_field(r, ("context",)), _extract_field(r, ("question", "input", "prompt")))
        for r in val_records
    }
    overlap_prompts = [p for p in (train_prompts & val_prompts) if p[0] or p[1]]
    if overlap_prompts:
        raise ValueError(
            f"Validation split ({val_path}) shares {len(overlap_prompts)} (context, question) "
            "prompt(s) with train.jsonl. Refusing to train with leaking validation data."
        )


def _extract_trainer_metrics(
    train_result: Any,
    log_history: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Extract final and per-step/epoch train and validation loss from HF/TRL trainer state."""
    train_loss_history: list[dict[str, Any]] = []
    val_loss_history: list[dict[str, Any]] = []

    for entry in log_history:
        if not isinstance(entry, dict):
            continue
        if _is_finite_number(entry.get("loss")):
            row: dict[str, Any] = {"loss": round(float(entry["loss"]), 6)}
            if _is_finite_number(entry.get("epoch")):
                row["epoch"] = round(float(entry["epoch"]), 4)
            if _is_finite_number(entry.get("step")):
                row["step"] = int(entry["step"])
            train_loss_history.append(row)
        if _is_finite_number(entry.get("eval_loss")):
            row = {"eval_loss": round(float(entry["eval_loss"]), 6)}
            if _is_finite_number(entry.get("epoch")):
                row["epoch"] = round(float(entry["epoch"]), 4)
            if _is_finite_number(entry.get("step")):
                row["step"] = int(entry["step"])
            val_loss_history.append(row)

    train_loss: float | None = None
    raw_train_loss = getattr(train_result, "training_loss", None)
    if _is_finite_number(raw_train_loss):
        train_loss = float(raw_train_loss)
    elif train_loss_history:
        train_loss = float(train_loss_history[-1]["loss"])

    val_loss: float | None = (
        float(val_loss_history[-1]["eval_loss"]) if val_loss_history else None
    )
    return {
        "train_loss": train_loss,
        "train_loss_history": tuple(train_loss_history),
        "val_loss": val_loss,
        "val_loss_history": tuple(val_loss_history),
    }


def _read_adapter_lora_config(adapter_dir: Path) -> tuple[int | None, int | None]:
    """Read actual LoRA r and lora_alpha from an existing PEFT adapter_config.json."""
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.is_file():
        return None, None
    try:
        payload = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, None
    if not isinstance(payload, dict):
        return None, None
    r_val = payload.get("r")
    alpha_val = payload.get("lora_alpha")
    parsed_r = int(r_val) if isinstance(r_val, int) and not isinstance(r_val, bool) and r_val >= 1 else None
    parsed_alpha = (
        int(alpha_val)
        if isinstance(alpha_val, int) and not isinstance(alpha_val, bool) and alpha_val >= 1
        else None
    )
    return parsed_r, parsed_alpha


def _best_val_loss_and_epoch(
    val_history: Sequence[dict[str, Any]],
) -> tuple[float | None, float | None]:
    """Return ``(min_eval_loss, best_epoch)`` matching ``load_best_model_at_end=True``."""
    best_loss: float | None = None
    best_epoch: float | None = None
    for row in val_history:
        loss = row.get("eval_loss")
        epoch = row.get("epoch")
        if isinstance(loss, (int, float)) and not isinstance(loss, bool):
            loss_f = float(loss)
            if best_loss is None or loss_f < best_loss:
                best_loss = loss_f
                if isinstance(epoch, (int, float)) and not isinstance(epoch, bool):
                    best_epoch = float(epoch)
    return best_loss, best_epoch


def _best_epoch_from_val_history(val_history: Sequence[dict[str, Any]]) -> float | None:
    """Return the epoch with minimum eval_loss (matching load_best_model_at_end=True)."""
    _, best_epoch = _best_val_loss_and_epoch(val_history)
    return best_epoch


def _write_trainer_log(out_path: Path, log_history: Sequence[dict[str, Any]]) -> Path | None:
    if not log_history:
        return None
    log_path = out_path / "trainer_log.jsonl"
    with log_path.open("w", encoding="utf-8") as handle:
        for entry in log_history:
            handle.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
    return log_path


def _train_unsloth(
    config: TrainConfig,
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    replay_records: list[dict[str, Any]],
    excluded_records: Sequence[dict[str, Any]] | None = None,
) -> tuple[int, list[str], Any, Any, dict[str, Any], str]:
    has_existing_adapter = False
    actual_lora_r = config.lora_r
    actual_lora_alpha = config.effective_lora_alpha
    if config.previous_checkpoint is not None:
        prev_dir = Path(config.previous_checkpoint)
        prev_meta_path = prev_dir / "checkpoint_meta.json"
        if prev_meta_path.exists():
            with prev_meta_path.open("r", encoding="utf-8") as handle:
                prev_meta = json.load(handle)
            if isinstance(prev_meta, dict) and prev_meta.get("backend") == "baseline":
                raise ValueError(
                    "Cannot continue-train 'unsloth' backend from a 'baseline' checkpoint: "
                    f"{prev_dir}"
                )
        has_existing_adapter = (prev_dir / "adapter_config.json").exists()
        if has_existing_adapter:
            prev_r, prev_alpha = _read_adapter_lora_config(prev_dir)
            if prev_r is not None:
                actual_lora_r = prev_r
            if prev_alpha is not None:
                actual_lora_alpha = prev_alpha

    required_packages = ("unsloth", "trl", "peft", "datasets")
    missing = [pkg for pkg in required_packages if importlib.util.find_spec(pkg) is None]
    if missing:
        raise RuntimeError(
            f"Unsloth backend requires optional GPU packages ({', '.join(missing)}). "
            "Install them with: pip install -r requirements-train.txt"
        )

    from unsloth import FastLanguageModel, is_bfloat16_supported  # type: ignore[import-not-found]
    from datasets import Dataset  # type: ignore[import-not-found]
    from trl import SFTConfig, SFTTrainer  # type: ignore[import-not-found]
    trainer_import_source = SFTTrainer.__module__

    selected_replay = _select_replay_records(
        train_records=train_records,
        replay_records=replay_records,
        replay_ratio=config.replay_ratio,
        seed=config.seed,
        excluded_records=excluded_records,
    )
    effective_train = list(train_records) + selected_replay

    model_source = config.previous_checkpoint or config.base_model
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_source,
        max_seq_length=config.max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )
    if not has_existing_adapter:
        model = FastLanguageModel.get_peft_model(
            model,
            r=config.lora_r,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            lora_alpha=config.effective_lora_alpha,
            lora_dropout=0.0,
            bias="none",
            random_state=config.seed,
        )

    def _to_text(rec: dict[str, Any]) -> dict[str, str]:
        chat = format_chat_sample(rec)
        text = tokenizer.apply_chat_template(
            chat["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    train_dataset = Dataset.from_list([_to_text(rec) for rec in effective_train])
    val_ds = Dataset.from_list([_to_text(rec) for rec in val_records]) if val_records else None

    out_path = Path(config.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    use_bf16 = bool(is_bfloat16_supported())
    sft_kwargs: dict[str, Any] = {
        "output_dir": str(out_path),
        "num_train_epochs": config.epochs,
        "learning_rate": config.learning_rate,
        "max_length": config.max_seq_length,
        "dataset_text_field": "text",
        "seed": config.seed,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 4,
        "logging_steps": 1,
        "fp16": not use_bf16,
        "bf16": use_bf16,
        "save_strategy": "no",
        "report_to": "none",
    }
    if val_ds is not None:
        sft_kwargs["eval_strategy"] = "epoch"
    callbacks: list[Any] = []
    if config.early_stopping_patience is not None and val_ds is not None:
        from transformers import EarlyStoppingCallback  # type: ignore[import-not-found]

        sft_kwargs["save_strategy"] = "epoch"
        sft_kwargs["save_total_limit"] = 1
        sft_kwargs["load_best_model_at_end"] = True
        sft_kwargs["metric_for_best_model"] = "eval_loss"
        sft_kwargs["greater_is_better"] = False
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=config.early_stopping_patience))
    sft_args = SFTConfig(**sft_kwargs)
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "processing_class": tokenizer,
        "train_dataset": train_dataset,
        "args": sft_args,
    }
    if val_ds is not None:
        trainer_kwargs["eval_dataset"] = val_ds
    if callbacks:
        trainer_kwargs["callbacks"] = callbacks
    trainer = SFTTrainer(**trainer_kwargs)
    train_result = trainer.train()
    log_history = list(getattr(getattr(trainer, "state", None), "log_history", []) or [])
    train_metrics = _extract_trainer_metrics(train_result, log_history)
    train_metrics["lora_r"] = actual_lora_r
    train_metrics["lora_alpha"] = actual_lora_alpha
    if config.early_stopping_patience is not None and val_ds is not None:
        best_val, best_ep = _best_val_loss_and_epoch(train_metrics.get("val_loss_history", ()))
        if best_val is not None:
            # Saved adapter is restored to the best epoch; record best val_loss as primary
            # and keep the last epoch's eval_loss separately as final_val_loss.
            train_metrics["final_val_loss"] = train_metrics.get("val_loss")
            train_metrics["val_loss"] = best_val
            train_metrics["best_epoch"] = best_ep
    else:
        train_metrics["best_epoch"] = None
        train_metrics["final_val_loss"] = None

    model.save_pretrained(str(out_path))
    tokenizer.save_pretrained(str(out_path))

    # Remove intermediate HuggingFace checkpoint-* directories once the best adapter is saved.
    for ckpt_sub in out_path.glob("checkpoint-*"):
        if ckpt_sub.is_dir():
            shutil.rmtree(ckpt_sub, ignore_errors=True)

    _write_trainer_log(out_path, log_history)

    # Persist a compact replay buffer for future continue-training runs.
    replay_path = out_path / "replay_buffer.jsonl"
    with replay_path.open("w", encoding="utf-8") as handle:
        for rec in effective_train:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

    artifacts = sorted(p.name for p in out_path.iterdir() if p.is_file())
    return len(selected_replay), artifacts, model, tokenizer, train_metrics, trainer_import_source


def train_model(config: TrainConfig) -> TrainMetadata:
    """Train or continue-train a model checkpoint from a versioned dataset directory."""
    start_time = time.perf_counter()
    data_dir = Path(config.data_dir)
    train_path = data_dir / "train.jsonl"
    val_path = Path(config.val_path) if config.val_path is not None else (data_dir / "val.jsonl")
    test_path = data_dir / "test.jsonl"

    if not train_path.exists():
        raise FileNotFoundError(f"Training split not found: {train_path}")
    if config.val_path is not None and not val_path.exists():
        raise FileNotFoundError(f"Validation split not found: {val_path}")

    train_records = _load_jsonl(train_path)
    if not train_records:
        raise ValueError(f"Training split is empty: {train_path}")

    val_records = _load_jsonl(val_path) if val_path.exists() else []
    _check_val_train_disjoint(train_records, val_records, val_path)
    if config.early_stopping_patience is not None:
        if not val_records:
            raise ValueError(
                "early_stopping_patience requires a non-empty validation split (pass --val)."
            )
        es_min_val = max(config.min_val_samples, 200)
        if len(val_records) < es_min_val:
            raise ValueError(
                f"early_stopping_patience requires at least {es_min_val} validation samples "
                f"(got {len(val_records)} in {val_path}). Pass --val pointing to a >= 200-turn split."
            )
    if config.min_val_samples > 0 and len(val_records) < config.min_val_samples:
        msg = (
            f"Validation split ({val_path}) has only {len(val_records)} sample(s), "
            f"below min_val_samples={config.min_val_samples}. Pass --val pointing to a "
            "large validation set (e.g. versions/v1.1.0/val.jsonl) "
            "before using validation loss or early stopping."
        )
        if config.strict_val:
            raise ValueError(msg)
        if config.backend == "unsloth" or config.val_path is not None:
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
    default_val_path = data_dir / "val.jsonl"
    default_val_records = (
        _load_jsonl(default_val_path)
        if default_val_path.exists() and default_val_path.resolve() != val_path.resolve()
        else []
    )
    test_records = _load_jsonl(test_path) if test_path.exists() else []
    excluded_records = val_records + default_val_records + test_records
    recorded_val_path = str(val_path) if val_path.exists() else None
    recorded_val_sha256 = _sha256_file(val_path) if val_path.exists() else None
    dataset_version = _load_dataset_version(data_dir)
    replay_records = _load_previous_replay_records(config.previous_checkpoint)

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    unsloth_pair: tuple[Any, Any] | None = None
    trainer_import_source: str | None = None
    train_metrics: dict[str, Any] = {
        "train_loss": None,
        "train_loss_history": (),
        "val_loss": None,
        "val_loss_history": (),
    }
    if config.backend == "baseline":
        model = BaselineModel().fit(
            train_records=train_records,
            replay_records=replay_records,
            replay_ratio=config.replay_ratio,
            seed=config.seed,
            excluded_records=excluded_records,
        )
        model.save(out_dir)
        replay_used = model.replay_count
        artifacts = ["model.json", "checkpoint_meta.json"]
    elif config.backend == "unsloth":
        (
            replay_used,
            unsloth_artifacts,
            u_model,
            u_tokenizer,
            train_metrics,
            trainer_import_source,
        ) = _train_unsloth(
            config=config,
            train_records=train_records,
            val_records=val_records,
            replay_records=replay_records,
            excluded_records=excluded_records,
        )
        unsloth_pair = (u_model, u_tokenizer)
        artifacts = sorted(set(unsloth_artifacts) | {"checkpoint_meta.json"})
    else:
        raise ValueError(f"Unsupported backend: {config.backend!r}")

    created_at = datetime.now(timezone.utc).isoformat()
    code_version = _get_code_version()
    # Capture hardware / peak VRAM right after training so optional 16-bit merge does not overwrite train VRAM.
    train_hardware = _collect_hardware_info(include_gpu=(config.backend == "unsloth"))
    recorded_lora_r = int(train_metrics.get("lora_r", config.lora_r))
    recorded_lora_alpha = int(train_metrics.get("lora_alpha", config.effective_lora_alpha))

    def _build_meta(merged_dir: str | None) -> TrainMetadata:
        return TrainMetadata(
            backend=config.backend,
            # The TF-IDF baseline loads no base model; do not record the configured LLM for it.
            base_model="tfidf-char-word" if config.backend == "baseline" else config.base_model,
            data_dir=str(config.data_dir),
            output_dir=str(config.output_dir),
            dataset_version=dataset_version,
            train_samples=len(train_records),
            val_samples=len(val_records),
            replay_samples=replay_used,
            total_effective_samples=len(train_records) + replay_used,
            epochs=config.epochs,
            learning_rate=config.learning_rate,
            lora_r=recorded_lora_r,
            lora_alpha=recorded_lora_alpha,
            max_seq_length=config.max_seq_length,
            replay_ratio=config.replay_ratio,
            previous_checkpoint=config.previous_checkpoint,
            seed=config.seed,
            training_time_sec=time.perf_counter() - start_time,
            created_at=created_at,
            artifact_files=tuple(artifacts),
            code_version=code_version,
            hardware=train_hardware,
            packages=_collect_package_versions(),
            trainer_import_source=trainer_import_source,
            merged_checkpoint_dir=merged_dir,
            val_path=recorded_val_path,
            val_sha256=recorded_val_sha256,
            train_loss=train_metrics["train_loss"],
            train_loss_history=train_metrics["train_loss_history"],
            val_loss=train_metrics["val_loss"],
            val_loss_history=train_metrics["val_loss_history"],
            early_stopping_patience=config.early_stopping_patience,
            best_epoch=train_metrics.get("best_epoch"),
            final_val_loss=train_metrics.get("final_val_loss"),
        )

    def _write_meta(meta: TrainMetadata) -> None:
        payload = meta.to_dict()
        with meta_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        if config.meta_output is not None:
            extra_path = Path(config.meta_output)
            extra_path.parent.mkdir(parents=True, exist_ok=True)
            with extra_path.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.write("\n")

    # Write checkpoint_meta.json before optional merged-16bit export so an OOM/disk
    # error during merge never leaves the saved LoRA adapter without metadata.
    meta_path = out_dir / "checkpoint_meta.json"
    metadata = _build_meta(merged_dir=None)
    _write_meta(metadata)

    if config.save_merged_dir is not None and unsloth_pair is not None:
        u_model, u_tokenizer = unsloth_pair
        merged_path = Path(config.save_merged_dir)
        merged_path.mkdir(parents=True, exist_ok=True)
        u_model.save_pretrained_merged(
            str(merged_path),
            u_tokenizer,
            save_method="merged_16bit",
        )
        metadata = _build_meta(merged_dir=config.save_merged_dir)
        _write_meta(metadata)

    return metadata
