from __future__ import annotations

import math
import os
import platform
import re
import shutil
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from scripts.trainer.backends import TONE_INSTRUCTIONS, BaselineModel, build_system_prompt

from .models import BACKEND_MODEL_TYPES, InferenceConfig, InferenceResult, LatencyReport

_WHITESPACE_RE = re.compile(r"\s+")
_MODEL_CACHE: dict[tuple[str, int], BaselineModel] = {}


def enforce_reply_constraints(reply: str, max_chars: int = 300) -> tuple[str, bool]:
    """Normalize whitespace into a single chat reply and truncate at a word boundary."""
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
        raise ValueError(f"max_chars must be a positive integer, got {max_chars!r}")

    cleaned = _WHITESPACE_RE.sub(" ", reply or "").strip()
    if len(cleaned) <= max_chars:
        return cleaned, False

    prefix = cleaned[:max_chars]
    if cleaned[max_chars] != " " and " " in prefix:
        cut = prefix.rfind(" ")
        if cut > 0:
            return prefix[:cut].rstrip(), True

    return prefix.rstrip(), True


def _load_cached_local_model(checkpoint_dir: str) -> BaselineModel:
    ckpt_path = Path(checkpoint_dir)
    model_path = ckpt_path / "model.json" if ckpt_path.is_dir() else ckpt_path
    if not model_path.exists():
        raise FileNotFoundError(f"Baseline checkpoint not found: {model_path}")

    cache_key = (str(model_path.resolve()), model_path.stat().st_mtime_ns)
    cached = _MODEL_CACHE.get(cache_key)
    if cached is not None:
        return cached

    model = BaselineModel.load(ckpt_path)
    _MODEL_CACHE[cache_key] = model
    return model


def _format_user_turn(context: str, question: str) -> str:
    parts: list[str] = []
    if context and context.strip():
        parts.append(f"Ngữ cảnh: {context.strip()}")
    if question and question.strip():
        parts.append(f"Câu hỏi: {question.strip()}")
    return "\n".join(parts) if parts else "Hãy phản hồi tin nhắn trong nhóm."


def _format_ollama_prompt(context: str, question: str, tone: str | None = None) -> str:
    """Include per-request tone guidance because Ollama Modelfile embeds a static SYSTEM prompt."""
    user_turn = _format_user_turn(context, question)
    norm_tone = tone.strip().lower() if isinstance(tone, str) and tone.strip() else None
    if norm_tone and norm_tone in TONE_INSTRUCTIONS:
        return f"Giọng điệu ({norm_tone}): {TONE_INSTRUCTIONS[norm_tone]}\n{user_turn}"
    return user_turn


def _detect_cpu_model(machine: str) -> str:
    sys_name = platform.system()
    if sys_name == "Linux":
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            try:
                for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.lower().startswith("model name"):
                        _, _, value = line.partition(":")
                        if value.strip():
                            return value.strip()
            except OSError:
                pass
    elif sys_name == "Darwin":
        sysctl = shutil.which("sysctl")
        if sysctl is not None:
            try:
                proc = subprocess.run(
                    [sysctl, "-n", "machdep.cpu.brand_string"],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=2,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    return proc.stdout.strip()
            except (OSError, subprocess.SubprocessError):
                pass
    return platform.processor() or machine


def _collect_hardware_info() -> dict[str, Any]:
    """Collect pure-stdlib host CPU/RAM/accelerator metadata for latency reports."""
    machine = platform.machine() or "unknown"
    cpu = _detect_cpu_model(machine)
    sys_name = platform.system()
    if sys_name == "Darwin" and machine == "arm64":
        available_accelerator = "apple-silicon"
    elif shutil.which("nvidia-smi") is not None:
        available_accelerator = "cuda"
    else:
        available_accelerator = "cpu"

    ram_gb: float | None = None
    if hasattr(os, "sysconf"):
        try:
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
            if page_size > 0 and phys_pages > 0:
                ram_gb = round((page_size * phys_pages) / (1024**3), 2)
        except (OSError, ValueError):
            ram_gb = None

    info: dict[str, Any] = {
        "machine": machine,
        "cpu": cpu,
        "cpu_count": os.cpu_count() or 0,
        "available_accelerator": available_accelerator,
    }
    if ram_gb is not None:
        info["ram_gb"] = ram_gb
    return info


def _run_ollama(prompt: str, model_name: str, timeout_sec: float = 30.0) -> str:
    executable = shutil.which("ollama")
    if executable is None:
        raise RuntimeError(
            "ollama executable not found on PATH; install Ollama or use backend='local'"
        )

    try:
        proc = subprocess.run(
            [executable, "run", model_name, prompt],
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"ollama run timed out after {timeout_sec}s for model '{model_name}'"
        ) from exc
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"ollama run failed (exit {proc.returncode}): {err}")
    return proc.stdout


def _run_llama_cli(
    prompt: str,
    gguf_path: str,
    *,
    system_prompt: str | None = None,
    timeout_sec: float = 30.0,
) -> str:
    executable = shutil.which("llama-cli")
    if executable is None:
        raise RuntimeError(
            "llama-cli executable not found on PATH; install llama.cpp or use backend='local'"
        )

    cmd = [executable, "-m", gguf_path]
    if system_prompt:
        cmd.extend(["-sys", system_prompt])
    cmd.extend(["-p", prompt, "-n", "128", "--single-turn", "--no-display-prompt"])

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"llama-cli timed out after {timeout_sec}s for '{gguf_path}'"
        ) from exc
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"llama-cli failed (exit {proc.returncode}): {err}")
    return proc.stdout


def run_inference(
    context: str,
    question: str,
    config: InferenceConfig,
    tone: str | None = None,
) -> InferenceResult:
    """Run single-turn Vietnamese group-chat inference and measure wall-clock latency."""
    if config.backend == "local":
        assert config.checkpoint_dir is not None
        model = _load_cached_local_model(config.checkpoint_dir)
        start = time.perf_counter()
        raw_reply = model.predict(context=context, question=question, tone=tone)
        clean_reply, truncated = enforce_reply_constraints(
            raw_reply, max_chars=config.max_reply_chars
        )
        latency_ms = round((time.perf_counter() - start) * 1000.0, 4)
    elif config.backend == "ollama":
        assert config.model_name is not None
        # Ollama Modelfile embeds the base SYSTEM prompt; prepend per-request tone guidance
        # so --tone formal|informal|teencode reaches the model without duplicating SYSTEM.
        ollama_prompt = _format_ollama_prompt(context, question, tone=tone)
        start = time.perf_counter()
        raw_reply = _run_ollama(ollama_prompt, config.model_name, timeout_sec=config.timeout_sec)
        clean_reply, truncated = enforce_reply_constraints(
            raw_reply, max_chars=config.max_reply_chars
        )
        latency_ms = round((time.perf_counter() - start) * 1000.0, 4)
    elif config.backend == "llama-cli":
        assert config.gguf_path is not None
        system_prompt = build_system_prompt(tone)
        user_turn = _format_user_turn(context, question)
        start = time.perf_counter()
        raw_reply = _run_llama_cli(
            user_turn,
            config.gguf_path,
            system_prompt=system_prompt,
            timeout_sec=config.timeout_sec,
        )
        clean_reply, truncated = enforce_reply_constraints(
            raw_reply, max_chars=config.max_reply_chars
        )
        latency_ms = round((time.perf_counter() - start) * 1000.0, 4)
    else:  # pragma: no cover - guarded by InferenceConfig
        raise ValueError(f"Unsupported backend: {config.backend!r}")

    return InferenceResult(
        reply=clean_reply,
        latency_ms=latency_ms,
        backend=config.backend,
        truncated=truncated,
    )


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    fraction = rank - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def _extract_field(record: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = record.get(key)
        if value is not None:
            text = str(value).strip()
            if text:
                return text
    return ""


def _extract_query_args(record: dict[str, Any]) -> tuple[str, str, str | None]:
    context = _extract_field(record, ("context",))
    question = _extract_field(record, ("question", "input", "prompt"))
    raw_tone = record.get("tone")
    tone = str(raw_tone).strip() if raw_tone is not None and str(raw_tone).strip() else None
    return context, question, tone


def benchmark_latency(
    queries: Sequence[dict[str, Any]],
    config: InferenceConfig,
    target_p95_ms: float = 1500.0,
) -> LatencyReport:
    """Measure end-to-end p50/p95/mean/max inference latency across a query set."""
    if not queries:
        raise ValueError("queries must be a non-empty sequence")
    if isinstance(target_p95_ms, bool) or target_p95_ms <= 0:
        raise ValueError(f"target_p95_ms must be > 0, got {target_p95_ms!r}")

    # Perform 1 warm-up query (excluded from latency stats) for every backend.
    warmup_context, warmup_question, warmup_tone = _extract_query_args(queries[0])
    run_inference(
        context=warmup_context,
        question=warmup_question,
        config=config,
        tone=warmup_tone,
    )

    latencies: list[float] = []
    for record in queries:
        context, question, tone = _extract_query_args(record)
        result = run_inference(context=context, question=question, config=config, tone=tone)
        latencies.append(result.latency_ms)

    p50_ms = round(_percentile(latencies, 50.0), 4)
    p95_ms = round(_percentile(latencies, 95.0), 4)
    mean_ms = round(sum(latencies) / len(latencies), 4)
    max_ms = round(max(latencies), 4)

    return LatencyReport(
        backend=config.backend,
        model_type=BACKEND_MODEL_TYPES[config.backend],
        num_queries=len(latencies),
        p50_ms=p50_ms,
        p95_ms=p95_ms,
        mean_ms=mean_ms,
        max_ms=max_ms,
        target_p95_ms=float(target_p95_ms),
        passed_gate=p95_ms < target_p95_ms,
        platform=platform.platform(),
        hardware=_collect_hardware_info(),
    )
