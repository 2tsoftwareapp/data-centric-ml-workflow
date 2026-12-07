from __future__ import annotations

import ipaddress
import json
import math
import os
import platform
import re
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from scripts.trainer.backends import BaselineModel, build_system_prompt

from .models import BACKEND_MODEL_TYPES, InferenceConfig, InferenceResult, LatencyReport

_WHITESPACE_RE = re.compile(r"\s+")
_LLAMA_EOT_RE = re.compile(r"\s*\[end of text\]\s*$")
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


def build_chat_messages(context: str, question: str, tone: str | None = None) -> list[dict[str, str]]:
    """Build the same system/user messages the SFT trainer uses (`format_chat_record`)."""
    return [
        {"role": "system", "content": build_system_prompt(tone)},
        {"role": "user", "content": _format_user_turn(context, question)},
    ]


def _nvidia_gpu_info() -> dict[str, Any]:
    """Best-effort GPU name / VRAM from nvidia-smi (no Python CUDA bindings required)."""
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return {}
    try:
        proc = subprocess.run(
            [
                executable,
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    if proc.returncode != 0:
        return {}
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        return {}
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    index = 0
    if visible and visible not in {"-1", "none"}:
        first = visible.split(",")[0].strip()
        if first.isdigit() and int(first) < len(lines):
            index = int(first)
    name, _, memory = lines[index].partition(",")
    info: dict[str, Any] = {
        "gpu_name": name.strip() or "unknown",
        "gpu_count": len(lines),
    }
    try:
        # nvidia-smi `memory.total` with `nounits` is MiB.
        info["vram_gb"] = round(float(memory.strip()) / 1024.0, 2)
    except ValueError:
        pass
    return info


def _linux_cpu_model() -> str | None:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            for line in handle:
                key, _, value = line.partition(":")
                if key.strip() == "model name" and value.strip():
                    return value.strip()
    except OSError:
        return None
    return None


def _collect_hardware_info() -> dict[str, Any]:
    """Collect pure-stdlib host CPU/RAM/accelerator metadata for latency reports."""
    machine = platform.machine() or "unknown"
    cpu = _linux_cpu_model() or platform.processor() or machine
    sys_name = platform.system()
    if sys_name == "Darwin" and machine == "arm64":
        accelerator = "apple-silicon"
    elif shutil.which("nvidia-smi") is not None:
        accelerator = "cuda"
    else:
        accelerator = "cpu"
    gpu_info = _nvidia_gpu_info() if accelerator == "cuda" else {}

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
        "accelerator": accelerator,
    }
    if ram_gb is not None:
        info["ram_gb"] = ram_gb
    info.update(gpu_info)
    return info


def _ollama_host() -> str:
    host = os.environ.get("OLLAMA_HOST", "").strip() or "127.0.0.1:11434"
    if not host.startswith(("http://", "https://")):
        host = f"http://{host}"
    return host.rstrip("/")


def _http_open(request: urllib.request.Request, timeout: float):
    """Open an HTTP request, bypassing HTTP(S)_PROXY for loopback Ollama hosts."""
    host = urllib.parse.urlparse(request.full_url).hostname
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host in {"localhost", "localhost."}
    if loopback:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(request, timeout=timeout)
    return urllib.request.urlopen(request, timeout=timeout)


def _ollama_metadata_request(
    endpoint: str, timeout_sec: float, *, model_name: str | None = None
) -> dict[str, Any]:
    payload = json.dumps({"model": model_name}).encode("utf-8") if model_name is not None else None
    request = urllib.request.Request(
        _ollama_host() + endpoint,
        data=payload,
        headers={"Content-Type": "application/json"} if payload is not None else {},
    )
    try:
        with _http_open(request, timeout=timeout_sec) as response:
            body = json.load(response)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Could not read Ollama metadata from {endpoint}: {exc}") from exc
    if not isinstance(body, dict):
        raise RuntimeError(f"Ollama {endpoint} did not return a JSON object")
    return body


def ollama_model_metadata(model_name: str, timeout_sec: float) -> dict[str, str]:
    """Identify an Ollama model manifest and server."""
    version = _ollama_metadata_request("/api/version", timeout_sec).get("version")
    if not isinstance(version, str) or not version:
        raise RuntimeError("Ollama /api/version did not report a version")
    models = _ollama_metadata_request("/api/tags", timeout_sec).get("models", [])
    name = model_name if ":" in model_name.rsplit("/", 1)[-1] else f"{model_name}:latest"
    for model in models:
        digest = model.get("digest")
        if model.get("name") == name and isinstance(digest, str) and digest:
            return {"ollama_version": version, "ollama_manifest_digest": digest}
    raise RuntimeError(f"Ollama /api/tags did not report a digest for '{name}'")


def ollama_model_blob_sha256(model_name: str, timeout_sec: float) -> str | None:
    modelfile = _ollama_metadata_request("/api/show", timeout_sec, model_name=model_name).get("modelfile")
    if not isinstance(modelfile, str):
        return None
    match = re.search(r"^FROM (?:.*[/\\])?sha256-([a-fA-F0-9]{64})[ \t]*$", modelfile, re.MULTILINE)
    return match[1].lower() if match else None


def _run_ollama(
    messages: list[dict[str, str]],
    model_name: str,
    timeout_sec: float = 30.0,
    *,
    seed: int | None = None,
    temperature: float = 0.4,
    num_predict: int = 128,
) -> str:
    """Call Ollama's /api/chat so the per-request system prompt (tone) matches training."""
    url = f"{_ollama_host()}/api/chat"
    options: dict[str, Any] = {"temperature": temperature, "num_predict": num_predict}
    if seed is not None:
        options["seed"] = seed
    payload = json.dumps(
        {"model": model_name, "messages": messages, "stream": False, "options": options},
        ensure_ascii=False,
    ).encode("utf-8")
    request = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with _http_open(request, timeout=timeout_sec) as response:
            raw = response.read().decode("utf-8")
        try:
            body = json.loads(raw)
        except (json.JSONDecodeError, ValueError) as exc:
            snippet = raw[:200].replace("\n", " ")
            raise RuntimeError(f"ollama /api/chat returned non-JSON: {snippet!r}") from exc
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ollama /api/chat failed (HTTP {exc.code}): {detail}") from exc
    except (TimeoutError, socket.timeout) as exc:
        raise RuntimeError(
            f"ollama request timed out after {timeout_sec}s for model '{model_name}'"
        ) from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            raise RuntimeError(
                f"ollama request timed out after {timeout_sec}s for model '{model_name}'"
            ) from exc
        raise RuntimeError(
            f"ollama server not reachable at {url} ({exc.reason}); start it with `ollama serve` "
            "or set OLLAMA_HOST, or use backend='local'"
        ) from exc
    message = body.get("message") if isinstance(body, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        raise RuntimeError(f"ollama /api/chat returned no message content: {body!r}")
    return content


def _run_llama_cli(
    prompt: str,
    gguf_path: str,
    *,
    system_prompt: str | None = None,
    timeout_sec: float = 30.0,
    seed: int | None = None,
    temperature: float = 0.4,
    num_predict: int = 128,
) -> str:
    executable = shutil.which("llama-cli")
    if executable is None:
        raise RuntimeError(
            "llama-cli executable not found on PATH; install llama.cpp or use backend='local'"
        )

    cmd = [executable, "-m", gguf_path]
    if system_prompt:
        cmd.extend(["-sys", system_prompt])
    # Same sampling settings as the generated Ollama Modelfile (and /api/chat options).
    cmd.extend(
        [
            "-p",
            prompt,
            "-n",
            str(num_predict),
            "--temp",
            str(temperature),
            "--single-turn",
            "--no-display-prompt",
        ]
    )
    if seed is not None:
        cmd.extend(["--seed", str(seed)])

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
    # llama-cli prints an "[end of text]" marker after the EOS token.
    return _LLAMA_EOT_RE.sub("", proc.stdout)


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
        # Send the trainer's exact system prompt (base + tone) per request: a system
        # message in /api/chat replaces the Modelfile SYSTEM, so serving matches SFT.
        messages = build_chat_messages(context, question, tone=tone)
        start = time.perf_counter()
        raw_reply = _run_ollama(
            messages,
            config.model_name,
            timeout_sec=config.timeout_sec,
            seed=config.seed,
            temperature=config.temperature,
            num_predict=config.num_predict,
        )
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
            seed=config.seed,
            temperature=config.temperature,
            num_predict=config.num_predict,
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
        seed=config.seed,
        temperature=config.temperature,
        num_predict=config.num_predict,
    )
