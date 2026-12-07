from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import random
import re
import time
import warnings
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from scripts.scorer.engine import score_samples
from scripts.scorer.models import DEFAULT_DIMENSION_FLOORS, Sample
from scripts.trainer.backends import (
    BaselineModel,
    _extract_field,
    build_system_prompt,
    format_chat_sample,
)

from .judge import Outcome, PairwiseTurn, judge_pairs
from .models import (
    BridgeComparison,
    EvalConfig,
    EvalMetrics,
    EvalReport,
    PromotionDecision,
)

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_BRIDGE_MARGIN = 0.01
_OFF_TOPIC_RELEVANCE_FLOOR = DEFAULT_DIMENSION_FLOORS["relevance"]


class Predictor(Protocol):
    def predict(self, context: str, question: str, tone: str | None = None) -> str: ...


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def _token_f1(predicted: str, reference: str) -> float:
    pred_tokens = _tokenize(predicted)
    ref_tokens = _tokenize(reference)
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    pred_counts = Counter(pred_tokens)
    ref_counts = Counter(ref_tokens)
    overlap = sum((pred_counts & ref_counts).values())
    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return (2.0 * precision * recall) / (precision + recall)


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


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    records: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{file_path}:{lineno}: invalid JSON ({exc.msg})") from exc
            if not isinstance(parsed, dict):
                raise ValueError(
                    f"{file_path}:{lineno}: expected JSON object, got {type(parsed).__name__}"
                )
            records.append(parsed)
    return records


def _sha256_file(path: str | Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _sha_matches_manifest(manifest_path: Path, test_sha256: str) -> bool | None:
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(manifest, dict):
        return None
    split_sha256 = manifest.get("split_sha256")
    if not isinstance(split_sha256, dict):
        return None
    expected_sha256 = split_sha256.get("test")
    if not isinstance(expected_sha256, str) or not expected_sha256.strip():
        return None
    return test_sha256 == expected_sha256.strip()


def _repo_root() -> Path:
    from scripts.common.paths import find_project_root

    return find_project_root(fallback=Path(__file__).resolve().parents[2])


def _normalize_dataset_version(version: str) -> str:
    text = version.strip()
    if len(text) > 1 and text[0] in {"v", "V"} and text[1].isdigit():
        return text[1:]
    return text


def _default_versions_root() -> Path | None:
    from scripts.common.params import load_params

    try:
        raw = load_params().get("data", {}).get("versions_root")
    except (OSError, ValueError):
        return None
    if not isinstance(raw, str) or not raw.strip():
        return None
    path = Path(raw.strip())
    if not path.is_absolute():
        path = _repo_root() / path
    return path


def _resolve_versions_root(versions_root: str | Path | None) -> Path | None:
    if versions_root is None:
        return _default_versions_root()
    path = Path(versions_root)
    if not path.is_absolute():
        path = _repo_root() / path
    return path


def _lineage_dataset_version(checkpoint_dir: str | Path) -> str | None:
    """Read dataset_version from a sibling or in-dir deploy_manifest.json, if present."""
    ckpt = Path(checkpoint_dir)
    candidates: list[Path] = []
    if ckpt.is_file():
        candidates.append(ckpt.parent / "deploy_manifest.json")
    elif ckpt.is_dir():
        candidates.append(ckpt / "deploy_manifest.json")
    for path in candidates:
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        for obj in (
            payload,
            payload.get("evaluated_adapter_meta"),
            payload.get("source_checkpoint_meta"),
        ):
            if not isinstance(obj, dict):
                continue
            value = obj.get("dataset_version")
            if isinstance(value, str) and value.strip():
                return _normalize_dataset_version(value)
    return None


def _checkpoint_meta_dataset_version(checkpoint_dir: str | Path) -> str | None:
    ckpt = Path(checkpoint_dir)
    if not ckpt.is_dir():
        return None
    meta_path = ckpt / "checkpoint_meta.json"
    if not meta_path.is_file():
        return None
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    value = payload.get("dataset_version")
    if isinstance(value, str) and value.strip():
        return _normalize_dataset_version(value)
    return None


def _resolve_served_dataset_version(
    checkpoint_dir: str | Path,
    explicit: str | None,
) -> str | None:
    """Resolve the dataset version for ollama/llama-cli frozen-test checks.

    An explicit ``--dataset-version`` must agree with lineage or checkpoint
    metadata when those are present; conflicting values raise ValueError.
    """
    found: list[tuple[str, str]] = []
    if explicit is not None:
        found.append(("--dataset-version", _normalize_dataset_version(explicit)))
    lineage = _lineage_dataset_version(checkpoint_dir)
    if lineage:
        found.append(("deploy_manifest", lineage))
    meta_version = _checkpoint_meta_dataset_version(checkpoint_dir)
    if meta_version:
        found.append(("checkpoint_meta", meta_version))
    versions = {version for _, version in found if version}
    if len(versions) > 1:
        detail = ", ".join(f"{name}={version}" for name, version in found)
        raise ValueError(
            "Conflicting dataset versions for frozen-test check "
            f"({detail}). Pass a matching --dataset-version or fix the lineage metadata."
        )
    return next(iter(versions), None)


def _canonical_frozen_test_source(
    test_sha256: str,
    *,
    dataset_version: str,
    versions_root: str | Path | None = None,
) -> str | None:
    """Return the repo-relative manifest path if sha matches that version's committed test split.

    Only ``versions/<v{dataset_version}>/manifest.json`` is consulted. A SHA that
    belongs to a different committed version (for example evaluating a v1.1.0
    model on v1.0.0/test.jsonl) is not verified, because that split may overlap
    the model's train set.
    """
    version = _normalize_dataset_version(dataset_version)
    if not version:
        return None
    root = _resolve_versions_root(versions_root)
    if root is None or not root.is_dir():
        return None
    manifest_path = root / f"v{version}" / "manifest.json"
    if _sha_matches_manifest(manifest_path, test_sha256) is not True:
        return None
    try:
        return manifest_path.resolve().relative_to(_repo_root()).as_posix()
    except ValueError:
        return manifest_path.as_posix()


def _verify_frozen_test(
    checkpoint_dir: str | Path,
    test_sha256: str,
    test_path: str | Path | None = None,
    *,
    infer_backend: str = "checkpoint",
    dataset_version: str | None = None,
    versions_root: str | Path | None = None,
) -> tuple[bool | None, str | None]:
    # Served GGUF backends always use the committed versions_root manifest for
    # the model's dataset version, even if --checkpoint is a directory that
    # happens to contain checkpoint_meta.json.
    if infer_backend in {"ollama", "llama-cli"}:
        expected = _resolve_served_dataset_version(checkpoint_dir, dataset_version)
        if not expected:
            return None, None
        source = _canonical_frozen_test_source(
            test_sha256,
            dataset_version=expected,
            versions_root=versions_root,
        )
        if source is not None:
            return True, source
        return False, None

    ckpt_path = Path(checkpoint_dir)
    meta_path = ckpt_path / "checkpoint_meta.json" if ckpt_path.is_dir() else None
    if meta_path is None or not meta_path.exists():
        # Do not treat a manifest sitting next to the provided test path as proof.
        return None, None
    try:
        with meta_path.open("r", encoding="utf-8") as handle:
            meta = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None, None
    if not isinstance(meta, dict):
        return None, None
    data_dir = meta.get("data_dir")
    if not isinstance(data_dir, str) or not data_dir.strip():
        return None, None
    data_path = Path(data_dir)
    if not data_path.is_absolute() and not data_path.exists():
        repo_candidate = _repo_root() / data_path
        if repo_candidate.exists():
            data_path = repo_candidate
    manifest_path = data_path / "manifest.json"
    matched = _sha_matches_manifest(manifest_path, test_sha256)
    if matched is None:
        return None, None
    repo_root = _repo_root()
    try:
        source = manifest_path.resolve().relative_to(repo_root).as_posix()
    except ValueError:
        source = str(manifest_path)
    return matched, source


def _extract_tone(record: dict[str, Any]) -> str | None:
    raw_tone = record.get("tone")
    if raw_tone is None:
        return None
    tone = str(raw_tone).strip()
    return tone or None


class UnslothModel:
    """Inference wrapper around an Unsloth/PEFT checkpoint."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        torch_module: Any = None,
        max_new_tokens: int = 128,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self._torch = torch_module
        self.max_new_tokens = max_new_tokens

    @classmethod
    def load(cls, checkpoint_dir: str | Path) -> UnslothModel:
        required_packages = ("unsloth", "torch")
        missing = [pkg for pkg in required_packages if importlib.util.find_spec(pkg) is None]
        if missing:
            raise RuntimeError(
                f"Evaluating 'unsloth' checkpoints requires optional GPU inference packages "
                f"({', '.join(missing)}). Install them with: pip install unsloth torch"
            )

        import torch  # type: ignore[import-not-found]
        from unsloth import FastLanguageModel  # type: ignore[import-not-found]

        model, tokenizer = FastLanguageModel.from_pretrained(str(checkpoint_dir))
        FastLanguageModel.for_inference(model)
        return cls(model=model, tokenizer=tokenizer, torch_module=torch)

    def predict(self, context: str, question: str, tone: str | None = None) -> str:
        chat = format_chat_sample(
            {"context": context, "question": question, "reply": "", "tone": tone}
        )
        prompt_messages = [
            {"role": "system", "content": build_system_prompt(tone)},
            chat["messages"][1],
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        device = getattr(self.model, "device", None)
        if device is not None:
            inputs = {k: v.to(device) for k, v in inputs.items()}

        torch_mod = self._torch
        if torch_mod is None:
            import torch as torch_mod  # type: ignore[import-not-found]

        with torch_mod.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        prompt_len = inputs["input_ids"].shape[-1]
        generated_ids = output_ids[0][prompt_len:]
        return str(self.tokenizer.decode(generated_ids, skip_special_tokens=True)).strip()


def load_checkpoint_model(checkpoint_dir: str | Path) -> Predictor:
    ckpt_path = Path(checkpoint_dir)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint path not found: {ckpt_path}")

    backend = "baseline"
    meta_path = ckpt_path / "checkpoint_meta.json" if ckpt_path.is_dir() else None
    if meta_path is not None and meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as handle:
            meta = json.load(handle)
        if isinstance(meta, dict) and meta.get("backend"):
            backend = str(meta["backend"])

    if backend == "baseline":
        return BaselineModel.load(ckpt_path)

    if backend == "unsloth":
        return UnslothModel.load(ckpt_path)

    raise ValueError(f"Unsupported checkpoint backend: {backend!r}")


class DeployerPredictor:
    """Wrap `scripts.deployer` so a GGUF served by Ollama or llama-cli can be evaluated."""

    def __init__(self, config: Any) -> None:
        self.config = config

    def predict(self, context: str, question: str, tone: str | None = None) -> str:
        from scripts.deployer.infer import run_inference

        return run_inference(context, question, self.config, tone=tone).reply


def load_eval_model(config: EvalConfig) -> Predictor:
    if config.infer_backend == "checkpoint":
        return load_checkpoint_model(config.checkpoint_dir)
    from scripts.deployer.models import InferenceConfig

    if config.infer_backend == "ollama":
        infer = InferenceConfig(
            backend="ollama",
            model_name=config.model_name,
            seed=config.seed,
            timeout_sec=60.0,
        )
        return DeployerPredictor(infer)
    infer = InferenceConfig(
        backend="llama-cli",
        gguf_path=config.gguf_path,
        seed=config.seed,
        timeout_sec=120.0,
    )
    return DeployerPredictor(infer)


def _evaluate_model_on_records(
    model: Predictor,
    records: Sequence[dict[str, Any]],
    *,
    warmup: bool = False,
) -> tuple[EvalMetrics, list[float], list[float], list[Sample]]:
    if not records:
        raise ValueError("Test dataset must not be empty")

    if warmup:
        rec = records[0]
        model.predict(
            _extract_field(rec, ("context",)),
            _extract_field(rec, ("question", "input", "prompt")),
            tone=_extract_tone(rec),
        )

    latencies_ms: list[float] = []
    pred_samples: list[Sample] = []
    token_f1_scores: list[float] = []
    empty_count = 0

    for rec in records:
        context = _extract_field(rec, ("context",))
        question = _extract_field(rec, ("question", "input", "prompt"))
        reference_reply = _extract_field(rec, ("reply", "output", "response"))
        tone = _extract_tone(rec)

        start = time.perf_counter()
        predicted_reply = model.predict(context, question, tone=tone)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        latencies_ms.append(elapsed_ms)

        if not predicted_reply or not predicted_reply.strip():
            empty_count += 1

        token_f1_scores.append(_token_f1(predicted_reply, reference_reply))
        pred_samples.append(
            Sample(
                raw={
                    **rec,
                    "reply": predicted_reply,
                },
                context=context,
                question=question,
                reply=predicted_reply,
                tone=tone,
            )
        )

    scored, quality_report = score_samples(pred_samples)
    total = len(records)
    quality_scores = [item.composite_score for item in scored]

    off_topic_count = sum(
        1
        for item in scored
        if item.dimensions.get("relevance", 0.0) < _OFF_TOPIC_RELEVANCE_FLOOR
    )
    dup_count = sum(
        1
        for item in scored
        if item.dimensions.get("uniqueness", 1.0) == 0.0
    )

    metrics = EvalMetrics(
        num_samples=total,
        mean_quality_score=quality_report.mean_score,
        mean_token_f1=sum(token_f1_scores) / total,
        dimension_means=quality_report.dimension_means,
        empty_rate=empty_count / total,
        off_topic_rate=off_topic_count / total,
        dup_rate=dup_count / total,
        latency_p50_ms=_percentile(latencies_ms, 50.0),
        latency_p95_ms=_percentile(latencies_ms, 95.0),
    )
    return metrics, quality_scores, token_f1_scores, pred_samples


def decide_promotion(
    metrics: EvalMetrics,
    config: EvalConfig,
    bridge: BridgeComparison | None = None,
    *,
    frozen_test_verified: bool | None = None,
) -> PromotionDecision:
    """Decide whether to KEEP or DISCARD a candidate checkpoint based on hard gates."""
    failures: list[str] = []

    if frozen_test_verified is False:
        failures.append(
            "frozen_test_verified is False (test file SHA-256 does not match manifest split_sha256.test)"
        )
    elif frozen_test_verified is None and not config.allow_unverified_test:
        failures.append(
            "frozen_test_verified is None (missing checkpoint manifest provenance; "
            "pass --allow-unverified-test for ad-hoc runs)"
        )

    if metrics.latency_p95_ms >= config.max_p95_latency_ms:
        failures.append(
            f"latency_p95_ms ({metrics.latency_p95_ms:.2f}ms) >= "
            f"max_p95_latency_ms ({config.max_p95_latency_ms:.2f}ms)"
        )
    if metrics.empty_rate > config.max_empty_rate:
        failures.append(
            f"empty_rate ({metrics.empty_rate:.4f}) > max_empty_rate ({config.max_empty_rate:.4f})"
        )
    if metrics.off_topic_rate > config.max_off_topic_rate:
        failures.append(
            f"off_topic_rate ({metrics.off_topic_rate:.4f}) > "
            f"max_off_topic_rate ({config.max_off_topic_rate:.4f})"
        )
    if metrics.dup_rate > config.max_dup_rate:
        failures.append(
            f"dup_rate ({metrics.dup_rate:.4f}) > max_dup_rate ({config.max_dup_rate:.4f})"
        )

    if metrics.mean_quality_score < config.min_quality_score:
        failures.append(
            f"mean_quality_score ({metrics.mean_quality_score:.4f}) < "
            f"min_quality_score ({config.min_quality_score:.4f})"
        )

    if bridge is not None and bridge.candidate_win_rate < config.min_win_rate:
        failures.append(
            f"candidate_win_rate ({bridge.candidate_win_rate:.4f}) < "
            f"min_win_rate ({config.min_win_rate:.4f})"
        )

    if failures:
        return PromotionDecision(decision="DISCARD", reasons=tuple(failures))

    if bridge is not None:
        pass_reason = (
            f"Passed latency ({metrics.latency_p95_ms:.2f}ms < {config.max_p95_latency_ms:.2f}ms), "
            f"guardrails, quality floor ({metrics.mean_quality_score:.4f} >= {config.min_quality_score:.4f}), "
            f"and bridge win-rate ({bridge.candidate_win_rate:.4f} >= {config.min_win_rate:.4f})"
        )
    else:
        pass_reason = (
            f"Passed latency ({metrics.latency_p95_ms:.2f}ms < {config.max_p95_latency_ms:.2f}ms), "
            f"guardrails, and baseline quality "
            f"({metrics.mean_quality_score:.4f} >= {config.min_quality_score:.4f})"
        )
    return PromotionDecision(decision="KEEP", reasons=(pass_reason,))


def _ollama_eval_metadata(
    model: DeployerPredictor, checkpoint: Path
) -> dict[str, str | float | int | bool | None]:
    from scripts.deployer.infer import ollama_model_blob_sha256, ollama_model_metadata

    infer = model.config
    if infer.model_name is None:
        raise ValueError("Ollama evaluation requires a model name")

    metadata = ollama_model_metadata(infer.model_name, infer.timeout_sec)
    blob_sha256 = ollama_model_blob_sha256(infer.model_name, infer.timeout_sec)
    gguf_md5 = gguf_sha256 = matches_blob = None
    if checkpoint.suffix.lower() == ".gguf" and checkpoint.is_file():
        md5 = hashlib.md5(usedforsecurity=False)
        sha256 = hashlib.sha256()
        with checkpoint.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                md5.update(chunk)
                sha256.update(chunk)
        gguf_md5, gguf_sha256 = md5.hexdigest(), sha256.hexdigest()
        if blob_sha256 is not None:
            matches_blob = gguf_sha256 == blob_sha256
            if not matches_blob:
                raise ValueError(
                    f"Ollama model '{infer.model_name}' uses blob {blob_sha256}, "
                    f"but '{checkpoint}' has SHA-256 {gguf_sha256}"
                )

    if checkpoint.suffix.lower() == ".gguf" and matches_blob is None:
        warnings.warn(f"Could not verify the local GGUF '{checkpoint}' against the Ollama blob", RuntimeWarning)

    return {
        **metadata,
        "temperature": infer.temperature,
        "num_predict": infer.num_predict,
        "ollama_blob_sha256": blob_sha256,
        "gguf_sha256": gguf_sha256,
        "gguf_md5": gguf_md5,
        "gguf_matches_ollama_blob": matches_blob,
    }


_DEFAULT_BOOTSTRAP_RESAMPLES = 1000
_DEFAULT_BOOTSTRAP_SEED = 42


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def bootstrap_bridge_ci(
    win_scores: Sequence[float],
    quality_diffs: Sequence[float],
    f1_diffs: Sequence[float],
    *,
    n_resamples: int = _DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = _DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, tuple[float, float]]:
    """Compute deterministic paired bootstrap 95% CIs for bridge win-rate and metric deltas."""
    n = len(win_scores)
    if n == 0 or len(quality_diffs) != n or len(f1_diffs) != n:
        raise ValueError("win_scores, quality_diffs, and f1_diffs must be non-empty and equal length")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples!r}")

    rng = random.Random(seed)
    boot_win: list[float] = []
    boot_q: list[float] = []
    boot_f1: list[float] = []
    inv_n = 1.0 / n
    for _ in range(n_resamples):
        w_sum = 0.0
        q_sum = 0.0
        f_sum = 0.0
        for _ in range(n):
            idx = rng.randrange(n)
            w_sum += win_scores[idx]
            q_sum += quality_diffs[idx]
            f_sum += f1_diffs[idx]
        boot_win.append(w_sum * inv_n)
        boot_q.append(q_sum * inv_n)
        boot_f1.append(f_sum * inv_n)

    boot_win.sort()
    boot_q.sort()
    boot_f1.sort()
    return {
        "win_rate_ci95": (_quantile(boot_win, 0.025), _quantile(boot_win, 0.975)),
        "quality_delta_ci95": (_quantile(boot_q, 0.025), _quantile(boot_q, 0.975)),
        "token_f1_delta_ci95": (_quantile(boot_f1, 0.025), _quantile(boot_f1, 0.975)),
    }


def evaluate_checkpoint(config: EvalConfig) -> EvalReport:
    """Evaluate a checkpoint (and optional baseline bridge run) on a frozen test set."""
    test_records = _load_jsonl(config.test_path)
    if not test_records:
        raise ValueError(f"Test dataset is empty: {config.test_path}")

    test_sha256 = _sha256_file(config.test_path)
    frozen_test_verified, frozen_test_source = _verify_frozen_test(
        config.checkpoint_dir,
        test_sha256,
        test_path=config.test_path,
        infer_backend=config.infer_backend,
        dataset_version=config.dataset_version,
        versions_root=config.versions_root,
    )

    candidate_model = load_eval_model(config)
    ollama_metadata: dict[str, str | float | int | bool | None] = {}
    if config.infer_backend == "ollama":
        if not isinstance(candidate_model, DeployerPredictor):
            raise RuntimeError("Ollama evaluation requires a deployer predictor")
        ollama_metadata = _ollama_eval_metadata(candidate_model, Path(config.checkpoint_dir))
    cand_metrics, cand_quality, cand_f1, cand_samples = _evaluate_model_on_records(
        candidate_model,
        test_records,
        warmup=config.infer_backend in {"ollama", "llama-cli"},
    )

    bridge: BridgeComparison | None = None
    turns: list[PairwiseTurn] = []
    if config.baseline_checkpoint_dir is not None:
        baseline_model = load_checkpoint_model(config.baseline_checkpoint_dir)
        base_metrics, base_quality, base_f1, base_samples = _evaluate_model_on_records(
            baseline_model, test_records
        )

        counts: Counter[Outcome] = Counter()
        total = len(test_records)
        win_scores: list[float] = []
        quality_diffs: list[float] = []
        f1_diffs: list[float] = []
        tone_buckets: dict[str, dict[str, Any]] = {}

        for idx in range(total):
            cand_combined = 0.6 * cand_quality[idx] + 0.4 * cand_f1[idx]
            base_combined = 0.6 * base_quality[idx] + 0.4 * base_f1[idx]
            diff = cand_combined - base_combined
            outcome: Outcome = "tie"
            win_score = 0.5
            if diff > _BRIDGE_MARGIN:
                outcome = "candidate"
                win_score = 1.0
            elif diff < -_BRIDGE_MARGIN:
                outcome = "baseline"
                win_score = 0.0
            counts[outcome] += 1
            q_diff = cand_quality[idx] - base_quality[idx]
            f_diff = cand_f1[idx] - base_f1[idx]
            win_scores.append(win_score)
            quality_diffs.append(q_diff)
            f1_diffs.append(f_diff)

            tone_key = str(cand_samples[idx].tone or "unknown")
            bucket = tone_buckets.setdefault(
                tone_key,
                {"candidate": 0, "baseline": 0, "tie": 0, "q_diffs": [], "f_diffs": []},
            )
            bucket[outcome] += 1
            bucket["q_diffs"].append(q_diff)
            bucket["f_diffs"].append(f_diff)

            if config.pairwise_details or config.judge is not None:
                candidate = cand_samples[idx]
                turns.append({
                    "index": idx + 1,
                    "id": str(candidate.raw.get("id") or ""),
                    "context": candidate.context,
                    "question": candidate.question,
                    "tone": candidate.tone,
                    "candidate_reply": candidate.reply,
                    "baseline_reply": base_samples[idx].reply,
                    "heuristic": outcome,
                })

        bootstrap_seed = config.seed if config.seed is not None else _DEFAULT_BOOTSTRAP_SEED
        ci = bootstrap_bridge_ci(
            win_scores,
            quality_diffs,
            f1_diffs,
            n_resamples=_DEFAULT_BOOTSTRAP_RESAMPLES,
            seed=bootstrap_seed,
        )
        by_tone: dict[str, dict[str, Any]] = {}
        for tone_key in sorted(tone_buckets):
            b = tone_buckets[tone_key]
            n_tone = b["candidate"] + b["baseline"] + b["tie"]
            by_tone[tone_key] = {
                "count": n_tone,
                "candidate_wins": b["candidate"],
                "baseline_wins": b["baseline"],
                "ties": b["tie"],
                "candidate_win_rate": round((b["candidate"] + 0.5 * b["tie"]) / n_tone, 4),
                "quality_delta": round(sum(b["q_diffs"]) / n_tone, 4),
                "token_f1_delta": round(sum(b["f_diffs"]) / n_tone, 4),
            }

        cand_wins, base_wins, ties = counts["candidate"], counts["baseline"], counts["tie"]
        bridge = BridgeComparison(
            baseline_checkpoint_dir=config.baseline_checkpoint_dir,
            baseline_metrics=base_metrics,
            candidate_wins=cand_wins,
            baseline_wins=base_wins,
            ties=ties,
            candidate_win_rate=(cand_wins + 0.5 * ties) / total,
            baseline_win_rate=(base_wins + 0.5 * ties) / total,
            tie_rate=ties / total,
            quality_delta=cand_metrics.mean_quality_score - base_metrics.mean_quality_score,
            token_f1_delta=cand_metrics.mean_token_f1 - base_metrics.mean_token_f1,
            win_rate_ci95=ci["win_rate_ci95"],
            quality_delta_ci95=ci["quality_delta_ci95"],
            token_f1_delta_ci95=ci["token_f1_delta_ci95"],
            bootstrap_resamples=_DEFAULT_BOOTSTRAP_RESAMPLES,
            bootstrap_seed=bootstrap_seed,
            by_tone=by_tone,
        )

    promotion = decide_promotion(
        cand_metrics,
        config,
        bridge=bridge,
        frozen_test_verified=frozen_test_verified,
    )
    judge = None
    if config.judge is not None:
        candidate_digest = ollama_metadata.get("ollama_manifest_digest")
        judge = judge_pairs(
            turns, config.judge, config.seed,
            candidate_manifest_digest=candidate_digest if isinstance(candidate_digest, str) else None,
        )
    return EvalReport(
        checkpoint_dir=config.checkpoint_dir,
        test_path=config.test_path,
        metrics=cand_metrics,
        promotion=promotion,
        bridge=bridge,
        test_sha256=test_sha256,
        frozen_test_verified=frozen_test_verified,
        frozen_test_source=frozen_test_source,
        infer_backend=config.infer_backend,
        model_name=config.model_name,
        seed=config.seed if config.infer_backend != "checkpoint" else None,
        ollama_metadata=ollama_metadata,
        pairwise_details=turns if config.pairwise_details or config.judge is not None else None,
        judge=judge,
    )
