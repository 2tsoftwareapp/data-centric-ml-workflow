"""Preference-pair building and ORPO/DPO post-SFT training (Issue #61).

Subcommands (``python3 -m scripts.trainer.preference``):

- ``build``: derive ``(prompt, chosen, rejected)`` pairs from *train/val* turns only.
  Input is a JSONL of incumbent replies on those turns
  (``id``, ``context``, ``question``, ``tone``, ``reference``, ``candidate_reply``).
  The reference reply is *chosen* and the incumbent reply is *rejected* when the
  lexical gap ``1 - token_f1(rejected, chosen)`` is at least ``--min-margin``.
  Pairs whose ``id`` or normalized ``(context, question)`` appear in any ``--exclude``
  split (frozen test) are dropped. When ``--judge`` is passed, it must be a
  chosen-vs-rejected verdict JSON evaluated on those same train/val turns (passing
  ``reference`` as ``baseline_reply`` and incumbent as ``candidate_reply``); pairs
  where the debiased judge prefers ``candidate`` (contradiction) or returns
  ``invalid``/``not_judged`` are dropped, and zero ID overlap with ``--replies``
  fails closed so a frozen-test judge file can never silently no-op.
- ``train``: run ORPO (default; no reference model, so it is correct when continuing
  from an SFT LoRA adapter) or DPO on a pair file with Unsloth + TRL on a CUDA host.

ORPO is the default because DPO with ``ref_model=None`` on a PEFT model uses the
*base* model (adapters disabled) as reference, not the SFT adapter being refined.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .backends import (
    _collect_hardware_info,
    _collect_package_versions,
    _get_code_version,
    _load_jsonl,
    _sha256_file,
    _tokenize,
    build_system_prompt,
)

VALID_ALGOS: frozenset[str] = frozenset({"orpo", "dpo"})


def token_f1(a: str, b: str) -> float:
    ta, tb = _tokenize(a), _tokenize(b)
    if not ta or not tb:
        return 0.0
    common: dict[str, int] = {}
    for tok in tb:
        common[tok] = common.get(tok, 0) + 1
    overlap = 0
    for tok in ta:
        if common.get(tok, 0) > 0:
            common[tok] -= 1
            overlap += 1
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(ta), overlap / len(tb)
    return 2 * precision * recall / (precision + recall)


def _prompt_key(rec: dict[str, Any]) -> tuple[str, str] | None:
    ctx = " ".join(str(rec.get("context", "")).lower().split())
    q = " ".join(str(rec.get("question", "")).lower().split())
    if not ctx and not q:
        return None
    return (ctx, q)


def build_preference_pairs(
    replies: Sequence[dict[str, Any]],
    *,
    exclude_records: Sequence[dict[str, Any]] = (),
    judge_turns: dict[str, str] | None = None,
    min_margin: float = 0.05,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build preference pairs; returns ``(pairs, stats)`` with filter counters."""
    excluded_ids = {str(r["id"]) for r in exclude_records if r.get("id")}
    excluded_prompts = {k for r in exclude_records if (k := _prompt_key(r)) is not None}

    if judge_turns is not None:
        reply_ids = {str(r["id"]) for r in replies if r.get("id")}
        if reply_ids and reply_ids.isdisjoint(judge_turns.keys()):
            raise ValueError(
                "None of the reply IDs matched --judge verdicts; ensure --judge was run on the "
                "train/val replies (reference vs incumbent), not on the frozen test split."
            )

    stats: dict[str, Any] = {
        "input": len(replies),
        "dropped_test_overlap": 0,
        "dropped_identical": 0,
        "dropped_small_margin": 0,
        "dropped_judge_contradiction": 0,
        "dropped_judge_unreliable": 0,
        "judge_missing": 0,
        "kept": 0,
    }
    pairs: list[dict[str, Any]] = []
    gaps: list[float] = []
    for rec in replies:
        pkey = _prompt_key(rec)
        if str(rec.get("id")) in excluded_ids or (pkey is not None and pkey in excluded_prompts):
            stats["dropped_test_overlap"] += 1
            continue
        chosen = str(rec.get("reference", "")).strip()
        rejected = str(rec.get("candidate_reply", "")).strip()
        if not chosen or not rejected or chosen == rejected:
            stats["dropped_identical"] += 1
            continue
        f1_gap = round(1.0 - token_f1(rejected, chosen), 4)
        if f1_gap < min_margin:
            stats["dropped_small_margin"] += 1
            continue
        if judge_turns is not None:
            verdict = judge_turns.get(str(rec.get("id")))
            if verdict is None:
                stats["judge_missing"] += 1
            elif verdict == "candidate":
                # Debiased judge prefers incumbent over chosen reference -> contradiction -> drop.
                stats["dropped_judge_contradiction"] += 1
                continue
            elif verdict in {"invalid", "not_judged"}:
                stats["dropped_judge_unreliable"] += 1
                continue
        pairs.append(
            {
                "id": rec.get("id"),
                "tone": rec.get("tone"),
                "context": rec.get("context", ""),
                "question": rec.get("question", ""),
                "chosen": chosen,
                "rejected": rejected,
                "f1_gap": f1_gap,
            }
        )
        gaps.append(f1_gap)
        stats["kept"] += 1

    if gaps:
        s_gaps = sorted(gaps)
        mid = len(s_gaps) // 2
        median_gap = s_gaps[mid] if len(s_gaps) % 2 else round((s_gaps[mid - 1] + s_gaps[mid]) / 2, 4)
        stats["f1_gap_summary"] = {
            "min": s_gaps[0],
            "median": median_gap,
            "max": s_gaps[-1],
        }
    return pairs, stats


def format_prompt(pair: dict[str, Any]) -> list[dict[str, str]]:
    parts = []
    if pair.get("context"):
        parts.append(f"Ngữ cảnh: {pair['context']}")
    if pair.get("question"):
        parts.append(f"Câu hỏi: {pair['question']}")
    user = "\n".join(parts) if parts else "Hãy phản hồi tin nhắn trong nhóm."
    return [
        {"role": "system", "content": build_system_prompt(pair.get("tone"))},
        {"role": "user", "content": user},
    ]


def _load_judge_turns(path: Path) -> dict[str, str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    block = payload.get("judge", payload) if isinstance(payload, dict) else {}
    out: dict[str, str] = {}
    for row in block.get("turns", []):
        if not isinstance(row, dict) or not row.get("id"):
            continue
        raw_outcome = row.get("debiased_outcome") or row.get("outcome")
        if isinstance(raw_outcome, str) and raw_outcome.strip():
            out[str(row["id"])] = raw_outcome.strip()
    return out


def _resolve_sft_lineage(
    previous_checkpoint: str,
    *,
    base_model: str | None = None,
    dataset_version: str | None = None,
) -> tuple[str, str | None]:
    """Inherit base_model and dataset_version from the SFT checkpoint_meta.json when present."""
    prev_meta_path = Path(previous_checkpoint) / "checkpoint_meta.json"
    prev_base: str | None = None
    prev_ver: str | None = None
    if prev_meta_path.is_file():
        raw = json.loads(prev_meta_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            prev_base = raw.get("base_model")
            prev_ver = raw.get("dataset_version")
    if base_model and prev_base and base_model != prev_base:
        raise ValueError(
            f"Conflicting base_model: CLI/arg={base_model!r} vs SFT checkpoint={prev_base!r}"
        )
    resolved_base = base_model or prev_base or "Qwen/Qwen2.5-1.5B-Instruct"
    resolved_ver = dataset_version or prev_ver
    return resolved_base, resolved_ver


def _import_preference_trainer(algo: str) -> tuple[Any, Any]:
    """Import (Config, Trainer) for the selected algo, supporting trl >= 1.15 experimental.orpo."""
    if algo == "orpo":
        try:
            from trl import ORPOConfig, ORPOTrainer  # type: ignore[import-not-found]
            return ORPOConfig, ORPOTrainer
        except ImportError:
            from trl.experimental.orpo import ORPOConfig, ORPOTrainer  # type: ignore[import-not-found]
            return ORPOConfig, ORPOTrainer
    from trl import DPOConfig, DPOTrainer  # type: ignore[import-not-found]
    return DPOConfig, DPOTrainer


def train_preference(
    *,
    pairs_path: str,
    previous_checkpoint: str,
    output_dir: str,
    algo: str = "orpo",
    base_model: str | None = None,
    dataset_version: str | None = None,
    epochs: int = 1,
    learning_rate: float = 5e-5,
    beta: float = 0.1,
    max_seq_length: int = 512,
    seed: int = 42,
    min_pairs: int = 200,
) -> dict[str, Any]:
    if algo not in VALID_ALGOS:
        raise ValueError(f"algo must be one of {sorted(VALID_ALGOS)}, got {algo!r}")
    resolved_base, resolved_version = _resolve_sft_lineage(
        previous_checkpoint, base_model=base_model, dataset_version=dataset_version
    )
    pairs = _load_jsonl(Path(pairs_path))
    if len(pairs) < min_pairs:
        raise ValueError(f"Need at least {min_pairs} preference pairs, got {len(pairs)} in {pairs_path}")
    missing = [p for p in ("unsloth", "trl", "peft", "datasets") if importlib.util.find_spec(p) is None]
    if missing:
        raise RuntimeError(
            f"Preference training requires optional GPU packages ({', '.join(missing)}). "
            "Install them with: pip install -r requirements-train.txt (or requirements-train-trl115.txt)"
        )

    from datasets import Dataset  # type: ignore[import-not-found]
    from unsloth import FastLanguageModel, PatchDPOTrainer, is_bfloat16_supported  # type: ignore[import-not-found]

    PatchDPOTrainer()
    ConfigCls, TrainerCls = _import_preference_trainer(algo)

    start = time.perf_counter()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=previous_checkpoint, max_seq_length=max_seq_length, dtype=None, load_in_4bit=True
    )
    rows = [
        {
            "prompt": tokenizer.apply_chat_template(
                format_prompt(p), tokenize=False, add_generation_prompt=True
            ),
            "chosen": p["chosen"],
            "rejected": p["rejected"],
        }
        for p in pairs
    ]
    use_bf16 = bool(is_bfloat16_supported())
    common = {
        "output_dir": output_dir,
        "num_train_epochs": epochs,
        "learning_rate": learning_rate,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "max_length": max_seq_length,
        "seed": seed,
        "fp16": not use_bf16,
        "bf16": use_bf16,
        "save_strategy": "no",
        "report_to": "none",
        "logging_steps": 1,
    }
    if algo == "orpo":
        trainer = TrainerCls(
            model=model,
            args=ConfigCls(beta=beta, **common),
            train_dataset=Dataset.from_list(rows),
            processing_class=tokenizer,
        )
    else:
        trainer = TrainerCls(
            model=model,
            ref_model=None,
            args=ConfigCls(beta=beta, **common),
            train_dataset=Dataset.from_list(rows),
            processing_class=tokenizer,
        )
    result = trainer.train()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    tokenizer.save_pretrained(str(out))
    meta = {
        "backend": "unsloth",
        "algo": algo,
        "base_model": resolved_base,
        "previous_checkpoint": previous_checkpoint,
        "pairs_path": pairs_path,
        "pairs_sha256": _sha256_file(Path(pairs_path)),
        "num_pairs": len(pairs),
        "epochs": epochs,
        "learning_rate": learning_rate,
        "beta": beta,
        "seed": seed,
        "train_loss": float(getattr(result, "training_loss", 0.0)),
        "training_time_sec": round(time.perf_counter() - start, 4),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "code_version": _get_code_version(),
        "hardware": _collect_hardware_info(include_gpu=True),
        "packages": _collect_package_versions(),
        "trainer_import_source": TrainerCls.__module__,
        "dataset_version": resolved_version,
    }
    (out / "checkpoint_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m scripts.trainer.preference",
        description="Build preference pairs from train/val and run ORPO/DPO after SFT.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build", help="Build (prompt, chosen, rejected) pairs from train/val replies.")
    b.add_argument("--replies", required=True, help="JSONL of incumbent replies on train/val turns.")
    b.add_argument("--exclude", action="append", default=[], help="Repeatable JSONL (frozen test) whose ids/prompts must not appear.")
    b.add_argument("--judge", default=None, help="Optional judge verdict JSON; drops pairs the judge contradicts.")
    b.add_argument("--min-margin", type=float, default=0.05)
    b.add_argument("--min-pairs", type=int, default=200, help="Fail if fewer pairs survive (default: 200).")
    b.add_argument("--output", required=True)
    b.add_argument("--stats-output", default=None)

    t = sub.add_parser("train", help="Run ORPO (default) or DPO on a pair JSONL.")
    t.add_argument("--pairs", required=True)
    t.add_argument("--previous-checkpoint", required=True, help="Promoted SFT adapter directory.")
    t.add_argument("--output-dir", required=True)
    t.add_argument("--algo", choices=sorted(VALID_ALGOS), default="orpo")
    t.add_argument("--base-model", default=None, help="Base model override (defaults to SFT checkpoint_meta.json).")
    t.add_argument("--dataset-version", default=None, help="Dataset version override (defaults to SFT checkpoint_meta.json).")
    t.add_argument("--epochs", type=int, default=1)
    t.add_argument("--learning-rate", type=float, default=5e-5, help="LoRA ORPO/DPO learning rate (default: 5e-5; sweep 2e-5..1e-4).")
    t.add_argument("--beta", type=float, default=0.1)
    t.add_argument("--max-seq-length", type=int, default=512)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--min-pairs", type=int, default=200)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "build":
            replies = _load_jsonl(Path(args.replies))
            exclude: list[dict[str, Any]] = []
            for ex in args.exclude:
                exclude.extend(_load_jsonl(Path(ex)))
            judge = _load_judge_turns(Path(args.judge)) if args.judge else None
            pairs, stats = build_preference_pairs(
                replies, exclude_records=exclude, judge_turns=judge, min_margin=args.min_margin
            )
            out = Path(args.output)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8")
            if args.stats_output:
                stats_path = Path(args.stats_output)
                stats_path.parent.mkdir(parents=True, exist_ok=True)
                stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(stats, indent=2))
            if len(pairs) < args.min_pairs:
                print(f"Error: only {len(pairs)} pairs (< --min-pairs {args.min_pairs})", file=sys.stderr)
                return 1
            return 0
        meta = train_preference(
            pairs_path=args.pairs,
            previous_checkpoint=args.previous_checkpoint,
            output_dir=args.output_dir,
            algo=args.algo,
            base_model=args.base_model,
            dataset_version=args.dataset_version,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            beta=args.beta,
            max_seq_length=args.max_seq_length,
            seed=args.seed,
            min_pairs=args.min_pairs,
        )
        print(json.dumps(meta, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
