from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .models import CleanerConfig, ProcessingReport
from .steps import DuplicateFilter, mask_pii, normalize_text

_ALIAS_KEYS = frozenset({"input", "prompt", "output", "response"})


def _extract_str_field(record: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        if key in record:
            value = record[key]
            return value if isinstance(value, str) else None
    return None


def clean_records(
    records: Sequence[dict[str, Any]],
    config: CleanerConfig | None = None,
) -> tuple[list[dict[str, Any]], ProcessingReport]:
    cfg = config if config is not None else CleanerConfig()
    dedup = DuplicateFilter(
        near_dedup_threshold=cfg.near_dedup_threshold,
        dedup_skeleton=cfg.dedup_skeleton,
    )

    cleaned: list[dict[str, Any]] = []
    dropped_reasons: dict[str, int] = {}
    pii_masked_counts: dict[str, int] = {}
    nfc_normalized_count = 0
    exact_duplicates_removed = 0
    near_duplicates_removed = 0
    template_duplicates_removed = 0

    def drop(reason: str) -> None:
        dropped_reasons[reason] = dropped_reasons.get(reason, 0) + 1

    for record in records:
        if not isinstance(record, dict):
            drop("invalid_record_type")
            continue

        raw_context = _extract_str_field(record, ("context",))
        raw_question = _extract_str_field(record, ("question", "input", "prompt"))
        raw_reply = _extract_str_field(record, ("reply", "output", "response"))

        if raw_context is None or raw_question is None or raw_reply is None:
            drop("missing_required_field")
            continue

        context, ctx_nfc = normalize_text(raw_context, apply_nfc=cfg.normalize_nfc)
        question, q_nfc = normalize_text(raw_question, apply_nfc=cfg.normalize_nfc)
        reply, r_nfc = normalize_text(raw_reply, apply_nfc=cfg.normalize_nfc)

        if not context or not question or not reply:
            drop("missing_required_field")
            continue

        if ctx_nfc or q_nfc or r_nfc:
            nfc_normalized_count += 1

        if cfg.mask_pii:
            context, ctx_pii = mask_pii(context)
            question, q_pii = mask_pii(question)
            reply, r_pii = mask_pii(reply)
            for counts in (ctx_pii, q_pii, r_pii):
                for pii_type, count in counts.items():
                    pii_masked_counts[pii_type] = pii_masked_counts.get(pii_type, 0) + count

        if len(reply) < cfg.min_reply_chars:
            drop("reply_too_short")
            continue

        if len(reply) > cfg.max_reply_chars:
            drop("reply_too_long")
            continue

        norm_tone: str | None = None
        if "tone" in record and record["tone"] is not None:
            if not isinstance(record["tone"], str):
                drop("invalid_tone")
                continue
            stripped_tone = record["tone"].strip().lower()
            if stripped_tone:
                if stripped_tone not in cfg.allowed_tones:
                    drop("invalid_tone")
                    continue
                norm_tone = stripped_tone

        dup_reason = dedup.check_and_add(reply)
        if dup_reason == "exact_duplicate":
            exact_duplicates_removed += 1
            drop("exact_duplicate")
            continue
        if dup_reason == "near_duplicate":
            near_duplicates_removed += 1
            drop("near_duplicate")
            continue
        if dup_reason == "template_duplicate":
            template_duplicates_removed += 1
            drop("template_duplicate")
            continue

        out = {k: v for k, v in record.items() if k not in _ALIAS_KEYS}
        out["context"] = context
        out["question"] = question
        out["reply"] = reply
        if norm_tone is not None:
            out["tone"] = norm_tone
        elif "tone" in out:
            del out["tone"]

        cleaned.append(out)

    total_input = len(records)
    kept = len(cleaned)
    dropped = total_input - kept
    drop_rate = (dropped / total_input) if total_input > 0 else 0.0

    report = ProcessingReport(
        total_input=total_input,
        kept=kept,
        dropped=dropped,
        drop_rate=drop_rate,
        dropped_reasons=dropped_reasons,
        pii_masked_counts=pii_masked_counts,
        nfc_normalized_count=nfc_normalized_count,
        exact_duplicates_removed=exact_duplicates_removed,
        near_duplicates_removed=near_duplicates_removed,
        template_duplicates_removed=template_duplicates_removed,
    )
    return cleaned, report
