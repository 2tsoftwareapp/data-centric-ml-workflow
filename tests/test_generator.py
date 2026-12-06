from __future__ import annotations

import json
import random
import re
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.generator import (
    ALLOWED_TONES,
    GeneratorConfig,
    generate_samples,
    validate_record,
)
from scripts.generator.engine import _render_context
from scripts.generator.templates import SCENARIOS
from scripts.scorer import Sample, ScorerConfig, score_samples

_CONSECUTIVE_DUP_RE = re.compile(r"\b([^\W\d_]+)\s+\1\b", re.IGNORECASE | re.UNICODE)
_VIETNAMESE_REDUPLICATIVES: frozenset[str] = frozenset(
    {"từ", "dần", "nhanh", "vui", "nhẹ", "chậm", "gần", "xa", "đều"}
)
_REPO_ROOT = Path(__file__).resolve().parent.parent


def _find_consecutive_repeats(text: str) -> list[str]:
    return [
        match.group(0)
        for match in _CONSECUTIVE_DUP_RE.finditer(text)
        if match.group(1).lower() not in _VIETNAMESE_REDUPLICATIVES
    ]


def test_generate_600_samples_coverage_validity_and_uniqueness() -> None:
    samples, report = generate_samples(GeneratorConfig(count=600, seed=42))

    assert len(samples) == 600
    assert report.total == 600
    assert report.valid == 600
    assert set(report.tone_counts) == set(ALLOWED_TONES)
    assert len(report.topic_counts) >= 8
    assert report.unique_replies / report.total >= 0.95

    for sample in samples:
        record = sample.to_dict()
        validate_record(record)
        assert 2 <= sample.context_turns <= 5
        assert len(sample.context.split(" | ")) == sample.context_turns


def test_deterministic_reproducibility_and_seed_sensitivity() -> None:
    samples_a, report_a = generate_samples(GeneratorConfig(count=60, seed=123))
    samples_b, report_b = generate_samples(GeneratorConfig(count=60, seed=123))
    samples_c, _ = generate_samples(GeneratorConfig(count=60, seed=999))

    assert [s.to_dict() for s in samples_a] == [s.to_dict() for s in samples_b]
    assert report_a.to_dict() == report_b.to_dict()
    assert [s.reply for s in samples_a] != [s.reply for s in samples_c]


def test_tone_filtering_and_context_turn_bounds() -> None:
    cfg = GeneratorConfig(
        count=45,
        seed=7,
        tones=("formal",),
        min_context_turns=3,
        max_context_turns=4,
    )
    samples, report = generate_samples(cfg)

    assert len(samples) == 45
    assert set(report.tone_counts) == {"formal"}
    assert all(s.tone == "formal" for s in samples)
    assert all(3 <= s.context_turns <= 4 for s in samples)
    assert all(len(s.context.split(" | ")) == s.context_turns for s in samples)
    assert set(report.context_turns_counts).issubset({3, 4})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"count": 0},
        {"count": -5},
        {"tones": ()},
        {"tones": ("sarcastic",)},
        {"min_context_turns": 0},
        {"min_context_turns": 1},
        {"max_context_turns": 6},
        {"max_context_turns": 11},
        {"min_context_turns": 5, "max_context_turns": 3},
        {"max_reply_similarity": 0.0},
        {"max_reply_similarity": -0.2},
        {"max_reply_similarity": 1.1},
        {"max_reply_similarity": True},
        {"max_reply_similarity": float("nan")},
        {"max_reply_similarity": 10**400},
        {"source": "   "},
        {"id_prefix": ""},
    ],
)
def test_invalid_config_raises_value_error(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        GeneratorConfig(**kwargs)  # type: ignore[arg-type]


def test_generator_config_positional_compatibility() -> None:
    cfg = GeneratorConfig(10, 7, ("informal",), 2, 4, "custom-src", "custom")
    assert cfg.count == 10
    assert cfg.seed == 7
    assert cfg.tones == ("informal",)
    assert cfg.min_context_turns == 2
    assert cfg.max_context_turns == 4
    assert cfg.source == "custom-src"
    assert cfg.id_prefix == "custom"
    assert cfg.max_reply_similarity == 0.50


def test_collection_report_includes_distinct_n_metrics() -> None:
    _, report = generate_samples(GeneratorConfig(count=60, seed=42))
    assert 0.0 < report.distinct_1 <= 1.0
    assert 0.0 < report.distinct_2 <= 1.0
    data = report.to_dict()
    assert data["distinct_1"] == round(report.distinct_1, 4)
    assert data["distinct_2"] == round(report.distinct_2, 4)


def test_validate_record_rejects_malformed_records() -> None:
    valid = {
        "id": "gc-0001",
        "context": "Minh: Trưa nay ăn gì? | Lan: Ăn bún chả đi.",
        "question": "Trưa nay ăn bún chả lúc 12h nhé?",
        "reply": "Mình đồng ý ăn bún chả lúc 12h ở quán đầu ngõ nha.",
        "tone": "informal",
        "source": "synthetic-template-v1",
    }
    validate_record(valid)

    with pytest.raises(ValueError, match="reply"):
        validate_record({**valid, "reply": "ok"})

    with pytest.raises(ValueError, match="tone"):
        validate_record({**valid, "tone": "unknown"})

    with pytest.raises(ValueError, match="question"):
        validate_record({**valid, "question": "   "})


def test_generated_samples_pass_scorer_with_high_rate() -> None:
    generated, _ = generate_samples(GeneratorConfig(count=100, seed=42))
    scorer_samples = [Sample.from_dict(s.to_dict()) for s in generated]
    scored, quality_report = score_samples(scorer_samples)

    assert len(scored) == 100
    pass_rate = quality_report.kept / quality_report.total
    assert pass_rate >= 0.80, (
        f"Expected >= 80% kept, got {pass_rate:.2%} "
        f"(reject_reasons={quality_report.reject_reason_counts})"
    )


def test_cli_end_to_end_and_error_handling(tmp_path: Path) -> None:
    out_jsonl = tmp_path / "nested" / "raw.jsonl"
    out_report = tmp_path / "reports" / "collection.json"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.generator",
            "--count",
            "50",
            "--output",
            str(out_jsonl),
            "--report",
            str(out_report),
            "--seed",
            "42",
            "--tones",
            "informal,formal,teencode",
            "--min-turns",
            "2",
            "--max-turns",
            "4",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_jsonl.exists()
    assert out_report.exists()

    lines = out_jsonl.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 50
    records = [json.loads(line) for line in lines]
    for record in records:
        validate_record(record)
        assert 2 <= record["context_turns"] <= 4

    report_data = json.loads(out_report.read_text(encoding="utf-8"))
    assert report_data["total"] == 50
    assert report_data["valid"] == 50
    assert report_data["seed"] == 42
    assert set(report_data["tone_counts"]) == {"informal", "formal", "teencode"}

    bad_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.generator",
            "--count",
            "10",
            "--output",
            str(tmp_path / "bad.jsonl"),
            "--tones",
            "invalid_tone",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode != 0
    assert "Error:" in bad_proc.stderr


def test_750_sample_batch_has_zero_consecutive_repeated_words() -> None:
    samples, report = generate_samples(GeneratorConfig(count=750, seed=42))
    assert len(samples) == 750
    assert report.unique_replies == 750

    offenders: list[tuple[str, str, str]] = []
    for sample in samples:
        for field_name in ("context", "question", "reply"):
            text = getattr(sample, field_name)
            for repeat in _find_consecutive_repeats(text):
                offenders.append((sample.id, field_name, repeat))

    assert offenders == [], f"Found consecutive repeated words: {offenders[:10]}"


def test_render_context_produces_contiguous_slices() -> None:
    rng = random.Random(42)
    for scenario in SCENARIOS:
        slot_values = {k: opts[0] for k, opts in scenario.slots.items()}
        for idx in range(1, 7):
            slot_values[f"s{idx}"] = f"Speaker{idx}"

        full_turns = [tmpl.format(**slot_values) for tmpl in scenario.context_turns]
        for turns in range(2, 6):
            for _ in range(10):
                rendered = _render_context(scenario, slot_values, turns, rng)
                parts = rendered.split(" | ")
                assert len(parts) == turns
                start_idx = full_turns.index(parts[0])
                assert parts == full_turns[start_idx : start_idx + turns]


def test_dedup_exhaustion_raises_runtime_error() -> None:
    cfg = GeneratorConfig(count=200, seed=42, tones=("informal",), max_reply_similarity=0.05)
    with pytest.raises(RuntimeError, match="Exhausted"):
        generate_samples(cfg)


def test_committed_mvp_dataset_integrity_and_scorer_quality() -> None:
    from scripts.common.params import load_params

    expected_count = int(load_params()["data"]["count"])
    raw_path = _REPO_ROOT / "examples" / "vn-groupchat-mvp" / "raw" / "synthetic_vn_groupchat.jsonl"
    report_path = _REPO_ROOT / "examples" / "vn-groupchat-mvp" / "raw" / "collection_report.json"

    assert raw_path.exists(), f"Missing committed dataset: {raw_path}"
    assert report_path.exists(), f"Missing collection report: {report_path}"

    lines = raw_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == expected_count
    assert expected_count >= 1500
    records = [json.loads(line) for line in lines]

    offenders: list[tuple[str, str, str]] = []
    malformed_phrases = (
        "bị không ",
        "lên vé ",
        "hôm sáng ",
        "bị góc làm việc",
        "bị bàn làm việc",
        "bằng vé ",
    )
    malformed_hits: list[tuple[str, str, str]] = []
    for record in records:
        validate_record(record)
        assert 2 <= record["context_turns"] <= 5
        assert len(record["context"].split(" | ")) == record["context_turns"]
        for field_name in ("context", "question", "reply"):
            text_val = record[field_name]
            for repeat in _find_consecutive_repeats(text_val):
                offenders.append((record["id"], field_name, repeat))
            lowered = text_val.lower()
            for bad in malformed_phrases:
                if bad in lowered:
                    malformed_hits.append((record["id"], field_name, bad))
    assert offenders == [], f"Found consecutive repeated words in committed JSONL: {offenders[:10]}"
    assert malformed_hits == [], f"Found malformed slot joins in committed JSONL: {malformed_hits[:10]}"

    collection_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert collection_report["total"] == expected_count
    assert collection_report["valid"] == expected_count
    assert collection_report["unique_replies"] == expected_count
    assert len(collection_report["topic_counts"]) >= 20
    assert 0.0 < collection_report["distinct_1"] <= 1.0
    assert 0.0 < collection_report["distinct_2"] <= 1.0
    assert collection_report["min_context_turns"] == 2
    assert collection_report["max_context_turns"] == 5

    scorer_samples = [Sample.from_dict(rec) for rec in records]
    scored, quality_report = score_samples(scorer_samples, ScorerConfig(threshold=0.65))
    keep_rate = quality_report.kept / quality_report.total
    assert keep_rate >= 0.98, (
        f"Expected >= 98% kept on committed MVP dataset, got {keep_rate:.2%} "
        f"(reject_reasons={quality_report.reject_reason_counts})"
    )
    assert all(item.dimensions["uniqueness"] >= 0.50 for item in scored)
    uniqueness_floor_rejections = {
        reason: count
        for reason, count in quality_report.reject_reason_counts.items()
        if "uniqueness below floor" in reason.lower() or "exact duplicate" in reason.lower()
    }
    assert uniqueness_floor_rejections == {}, (
        f"Expected 0 uniqueness floor/exact-duplicate rejections, got {uniqueness_floor_rejections}"
    )


def test_committed_v1_1_0_frozen_test_size_and_zero_leakage() -> None:
    import hashlib
    from collections import Counter

    from scripts.versioner.engine import normalize_reply

    v_dir = _REPO_ROOT / "examples" / "vn-groupchat-mvp" / "versions" / "v1.1.0"
    manifest = json.loads((v_dir / "manifest.json").read_text(encoding="utf-8"))

    splits: dict[str, list[dict[str, object]]] = {}
    for name in ("train", "val", "test"):
        split_path = v_dir / f"{name}.jsonl"
        assert split_path.is_file()
        digest = hashlib.sha256(split_path.read_bytes()).hexdigest()
        assert digest == manifest["split_sha256"][name]
        splits[name] = [
            json.loads(line)
            for line in split_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(splits[name]) == manifest["counts"][name]

    assert len(splits["test"]) >= 200

    # Verify tone stratification across train, val, and test (within 2% of overall ratio).
    overall_tones = Counter(rec["tone"] for rows in splits.values() for rec in rows)
    total_rows = sum(overall_tones.values())
    assert set(overall_tones) == set(ALLOWED_TONES)
    for name, rows in splits.items():
        split_tones = Counter(rec["tone"] for rec in rows)
        assert dict(split_tones) == manifest["tone_distribution"][name]
        for tone in ALLOWED_TONES:
            overall_ratio = overall_tones[tone] / total_rows
            split_ratio = split_tones[tone] / len(rows)
            assert abs(split_ratio - overall_ratio) <= 0.02, (
                f"Tone {tone!r} skewed in {name}: {split_ratio:.3f} vs overall {overall_ratio:.3f}"
            )

    seen_ids: dict[str, set[str]] = {}
    seen_replies: dict[str, set[str]] = {}
    for name, rows in splits.items():
        seen_ids[name] = {str(r["id"]) for r in rows}
        seen_replies[name] = {normalize_reply(r) for r in rows}

    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        assert seen_ids[left].isdisjoint(seen_ids[right]), f"ID leakage between {left} and {right}"
        assert seen_replies[left].isdisjoint(seen_replies[right]), (
            f"Reply leakage between {left} and {right}"
        )
