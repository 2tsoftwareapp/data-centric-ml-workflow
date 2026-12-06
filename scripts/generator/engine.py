from __future__ import annotations

import random
from collections import Counter

from scripts.common.text import shingles, tokenize

from .models import (
    CollectionReport,
    GeneratedSample,
    GeneratorConfig,
    validate_record,
)
from .templates import SCENARIOS, SPEAKERS, ScenarioTemplate

_MAX_DEDUP_ATTEMPTS = 200


def _is_near_duplicate(
    candidate: frozenset[str],
    prior_shingles: list[frozenset[str]],
    max_similarity: float,
) -> bool:
    if not candidate:
        return False
    for prev in prior_shingles:
        if not prev:
            continue
        union_size = len(candidate | prev)
        if union_size and (len(candidate & prev) / union_size) > max_similarity:
            return True
    return False


def _sample_slots(scenario: ScenarioTemplate, rng: random.Random) -> dict[str, str]:
    values = {key: rng.choice(options) for key, options in scenario.slots.items()}
    speakers = rng.sample(SPEAKERS, k=min(6, len(SPEAKERS)))
    for idx, speaker in enumerate(speakers, start=1):
        values[f"s{idx}"] = speaker
    return values


def _render_context(
    scenario: ScenarioTemplate,
    slot_values: dict[str, str],
    turns: int,
    rng: random.Random,
) -> str:
    available = len(scenario.context_turns)
    if turns > available:
        raise ValueError(
            f"Requested {turns} context turns, but scenario {scenario.topic!r} only has {available}"
        )
    start = rng.randint(0, available - turns)
    indices = range(start, start + turns)
    selected = [scenario.context_turns[i].format(**slot_values) for i in indices]
    return " | ".join(selected)


def _build_schedule(
    count: int,
    tones: tuple[str, ...],
    rng: random.Random,
) -> list[tuple[ScenarioTemplate, str]]:
    base_pairs = [(scenario, tone) for scenario in SCENARIOS for tone in tones]
    schedule: list[tuple[ScenarioTemplate, str]] = []
    while len(schedule) < count:
        chunk = list(base_pairs)
        rng.shuffle(chunk)
        schedule.extend(chunk)
    schedule = schedule[:count]
    rng.shuffle(schedule)
    return schedule


def generate_samples(
    config: GeneratorConfig | None = None,
) -> tuple[list[GeneratedSample], CollectionReport]:
    cfg = config if config is not None else GeneratorConfig()
    rng = random.Random(cfg.seed)

    schedule = _build_schedule(cfg.count, cfg.tones, rng)
    seen_replies: set[str] = set()
    seen_shingles_by_bucket: dict[tuple[str, str], list[frozenset[str]]] = {}
    samples: list[GeneratedSample] = []

    tone_counts: Counter[str] = Counter()
    topic_counts: Counter[str] = Counter()
    context_turns_counts: Counter[int] = Counter()
    total_unigrams = 0
    unique_unigrams: set[str] = set()
    total_bigrams = 0
    unique_bigrams: set[tuple[str, str]] = set()

    for idx, (scenario, tone) in enumerate(schedule, start=1):
        turns = rng.randint(cfg.min_context_turns, cfg.max_context_turns)
        question_pool = scenario.questions[tone]
        reply_pool = scenario.replies[tone]
        bucket_shingles = seen_shingles_by_bucket.setdefault((scenario.topic, tone), [])

        chosen_slot_values: dict[str, str] = {}
        chosen_reply = ""
        chosen_tokens: list[str] = []
        for _ in range(_MAX_DEDUP_ATTEMPTS):
            slot_values = _sample_slots(scenario, rng)
            reply = rng.choice(reply_pool).format(**slot_values).strip()
            tokens = tokenize(reply)
            normalized = " ".join(tokens)
            if normalized in seen_replies:
                continue
            candidate_shingles = shingles(tokens, normalized)
            if _is_near_duplicate(candidate_shingles, bucket_shingles, cfg.max_reply_similarity):
                continue
            chosen_slot_values = slot_values
            chosen_reply = reply
            chosen_tokens = tokens
            seen_replies.add(normalized)
            bucket_shingles.append(candidate_shingles)
            break
        else:
            raise RuntimeError(
                f"Exhausted {_MAX_DEDUP_ATTEMPTS} deduplication attempts for "
                f"topic={scenario.topic!r}, tone={tone!r} after generating "
                f"{len(samples)}/{cfg.count} samples "
                f"(max_reply_similarity={cfg.max_reply_similarity})."
            )

        context = _render_context(scenario, chosen_slot_values, turns, rng)
        question = rng.choice(question_pool).format(**chosen_slot_values).strip()

        sample = GeneratedSample(
            id=f"{cfg.id_prefix}-{idx:04d}",
            context=context,
            question=question,
            reply=chosen_reply,
            tone=tone,
            topic=scenario.topic,
            context_turns=turns,
            source=cfg.source,
        )
        validate_record(sample.to_dict())
        samples.append(sample)

        tone_counts[tone] += 1
        topic_counts[scenario.topic] += 1
        context_turns_counts[turns] += 1
        total_unigrams += len(chosen_tokens)
        unique_unigrams.update(chosen_tokens)
        if len(chosen_tokens) >= 2:
            total_bigrams += len(chosen_tokens) - 1
            unique_bigrams.update(
                (chosen_tokens[i], chosen_tokens[i + 1])
                for i in range(len(chosen_tokens) - 1)
            )

    distinct_1 = len(unique_unigrams) / total_unigrams if total_unigrams else 0.0
    distinct_2 = len(unique_bigrams) / total_bigrams if total_bigrams else 0.0

    report = CollectionReport(
        total=len(samples),
        valid=len(samples),
        source=cfg.source,
        seed=cfg.seed,
        min_context_turns=cfg.min_context_turns,
        max_context_turns=cfg.max_context_turns,
        unique_replies=len(seen_replies),
        tone_counts=dict(sorted(tone_counts.items())),
        topic_counts=dict(sorted(topic_counts.items())),
        context_turns_counts=dict(sorted(context_turns_counts.items())),
        distinct_1=distinct_1,
        distinct_2=distinct_2,
    )
    return samples, report
