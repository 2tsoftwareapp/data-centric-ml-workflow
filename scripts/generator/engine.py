from __future__ import annotations

import random
from collections import Counter

from .models import (
    CollectionReport,
    GeneratedSample,
    GeneratorConfig,
    validate_record,
)
from .templates import SCENARIOS, SPEAKERS, ScenarioTemplate

_MAX_DEDUP_ATTEMPTS = 50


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
    if turns <= available:
        indices = sorted(rng.sample(range(available), k=turns))
        selected = [scenario.context_turns[i].format(**slot_values) for i in indices]
        return " | ".join(selected)

    selected = [tmpl.format(**slot_values) for tmpl in scenario.context_turns]
    extra_needed = turns - available
    for _ in range(extra_needed):
        extra_values = dict(slot_values)
        speakers = rng.sample(SPEAKERS, k=min(6, len(SPEAKERS)))
        for idx, speaker in enumerate(speakers, start=1):
            extra_values[f"s{idx}"] = speaker
        selected.append(rng.choice(scenario.context_turns).format(**extra_values))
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
    samples: list[GeneratedSample] = []

    tone_counts: Counter[str] = Counter()
    topic_counts: Counter[str] = Counter()
    context_turns_counts: Counter[int] = Counter()

    for idx, (scenario, tone) in enumerate(schedule, start=1):
        turns = rng.randint(cfg.min_context_turns, cfg.max_context_turns)
        question_pool = scenario.questions[tone]
        reply_pool = scenario.replies[tone]

        chosen_slot_values: dict[str, str] = {}
        chosen_reply = ""
        for _ in range(_MAX_DEDUP_ATTEMPTS):
            slot_values = _sample_slots(scenario, rng)
            reply = rng.choice(reply_pool).format(**slot_values).strip()
            normalized = " ".join(reply.lower().split())
            chosen_slot_values = slot_values
            chosen_reply = reply
            if normalized not in seen_replies:
                seen_replies.add(normalized)
                break
        else:
            seen_replies.add(" ".join(chosen_reply.lower().split()))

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
    )
    return samples, report
