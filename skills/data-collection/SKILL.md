---
name: data-collection
description: Collect or generate raw data for the defined task. Supports real sources, synthetic generation, and public datasets. Outputs raw data ready for processing.
---

# Data Collection Skill

## When to use
After the task, schema, and metrics are locked in `define` (for example, `examples/vn-groupchat-mvp/README.md`).

## Implementation
Synthetic generator package: `scripts/generator/` (pure Python stdlib, runnable as `python3 -m scripts.generator`).

### Supported controls
- `--count <N>` — number of JSONL samples to generate (default `600`).
- `--tones <list>` — comma-separated subset of `informal,formal,teencode`.
- `--min-turns <N>` and `--max-turns <N>` — group-chat context turn count range (`2` to `5`, default `2` to `5`).
- `--max-similarity <F>` — maximum allowed reply shingle Jaccard similarity (`(0.0, 1.0]`, default `0.50`). The default `0.50` matches the scorer's `uniqueness` floor (`1.0 - 0.50 = 0.50`), trading off template pool capacity against the scorer's `0.40` (`uniqueness < 0.60`) informational near-duplicate note.
- `--seed <N>` — deterministic random seed (default `42`).
- `--source <tag>` — provenance tag recorded on every sample (default `synthetic-template-v1`).
- `--report <path.json>` — write collection stats (volume, unique replies, `distinct_1`/`distinct_2`, tone/topic/turn distributions).

### Capacity note
With the default `--max-similarity 0.50`, practical single-seed capacity is ~1,500+ samples per seed before template exhaustion raises a `RuntimeError`. For larger volumes, expand templates/slots, combine multiple sources, or tune `--max-similarity`.

## CLI Usage
```bash
python3 -m scripts.generator \
  --count 750 \
  --output examples/vn-groupchat-mvp/raw/synthetic_vn_groupchat.jsonl \
  --report examples/vn-groupchat-mvp/raw/collection_report.json \
  --seed 42
```

## Steps
1. Confirm the locked schema from the `define` stage (`id`, `context`, `question`, `reply`, `tone`, `source`).
2. Choose or combine sources (real anonymized logs, synthetic generator, or public datasets).
3. Run `python3 -m scripts.generator` (or custom collector) to produce raw JSONL and a collection report.
4. Confirm every record passes `validate_record` (non-empty required fields, allowed `tone`, reply length `4` to `300` chars).
5. Save raw data under `examples/<project>/raw/` with provenance metadata and pass it to `skills/data-process`.

For the MVP grounding batch, read the [error analysis](../../examples/vn-groupchat-mvp/scored/ERROR_ANALYSIS.md) before curating examples. Use the held-out cases to identify error patterns, then write new scenarios with distinct prompts and IDs. Run the cleaner and scorer before versioning, and leave the frozen test unchanged.

## Rules
- Never include real PII without explicit anonymization.
- Record `source` on every generated or collected batch.
- Prefer topic and tone diversity over raw duplicate volume.

## Output
- Raw JSONL dataset path (`--output`)
- Collection report JSON (`--report`) with total count, unique reply count, and tone/topic/turn distributions
