---
name: data-collection
description: Collect or generate raw data for the defined task. Supports real sources, synthetic generation, and public datasets. Outputs raw data ready for processing.
---

# Data Collection Skill

## When to use
After `skills/grill` has produced a confirmed brief and the task, schema, and metrics are locked in `define` (for example, `<project>/README.md`).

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
  --output <project>/raw/synthetic_vn_groupchat.jsonl \
  --report <project>/raw/collection_report.json \
  --seed 42
```

## Steps
1. Confirm the locked schema from the `define` stage (`id`, `context`, `question`, `reply`, `tone`, `source`).
2. Choose or combine sources (real anonymized logs, synthetic generator, or public datasets).
3. Run `python3 -m scripts.generator` (or custom collector) to produce raw JSONL and a collection report.
4. Confirm every record passes `validate_record` (non-empty required fields, allowed `tone`, reply length `4` to `300` chars).
5. Save raw data under `<project>/raw/` with provenance metadata and pass it to `skills/data-process`.

For the MVP grounding batch, read the `<project>/scored/ERROR_ANALYSIS.md` (error analysis) before curating examples. Use the held-out cases to identify error patterns, then write new scenarios with distinct prompts and IDs. Run the cleaner and scorer before versioning, and leave the frozen test unchanged.

## External sources

The skill does not fix a source. Pick any that gives data for the locked task, write the collector in the project repository, and meet this contract.

**Access.** Use a route the source allows: an official API, a published dataset whose license permits training, or an export from someone who owns the conversation. Do not bypass logins, blocks, rate limits or CAPTCHAs, and do not collect where the terms forbid automated collection. If you cannot tell whether training on the data is allowed, stop and ask the project owner.

**Records.** One JSONL object per reply: `id`, `context` (earlier messages), `question` (the message being answered), `reply` (what a person actually wrote), `tone`, `source`. Derive `id` from the source's own message id so a later run skips what was already collected.

**Privacy.** `scripts.cleaner` masks emails, phone numbers and labelled ID or account numbers only. It does not mask personal names, `@handles`, links or addresses: remove those in the collector, before anything is written under `raw/`. Keep collected text in a private repository or storage, never in a public one.

## What not to collect

Apply the include and exclude rules in `<project>/BRIEF.md` (`skills/grill`) in the collector; without a confirmed brief, stop. Drop, and count in the collection report:

- a message id already collected in any earlier round;
- the same text posted again (reposts, forwards, copy-paste, ads, bot messages);
- a reply with no message it answers, or one that is only a sticker, link or emoji;
- text written by this project's own model;
- more of a kind the brief says is already enough (one author, topic or reply pattern).

## Repeated rounds

1. Collect only records not seen before.
2. Clean and score, then gate the batch: `python3 -m scripts.batch_validator --batch <batch.jsonl> --frozen-test <test.jsonl> --source-prompts <v1/train.jsonl> --source-prompts <v1/val.jsonl>`, repeating `--source-prompts` for the train and val of every earlier version. It needs 250 turns by default; keep collecting until the batch passes instead of lowering a gate.
3. Version it as a new MINOR dataset with the same frozen test, then train and evaluate (`skills/version-split`, `skills/train-eval`).
4. Record every run. Deploy only after the project owner approves the result.

## Rules
- Never include real PII without explicit anonymization.
- Record `source` on every generated or collected batch.
- Prefer topic and tone diversity over raw duplicate volume.

## Output
- Raw JSONL dataset path (`--output`)
- Collection report JSON (`--report`) with total count, unique reply count, and tone/topic/turn distributions
