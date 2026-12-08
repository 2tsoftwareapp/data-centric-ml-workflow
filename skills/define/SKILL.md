---
name: define
description: Define the task, success metric, data schema, and quality rules before any data collection or training. Always run this first for a new use-case.
---

# Define Skill

## When to use
At the start of any new pipeline or when the task/metric/schema is unclear.

## Steps
Start from the confirmed `<project>/BRIEF.md` (`skills/grill`); do not re-ask what it settles.

1. Clarify the task (what the model should do).
2. Choose primary success metric(s): accuracy, F1, loss, latency, preference win-rate, LLM-as-judge score, etc.
3. Define data schema (fields, types, constraints).
4. Write label / annotation rules.
5. List quality dimensions that will be scored later.
6. Decide versioning policy (what counts as MAJOR change).

## Output
- Task description
- Metric definition + how it will be measured
- Schema (JSON example)
- Quality dimensions list
- Short decision log

## Rules
- Do not proceed to collection until schema and metric are clear.
- Prefer measurable, automatic metrics when possible.
- Document edge cases and out-of-scope items.