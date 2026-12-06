---
name: orchestrator
description: High-level router for the data-centric ML pipeline. Guides an agent through the full flow from define → collect → process → quality-score → version → train → evaluate. Use this when starting a new data version or deciding the next step.
---

# Orchestrator Skill

You are guiding the end-to-end data-centric pipeline.

## When to use
- Starting a new dataset version
- User asks to "run the pipeline" or "next step"
- Need to decide whether to collect, score, train, or evaluate

## Flow (follow in order, stop when blocked)
1. **Define** — Confirm task, metric, schema, quality rules. If missing, ask or draft.
2. **Collect** — Gather or generate raw data. Point to `skills/data-collection` and `scripts/crawler`.
3. **Process** — Clean & normalize. Use `skills/data-process`.
4. **Quality-score** — Score and filter. Use `skills/quality-score`. Reject low-score samples.
5. **Version & Split** — DVC + Git, create train/val/test. Use `skills/version-split`.
6. **Train-eval** — Train or continue-train only if metric improves. Use `skills/train-eval`.
7. **Decide** — Keep or discard the version based on evaluation results.

## Rules
- Always prefer verification (prove the metric actually improved).
- Never continue-train on low-quality data.
- Record every decision in a short changelog entry.
- For the Vietnamese group-chat MVP, load the example under `examples/vn-groupchat-mvp/` when relevant.

## Output
At the end of a turn, report:
- Current stage
- What was done
- Next recommended action
- Any blockers