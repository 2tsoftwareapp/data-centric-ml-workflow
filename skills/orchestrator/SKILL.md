---
name: orchestrator
description: High-level router for the data-centric ML pipeline. Guides an agent through the full flow from define → collect → process → quality-score → version → train → evaluate → deploy. Use this when starting a new data version or deciding the next step.
---

# Orchestrator Skill

You are guiding the end-to-end data-centric ML pipeline.

## When to use
- Starting a new dataset version or MVP run
- User asks to "run the pipeline" or "next step"
- Deciding whether to collect, clean, score, version, train, evaluate, or deploy

## Smoke-test end-to-end command
To run a fast smoke-test across all stages into a fresh workspace (uses relaxed smoke-test bounds `--threshold 0.83 --max-dup-rate 0.10`; production/MVP promotion uses the stricter `0.85` / `0.03` gates in the stage table below):

```bash
python3 -m scripts.run_e2e --work-dir /tmp/mvp-e2e-run1 --count 150 --version 1.0.0 --threshold 0.83 --max-dup-rate 0.10
```

## Stage-by-stage flow (follow in order, stop when blocked)

| Stage | Skill | Concrete command | Gate / Decision |
| :--- | :--- | :--- | :--- |
| 1. Define | `skills/define/SKILL.md` | Lock `examples/<project>/README.md` | Schema, primary metric, and latency gate are explicit |
| 2. Collect | `skills/data-collection/SKILL.md` | `python3 -m scripts.generator --count 750 --output .../raw/synthetic_vn_groupchat.jsonl --report .../raw/collection_report.json` | Valid schema, zero real PII, high diversity |
| 3. Process | `skills/data-process/SKILL.md` | `python3 -m scripts.cleaner --input .../raw/... --output .../processed/... --report .../processed/processing_report.json` | NFC normalized, PII masked, exact + near-dups removed |
| 4. Quality-score | `skills/quality-score/SKILL.md` | `python3 -m scripts.scorer --input .../processed/... --output .../scored/... --report .../scored/quality_report.json --threshold 0.85` | Keep rate is balanced; low-score tail rejected |
| 5. Version & Split | `skills/version-split/SKILL.md` | `python3 -m scripts.versioner --input .../scored/... --output-dir .../versions/v1.0.0 --version 1.0.0 --changelog .../CHANGELOG.md` | Immutable SHA-256 manifest, zero leakage, frozen `test.jsonl` |
| 6. Train & Eval | `skills/train-eval/SKILL.md` | `python3 -m scripts.trainer --data-dir .../versions/v1.0.0 --output-dir .../models/v1.0.0-baseline --backend baseline` then `python3 -m scripts.evaluator --checkpoint .../models/v1.0.0-baseline --test .../versions/v1.0.0/test.jsonl --output .../eval/v1.0.0-eval.json` | Promote **only** on `promotion.decision == "KEEP"` (exit `0`; `DISCARD` exits `2`) |
| 7. Deploy & Infer | `skills/deploy-infer/SKILL.md` | `python3 -m scripts.deployer package --checkpoint .../models/v1.0.0-baseline --output-dir .../deploy/v1.0.0` then `python3 -m scripts.deployer benchmark --backend local --checkpoint .../models/v1.0.0-baseline --input .../versions/v1.0.0/test.jsonl --output .../deploy/v1.0.0/latency_report.json` | Real hardware p95 latency `< 1500ms`; original checkpoint untouched |

## Rules
- Never skip a failing gate. If `scripts.evaluator` returns `DISCARD`, diagnose the failing metric and iterate on data quality before retraining.
- Never continue-train on unscored or low-score data.
- Preserve the frozen `test.jsonl` across `MINOR` and `PATCH` dataset versions via `--frozen-test`.
- Record every version and keep/discard decision in `CHANGELOG.md`.

## Output
At the end of a turn, report:
- Current stage
- What was run and verified (measured metrics)
- Promotion decision (`KEEP` / `DISCARD` / `N/A`)
- Next recommended action or blocker
