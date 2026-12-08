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
To run a fast smoke-test across all stages into a fresh workspace (`scripts/run_e2e.py` loads smoke-test defaults `--count 150 --version 1.0.0 --threshold 0.83 --max-dup-rate 0.10` from `params.yaml`; full DVC reproduction via `dvc repro` uses the stricter `params.yaml` scorer `--threshold 0.85` and evaluator `--max-dup-rate 0.03` gates):

```bash
python3 -m scripts.run_e2e --work-dir /tmp/mvp-e2e-run1
```

To exercise the 2-version bridge flow (`v(N)` → new scored batch as `v(N+1)` with `--frozen-test` → continue-train with replay → pairwise `--baseline-checkpoint` win-rate gate `>= 55%` → metric-gated deploy):

```bash
python3 -m scripts.run_e2e --work-dir "$(mktemp -d /tmp/mvp-e2e-bridge.XXXXXX)" --bridge --count 150 --bridge-count 450
```

Or, in a project that has its own `dvc.yaml` (this repository ships none), reproduce its full pipeline (`generate` → `clean` → `score` → `version_split` → `train` → `evaluate` → `deploy`) via DVC:

```bash
dvc repro
```

> Note: `dvc repro` exiting `0` does **not** imply `KEEP`. The `evaluate` stage passes `--no-fail-on-discard` so DVC records `<project>/eval/v1.0.0-eval.json`, and `deploy` uses `deploy.on_discard: allow-baseline` to benchmark the committed TF-IDF baseline (while still failing on any non-baseline `DISCARD` model). Always inspect `promotion.decision` in `eval/v<version>-eval.json` before promoting.

## Stage-by-stage flow (follow in order, stop when blocked)

| Stage | Skill | Concrete command | Gate / Decision |
| :--- | :--- | :--- | :--- |
| 0. Grill | `skills/grill/SKILL.md` | Interview the owner, write `<project>/BRIEF.md` | Owner confirmed the brief |
| 1. Define | `skills/define/SKILL.md` | Lock `<project>/README.md` | Schema, primary metric, and latency gate are explicit |
| 2. Collect | `skills/data-collection/SKILL.md` | `python3 -m scripts.generator --count 750 --output <project>/raw/synthetic_vn_groupchat.jsonl --report <project>/raw/collection_report.json` | Valid schema, zero real PII, high diversity |
| 3. Process | `skills/data-process/SKILL.md` | `python3 -m scripts.cleaner --input <project>/raw/synthetic_vn_groupchat.jsonl --output <project>/processed/cleaned_vn_groupchat.jsonl --report <project>/processed/processing_report.json` | NFC normalized, PII masked, exact + near-dups removed |
| 4. Quality-score | `skills/quality-score/SKILL.md` | `python3 -m scripts.scorer --input <project>/processed/cleaned_vn_groupchat.jsonl --output <project>/scored/scored_vn_groupchat.jsonl --report <project>/scored/quality_report.json --threshold 0.85` | Keep rate is balanced; low-score tail rejected |
| 5. Version & Split | `skills/version-split/SKILL.md` | `python3 -m scripts.versioner --input <project>/scored/scored_vn_groupchat.jsonl --output-dir <project>/versions/v1.0.0 --version 1.0.0 --changelog <project>/CHANGELOG.md --idempotent` | Immutable SHA-256 manifest, zero leakage, frozen `test.jsonl` |
| 6. Train & Eval | `skills/train-eval/SKILL.md` | `python3 -m scripts.trainer --data-dir <project>/versions/v1.0.0 --output-dir <project>/models/v1.0.0-baseline --backend baseline` then `python3 -m scripts.evaluator --checkpoint <project>/models/v1.0.0-baseline --test <project>/versions/v1.0.0/test.jsonl --output <project>/eval/v1.0.0-eval.json` (for GPU runs on Kaggle T4, use `python3 -m scripts.kaggle_train push --run-id <run> --kernel-slug dcmw-train-eval` or `.github/workflows/kaggle-train.yml`) | Promote **only** on `promotion.decision == "KEEP"` (exit `0`; `DISCARD` exits `2`) |
| 7. Deploy & Infer | `skills/deploy-infer/SKILL.md` | `python3 -m scripts.deployer package --checkpoint <project>/models/v1.0.0-baseline --output-dir <project>/deploy/v1.0.0 --eval-report <project>/eval/v1.0.0-eval.json` (pass `--force` only when intentionally packaging a `DISCARD` baseline for local inspection) then `python3 -m scripts.deployer benchmark --backend local --checkpoint <project>/models/v1.0.0-baseline --input <project>/versions/v1.0.0/test.jsonl --output <project>/deploy/v1.0.0/latency_report.json` | Real hardware p95 latency `< 1500ms`; original checkpoint untouched |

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
- Updated run registry (`<project>/eval/runs.jsonl` and `<project>/eval/LEADERBOARD.md` via `python3 -m scripts.leaderboard record`) for every train+eval PR, including `DISCARD` runs
