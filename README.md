# Data-Centric ML Workflow Tool

End-to-end workflow tools + modular agent skills for building high-quality, versioned training data and improving model performance in a measurable, reproducible way.

> **Note**: This is a general-purpose tool. The Vietnamese group-chat text generation model is only the first MVP demo use-case.

## Brief

A general, data-centric pipeline system that takes you from raw data collection all the way to a versioned, high-quality dataset and a trained (or continued-trained) model. The system only promotes a new data/model version when it measurably improves the target metric.

It is built around **modular agent skills** that guide one or more agents, supported by concrete scripts and tools for each stage.

## Goals

### Primary Goal
A reusable end-to-end workflow tool that can be applied to any ML task:
1. Define task, schema, and success metric
2. Collect / generate data
3. Clean, normalize, and quality-score
4. Version data (DVC + Git) with immutable snapshots
5. Train or continue-train only on new high-quality data that improves the metric
6. Evaluate and decide Keep / Discard
7. (Optional) Deploy inference

### Secondary Goal (MVP Demo)
Prove the pipeline works with a concrete, demanding use-case:
- Fast, context-aware Vietnamese group-chat text generation
- Small model (1.5B–3B), latency < 1–1.5s
- Natural short replies that respect group context and tone

## Using pstack (Agent Skills Framework)

This project is designed to be built and operated with rigorous agent workflows using **pstack** ([PickleBoxer/pstack](https://github.com/PickleBoxer/pstack) — Lauren Tan / `@poteto`'s skill stack) for Cursor, Claude Code, Codex, and Antigravity.

`pstack` is pre-installed locally in this repo (`.agents/skills/`, symlinked to `.claude/skills/`, and locked in `skills-lock.json`).

### Restore or update pstack
```bash
# Restore locked skills after cloning (if needed)
bunx skills install

# Or install/update directly from upstream
bunx skills add PickleBoxer/pstack --skill '*' --agent claude-code cursor codex -y
```

### Recommended usage with this repo
1. Clone this repo.
2. Start a session and invoke `/poteto-mode` (`.agents/skills/poteto-mode/SKILL.md`).
3. Ask the agent to implement the next pipeline stage (e.g. "scaffold quality-score skill and script").
4. Follow the playbook + principles (especially **Prove It Works** and verification skills).
5. Keep project skills (`skills/`) and scripts (`scripts/`) versioned in this repo.

See `AGENTS.md` for repo-level agent rules and `skills/` for project-specific ML pipeline skills that agents load alongside `pstack`.

## Detailed Plan

### 1. Define
- Task + success metric
- Data schema + label rules + quality dimensions

### 2. Collect
- Real data (anonymized), synthetic generation, or public sources

### 3. Process
- Clean + normalize
- Multi-dimensional quality scoring
- Reject low-score samples

### 4. Version & Split
- DVC + Git (immutable + changelog)
- Semantic versioning
- Train / Val / Test split

### 5. Train
- Initial or continue-train
- Only accept new data if it improves the target metric
- Replay to reduce forgetting

### 6. Evaluate
- Frozen test set + bridge runs
- Keep or discard based on thresholds

### 7. Workflow Skills & Scripts Structure
```
skills/
  define/
  data-collection/
  data-process/
  quality-score/
  version-split/
  train-eval/
  deploy-infer/
  orchestrator/
scripts/
  generator/
  cleaner/
  scorer/
  versioner/
  trainer/
  evaluator/
  deployer/
  run_e2e.py
examples/
  vn-groupchat-mvp/
```

## Quickstart (End-to-End Verification)
Run the entire pipeline from synthetic data generation through deployment benchmarking into a fresh directory (`scripts/run_e2e.py` reads smoke-test defaults from `params.yaml`; see Known limitations below for strict MVP settings):
```bash
python3 -m scripts.run_e2e --work-dir /tmp/mvp-e2e-run1
```

Or reproduce the full 7-stage DVC pipeline (`generate` → `clean` → `score` → `version_split` → `train` → `evaluate` → `deploy`) from `params.yaml` and `dvc.yaml` (install DVC first if not already available):
```bash
python3 -m pip install dvc
dvc dag
dvc repro
```

Install dev dependencies and run the full test suite:
```bash
python3 -m pip install -r requirements-dev.txt
python3 -m pytest tests/ -v
```

## MVP Milestones
- [x] Scaffold skill folders + SKILL.md templates
- [x] Implement core quality scoring framework (`scripts/scorer/`)
- [x] Create first example (Vietnamese group-chat MVP under `examples/vn-groupchat-mvp/`)
- [x] Set up data generator, cleaner, versioner/DVC, trainer, evaluation harness, and deployer (`scripts/`)
- [x] End-to-end verification (`scripts/run_e2e.py`) and pytest CI (`.github/workflows/ci.yml`)

### Known limitations
- **Baseline vs GPU fine-tuning (#22):** Under the strict MVP gate (`750` samples, `--threshold 0.85`, `max_dup_rate=0.03`), the pure-stdlib TF-IDF `BaselineModel` returns `DISCARD` (`dup_rate=0.0769`, exit code `2`). Real promotion requires fine-tuning a 1.5B–3B model via `--backend unsloth` on a GPU host.
- **GGUF / Ollama packaging (#24):** `convert_and_quantize.sh` requires a merged Hugging Face checkpoint exported from `--backend unsloth`; `--backend local` benchmarks the TF-IDF baseline lookup (`model_type: "baseline-tfidf-lookup"`).
- **Frozen test set size (#20):** The committed `v1.0.0` MVP test split contains 91 turns; scale to `>= 200` frozen turns before a production promotion per `examples/vn-groupchat-mvp/README.md`.
- **Bridge evaluation in E2E (#23):** `scripts/run_e2e.py` currently evaluates a standalone baseline without `--baseline-checkpoint`; pairwise bridge win-rate (`>= 55%`) is exercised in `scripts/evaluator` and `tests/test_train_eval.py` once a prior checkpoint exists.
- **DVC remote reproducibility (#21):** `params.yaml` and `dvc.yaml` cover all 7 stages (`generate` → `clean` → `score` → `version_split` → `train` → `evaluate` → `deploy`), while `.dvc/config` currently has no active remote configured yet (only commented templates); configuring a persistent remote with CI verification is tracked in #21.

## Tech Stack
- Data versioning: DVC + Git
- Training: Unsloth, TRL, PEFT
- Inference: llama.cpp, Ollama, GGUF
- Orchestration: Agent skills (pstack + custom skills)

---
General-purpose data-centric ML workflow tool.