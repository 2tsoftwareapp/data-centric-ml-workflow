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
  leaderboard.py
  run_e2e.py
pyproject.toml
tests/
```

Concrete project datasets, DVC pipelines (`dvc.yaml` / `dvc.lock`), checkpoints, and infrastructure scripts live in downstream project repositories (e.g. private `2tsoftwareapp/vitext`) that install this repo as a package or git submodule.

## Installation & Quickstart

**Starting your own project (people or agents): follow [`GETTING_STARTED.md`](GETTING_STARTED.md).**

Install the framework package directly (editable or from Git):
```bash
python3 -m pip install -e ".[dev]"
# Or from a downstream project repository:
python3 -m pip install "git+https://github.com/2tsoftwareapp/data-centric-ml-workflow.git"
```

GPU training uses one of two exclusive dependency sets: `requirements-train.txt` (extra `train`, trl 0.16–0.17, default) or `requirements-train-trl115.txt` (extra `train-trl115`, trl 1.15).

Run the self-contained end-to-end smoke test into a fresh temporary directory:
```bash
python3 -m scripts.run_e2e --work-dir /tmp/dcmw-e2e-run1
```

Or exercise the 2-version bridge flow (train `v(N)`, add a new scored batch as `v(N+1)` preserving the frozen test set, continue-train with replay, and evaluate pairwise win-rate `>= 55%` via `--baseline-checkpoint`):
```bash
python3 -m scripts.run_e2e --work-dir "$(mktemp -d /tmp/dcmw-e2e-bridge.XXXXXX)" --bridge --count 150 --bridge-count 450
```

Run the framework test suite:
```bash
python3 -m pytest tests/ -v
```

## Using in Downstream Projects (DVC & Project Root)

When installed in a downstream project repository (such as `2tsoftwareapp/vitext`), `scripts.common.paths.find_project_root()` resolves the active project root via `DCMW_PROJECT_ROOT` or by walking up from `cwd` for `dvc.yaml` / `params.yaml` (before `.git`). Each downstream project maintains its own `params.yaml`, `dvc.yaml`, `dvc.lock`, `.dvc/config`, and remote storage (S3 / GCS / FPT Object Storage).

## Framework Milestones
- [x] Reusable agent skills under `skills/`
- [x] Installable CLI pipeline stages (`generator`, `cleaner`, `scorer`, `versioner`, `trainer`, `evaluator`, `deployer`, `leaderboard`)
- [x] End-to-end verification (`scripts/run_e2e.py`) and wheel + pytest CI (`.github/workflows/ci.yml`)
- [x] Downstream project separation (`2tsoftwareapp/vitext` consumes this framework as a dependency/submodule)

## Tech Stack
- Data versioning: DVC + Git (configured per downstream project)
- Training: Unsloth, TRL, PEFT
- Inference: llama.cpp, Ollama, GGUF
- Orchestration: Agent skills (pstack + custom skills)

---
General-purpose data-centric ML workflow framework.
## License

MIT, see [`LICENSE`](LICENSE).
