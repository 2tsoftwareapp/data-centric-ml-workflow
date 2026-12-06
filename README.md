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

## Using psstack (Agent Skills Framework)

This project is designed to be built and operated with rigorous agent workflows. We recommend **psstack** (Lauren Tan / poteto's skill stack) for Claude Code, Cursor, Codex, etc.

### Install psstack (Claude Code example)
```bash
# In Claude Code
/plugin marketplace add psanders/psstack
/plugin install ps@psstack
```
Or use community ports / skills.sh for other harnesses.

### Recommended usage with this repo
1. Clone this repo.
2. Start a session and run `/ps:poteto-mode` (or equivalent router).
3. Ask the agent to implement the next pipeline stage (e.g. "scaffold quality-score skill and script").
4. Follow the playbook + principles (especially **Prove It Works** and verification skills).
5. Keep skills and scripts versioned in this repo.

See `skills/` for project-specific skills that agents can load alongside psstack.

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

### 7. Workflow Skills Structure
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
  crawler/
  cleaner/
  scorer/
  trainer/
  evaluator/
examples/
  vn-groupchat-mvp/
```

## Next Steps
- [ ] Scaffold skill folders + SKILL.md templates
- [ ] Implement core quality scoring framework
- [ ] Create first example (Vietnamese group-chat MVP)
- [ ] Set up evaluation harness

## Tech Stack
- Data versioning: DVC + Git
- Training: Unsloth, TRL, PEFT
- Inference: llama.cpp, Ollama, GGUF
- Orchestration: Agent skills (psstack + custom skills)

---
General-purpose data-centric ML workflow tool.