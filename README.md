# Data-Centric ML Workflow Tool

End-to-end workflow tools + modular agent skills for building high-quality, versioned training data and improving model performance in a measurable, reproducible way.

> **Note**: The repository name is temporary. The tool is designed to be general-purpose and applicable to any domain or task. The Vietnamese group-chat text generation model is only the first MVP demo use-case.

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

## Detailed Plan

### 1. Define
- Task + success metric (accuracy / F1 / loss / latency / preference win-rate / LLM-as-judge)
- Data schema + label rules + quality dimensions

### 2. Collect
- Real data (anonymized), synthetic generation, or public sources

### 3. Process
- Clean + normalize
- Multi-dimensional quality scoring
- Reject low-score samples

### 4. Version & Split
- DVC + Git (immutable + changelog)
- Semantic versioning (MAJOR on schema/label/distribution change)
- Train / Val / Test split (no leakage)

### 5. Train
- Initial train or continue-train
- Only accept new data if it improves the target metric
- Replay / regularization to reduce forgetting when continuing

### 6. Evaluate
- Same frozen test set across versions
- Bridge runs
- Keep or discard based on clear thresholds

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
  vn-groupchat-mvp/   # first demo use-case
```

## Next Steps
- [ ] Scaffold general skill folders + SKILL.md templates
- [ ] Implement core quality scoring framework
- [ ] Create first example (Vietnamese group-chat MVP data + train)
- [ ] Set up evaluation harness (metric comparison between versions)

## Tech Stack
- Data versioning: DVC + Git
- Training: Unsloth, TRL, PEFT (or any framework)
- Inference: llama.cpp, Ollama, GGUF (optional)
- Orchestration: Agent skills

---
General-purpose data-centric ML workflow tool. First MVP demo: fast Vietnamese group-chat replies.