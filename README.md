# VN GroupChat Data Pipeline

End-to-end workflow tools + agent skills for building high-quality, versioned training data and fine-tuning ultra-fast, context-aware Vietnamese group-chat text generation models.

## Brief

Build a complete, versioned, data-centric pipeline (from collection → quality scoring → training → evaluation) that produces small, low-latency models capable of generating natural, context-appropriate replies for Vietnamese group chats / forums.

The system is designed around modular **agent skills** that guide one or more agents, backed by concrete scripts and tools.

## Goals

### Primary Goal
A production-ready end-to-end workflow tool that can:
1. Collect / generate data
2. Clean, normalize, and score quality
3. Version data (DVC + Git)
4. Train / continue-train models only when quality improves metrics
5. Evaluate and decide Keep / Discard
6. Deploy fast inference (GGUF + llama.cpp / Ollama)

### Secondary Goal (MVP)
Prove the pipeline with a working MVP:
- Fine-tuned small model (1.5B–3B)
- Latency < 1–1.5s on typical hardware
- Natural short replies that respect group context and Vietnamese tone/style

## Detailed Plan

### 1. Define
- Task: Fast contextual text generation for Vietnamese group chats
- Success metrics: Latency (p95), Preference win-rate, LLM-as-judge (relevance + brevity + naturalness + no hallucination)
- Data schema: `context` (last N messages or summary), `question`, `reply`, `tone`, `quality_score`, metadata

### 2. Collect
- Real anonymized group chats (if available)
- Synthetic generation (strong model + Vietnamese group style)
- Public sources (cleaned & filtered)

### 3. Process
- Unicode NFC, teencode handling, PII removal, deduplication
- Quality scoring (multi-dimensional)
- Reject low-score samples

### 4. Version & Split
- DVC + Git (immutable snapshots + changelog)
- Semantic versioning (MAJOR on schema/label change)
- Fixed train/val/test splits (no leakage)

### 5. Train
- Base: Qwen2.5-1.5B / 3B-Instruct or PhoGPT-4B
- Method: QLoRA / Unsloth
- Continue training only on new high-quality data that improves metrics
- Replay buffer to reduce forgetting

### 6. Evaluate
- Same frozen test set across versions
- Bridge runs (old model on new data, new model on old data)
- Latency measured on target inference stack
- Keep or discard based on clear thresholds

### 7. Workflow Skills Structure
```
skills/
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
```

## Next Steps
- [ ] Scaffold skill folders + SKILL.md templates
- [ ] Implement core quality scoring script
- [ ] Create first synthetic dataset (5–10k samples)
- [ ] Train MVP model
- [ ] Set up latency + judge evaluation harness

## Tech Stack
- Data versioning: DVC + Git
- Training: Unsloth, TRL, PEFT
- Inference: llama.cpp, Ollama, GGUF
- Orchestration: Agent skills (Claude Code / custom agents)

---
Created as the foundation for a data-centric Vietnamese group-chat model pipeline.