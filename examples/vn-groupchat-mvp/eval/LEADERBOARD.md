# Train + Eval Run Leaderboard

Auto-generated from `runs.jsonl` via `python3 -m scripts.leaderboard`. Do not edit numbers by hand.

Every training PR must record a row (including `DISCARD` runs). Only `KEEP` checkpoints are pushed to DVC.

| Run ID | Data | Code | Method | Base Model | HP | Quality | Token F1 | Win-rate | CI 95% | p95 (ms) | Hardware | Decision | Artifacts |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | --- | --- | --- |
| `v1.1.0-unsloth` | `1.1.0` | `acad515` | `scratch` | `Qwen/Qwen2.5-1.5B-Instruct` | ep=3, lr=0.0002, r/a=16/16, rep=0.1(0) | 0.8978 | 0.4011 | 74.19% | [68.6%, 79.8%] | 981.7 | Tesla T4 | **KEEP** | [eval](v1.1.0-unsloth-eval.json), [meta](v1.1.0-unsloth-train-meta.json) |
| `v1.1.0-unsloth-gguf-q4_k_m-ollama` | `1.1.0` | `3e3b404` | `quantized` | `Qwen/Qwen2.5-1.5B-Instruct (Q4_K_M)` | — | 0.9101 | 0.3858 | 71.63% | [66.0%, 77.0%] | 1653.3 | 8 vCPU Xeon (Ollama) | **DISCARD** | [eval](v1.1.0-unsloth-gguf-q4_k_m-ollama-eval.json) |
| `v1.2.0-unsloth` | `1.2.0` | `cfc6ddd` | `continue` | `Qwen/Qwen2.5-1.5B-Instruct` | ep=3, lr=0.0002, r/a=16/16, rep=1(21) | 0.9055 | 0.3758 | 44.42% | [37.9%, 50.5%] | 1101.9 | Tesla T4 | **DISCARD** | [eval](v1.2.0-unsloth-eval.json), [meta](v1.2.0-unsloth-train-meta.json) |
| `v1.0.0-baseline` | `1.0.0` | `1ffd9b2` | `baseline` | `TF-IDF baseline` | — | 0.8678 | 0.3703 | — | — | 1.5 | CPU | **DISCARD** | [eval](v1.0.0-eval.json), [meta](../models/v1.0.0-baseline/checkpoint_meta.json) |
| `v1.1.0-baseline` | `1.1.0` | `3e3b404` | `baseline` | `TF-IDF baseline` | — | 0.8632 | 0.3236 | — | — | 3.0 | CPU | **DISCARD** | [eval](v1.1.0-eval.json) |
