# Train + Eval Run Leaderboard

Auto-generated from `runs.jsonl` via `python3 -m scripts.leaderboard`. Do not edit numbers by hand.

Every training PR must record a row (including `DISCARD` runs). Only `KEEP` checkpoints are pushed to DVC.

| Run ID | Data | Code | Method | Base Model | HP | Quality | Token F1 | Win-rate | CI 95% | p95 (ms) | Hardware | Decision | Artifacts |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | --- | --- | --- |
| `v1.1.0-unsloth` | `1.1.0` | `acad515` | `scratch` | `Qwen/Qwen2.5-1.5B-Instruct` | ep=3, lr=0.0002, r/a=16/16, rep=0.1 | 0.8978 | 0.4011 | 74.19% | — | 981.7 | Tesla T4 | **KEEP** | [eval](v1.1.0-unsloth-eval.json) |
| `v1.2.0-unsloth` | `1.2.0` | `cfc6ddd` | `continue` | `Qwen/Qwen2.5-1.5B-Instruct` | ep=3, lr=0.0002, r/a=16/16, rep=1 | 0.9055 | 0.3758 | 44.42% | — | 1101.9 | Tesla T4 | **DISCARD** | [eval](v1.2.0-unsloth-eval.json) |
