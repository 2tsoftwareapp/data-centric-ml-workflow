---
name: deploy-infer
description: Prepare a kept model for fast inference (quantization, packaging, simple serving). Optional stage after a version is kept.
---

# Deploy & Infer Skill

## When to use
After `skills/train-eval` returns `KEEP` for a model checkpoint and you want to package, benchmark, or demo it.

## Implementation
Core deployment and inference package: `scripts/deployer/` (pure Python stdlib, runnable as `python3 -m scripts.deployer <package|demo|benchmark>`).

## CLI Usage

1. Package a kept, merged Hugging Face checkpoint for GGUF quantization and Ollama serving (keeps the original checkpoint untouched for future continue-training). `--eval-report` is required and must have `promotion.decision == "KEEP"` unless `--force` is passed explicitly to inspect packaging for a `DISCARD` baseline. Note that `scripts/trainer --backend unsloth` saves a LoRA adapter; merge it first (`model.save_pretrained_merged("<merged_dir>", tokenizer, save_method="merged_16bit")`) before running `convert_and_quantize.sh`:

```bash
python3 -m scripts.deployer package \
  --checkpoint <merged_hf_checkpoint_dir> \
  --output-dir examples/vn-groupchat-mvp/deploy/v1.0.0 \
  --eval-report examples/vn-groupchat-mvp/eval/v1.0.0-eval.json \
  --model-name vn-groupchat-mvp \
  --quantization Q4_K_M
```

2. Run a single-turn demo query (supports `--backend local`, `--backend ollama`, or `--backend llama-cli`):

```bash
python3 -m scripts.deployer demo \
  --backend local \
  --checkpoint examples/vn-groupchat-mvp/models/v1.0.0-baseline \
  --context "Nhóm đang bàn địa điểm ăn trưa gần công ty." \
  --question "Trưa nay ăn cơm tấm hay bún bò mọi người?" \
  --tone informal
```

3. Measure real latency on target hardware against the frozen test set:

```bash
python3 -m scripts.deployer benchmark \
  --backend local \
  --checkpoint examples/vn-groupchat-mvp/models/v1.0.0-baseline \
  --input examples/vn-groupchat-mvp/versions/v1.0.0/test.jsonl \
  --output examples/vn-groupchat-mvp/deploy/v1.0.0/latency_report.json \
  --target-p95-ms 1500
```

## Backend Notes
- `convert_and_quantize.sh` requires a **merged Hugging Face checkpoint** (exported from `--backend unsloth`, e.g. via `--save-merged-dir` or `model.save_pretrained_merged(..., save_method="merged_16bit")`). The generated script checks for incompatible TF-IDF baseline or unmerged LoRA adapter checkpoints before calling `convert_hf_to_gguf.py`.
- `--backend ollama` preserves `--tone formal|informal|teencode` by prepending the matching `TONE_INSTRUCTIONS` directive to each request prompt (since the `Modelfile` embeds the base `SYSTEM` prompt).
- `--backend local` runs the lightweight TF-IDF baseline checkpoint for fast local/CI demos and records `"model_type": "baseline-tfidf-lookup"` in `latency_report.json` (while `--backend ollama` and `--backend llama-cli` record `"gguf-ollama"` and `"gguf-llama-cli"`).
- `latency_report.json` records host `hardware` (`machine`, `cpu`, `cpu_count`, `available_accelerator`, `ram_gb`) alongside `p50_ms`, `p95_ms`, `mean_ms`, and `passed_gate` (`available_accelerator` reflects host capability; `--backend local` always runs on CPU).

## Rules
- Measure latency directly on the actual target stack before reporting numbers.
- Enforce reply length constraints (`max_reply_chars = 300`) at the inference boundary.
- Never overwrite or mutate the original kept checkpoint.

## Output
- Packaging artifacts (`Modelfile`, `convert_and_quantize.sh`, `deploy_manifest.json`)
- Measured latency report (`latency_report.json` with `backend`, `model_type`, `p50_ms`, `p95_ms`, `mean_ms`, `passed_gate`, and `platform`)
- Runnable demo CLI
