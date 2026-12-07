---
name: train-eval
description: Train or continue-train a model on the versioned dataset, evaluate against the frozen test set, and decide whether the new version improves the target metric enough to keep.
---

# Train & Evaluate Skill

## When to use
After `skills/version-split` has created an immutable dataset version (`train.jsonl`, `val.jsonl`, `test.jsonl`, `manifest.json`).

## Implementation
- Training package: `scripts/trainer/` (`python3 -m scripts.trainer`), supporting `--backend baseline` (pure Python stdlib, runnable in CI without a GPU) and `--backend unsloth` (Unsloth QLoRA + TRL `SFTTrainer` for GPU fine-tuning).
- Evaluation package: `scripts/evaluator/` (`python3 -m scripts.evaluator`), measuring quality score, reference token F1, real wall-clock p50/p95 latency, guardrail rates, bridge comparison, and automated `KEEP`/`DISCARD` decisions.

Ollama evaluation records the model manifest digest from `/api/tags`, the server version, and the sampling settings. It reads the served blob SHA-256 from the `FROM` line returned by `/api/show` and compares it to the local GGUF's SHA-256. A mismatch aborts evaluation. A `null` match means the local file or blob SHA-256 was unavailable. Compare `gguf_md5` to the DVC pointer to verify the local file against the published artifact.

## CLI Usage

Train an initial model on `v1.0.0`:

```bash
python3 -m scripts.trainer \
  --data-dir examples/vn-groupchat-mvp/versions/v1.0.0 \
  --output-dir examples/vn-groupchat-mvp/models/v1.0.0-baseline \
  --backend baseline \
  --seed 42
```

Run from the repo root and pass `--output-dir` / `--save-merged-dir` as repo-relative paths (as above, not `/kaggle/working/...`): `checkpoint_meta.json` records `merged_checkpoint_dir` verbatim, and `scripts.deployer package` uses it to accept the adapter's eval report as the KEEP gate for the merged checkpoint.

For GPU QLoRA fine-tuning on an NVIDIA CUDA host (Colab, Kaggle, RunPod, or local CUDA GPU):

```bash
# On a fresh CUDA host:
python3 -m pip install -r requirements-train.txt
# On Kaggle (Python 3.13 + preinstalled PyTorch+CUDA), keep the system PyTorch to avoid
# building xformers from source:
# python3 -m pip install -q --no-deps unsloth unsloth_zoo
# python3 -m pip install -q bitsandbytes peft trl accelerate datasets sentencepiece protobuf cut_cross_entropy tyro msgspec hf_transfer

# Pin CUDA_VISIBLE_DEVICES=0 on multi-GPU hosts (e.g., Kaggle T4 x2) so Unsloth runs single-GPU.
CUDA_VISIBLE_DEVICES=0 python3 -m scripts.trainer \
  --data-dir examples/vn-groupchat-mvp/versions/v1.1.0 \
  --output-dir examples/vn-groupchat-mvp/models/v1.1.0-unsloth \
  --save-merged-dir examples/vn-groupchat-mvp/models/v1.1.0-unsloth-merged \
  --backend unsloth \
  --base-model Qwen/Qwen2.5-1.5B-Instruct \
  --epochs 3 \
  --learning-rate 2e-4 \
  --lora-r 16 \
  --max-seq-length 512 \
  --seed 42

CUDA_VISIBLE_DEVICES=0 python3 -m scripts.evaluator \
  --checkpoint examples/vn-groupchat-mvp/models/v1.1.0-unsloth \
  --baseline-checkpoint examples/vn-groupchat-mvp/models/v1.1.0-baseline \
  --test examples/vn-groupchat-mvp/versions/v1.1.0/test.jsonl \
  --output examples/vn-groupchat-mvp/eval/v1.1.0-unsloth-eval.json \
  --max-p95-latency-ms 1500 \
  --min-win-rate 0.55
```

`checkpoint_meta.json` automatically records `hardware` (platform, CUDA GPU name, GPU count, total/peak VRAM) alongside hyperparameters and `merged_checkpoint_dir`, and `SFTConfig` automatically selects `fp16` on Turing GPUs (Tesla T4) vs `bf16` on Ampere+ GPUs via `is_bfloat16_supported()`. Track and push GPU checkpoints via DVC (`dvc add examples/vn-groupchat-mvp/models/v1.1.0-unsloth examples/vn-groupchat-mvp/models/v1.1.0-unsloth-merged`, commit the generated `.dvc` files, then `dvc push`) rather than committing model weights to Git.

**Verified Tesla T4 reference run (`examples/vn-groupchat-mvp/eval/v1.1.0-unsloth-eval.json`; Kaggle batch rerun at code `acad515`, the checkpoint tracked in DVC as `models/v1.1.0-unsloth*.dvc`):**
- Hardware: Kaggle `Tesla T4` (`14.56 GB` VRAM, peak `5.49 GB`), training `516.4s` (3 epochs / 378 steps); the 16-bit merge and frozen-test evaluation run after training and are not included in that number.
- Frozen `v1.1.0` test set (`215` turns, `frozen_test_verified: true`): `mean_quality_score=0.8978` (+0.0346 vs baseline `0.8632`), `mean_token_f1=0.4011` (+0.0774 vs `0.3236`), `empty_rate=0.0`, `off_topic_rate=0.0`, `dup_rate=0.0` (vs baseline `0.0372`), `latency_p50_ms=789.0`, `latency_p95_ms=981.7`, pairwise bridge win-rate `74.19%` (`152W / 48L / 15T`) → **`KEEP`**. (An earlier unsaved interactive run scored `0.8985` / `0.3961` / p95 `950.2ms` / `149W / 45L / 21T`; its weights were not kept.)

Continue-train on a newer data version with a replay buffer:

```bash
python3 -m scripts.trainer \
  --data-dir examples/vn-groupchat-mvp/versions/v1.1.0 \
  --output-dir examples/vn-groupchat-mvp/models/v1.1.0-candidate \
  --previous-checkpoint examples/vn-groupchat-mvp/models/v1.0.0-baseline \
  --replay-ratio 0.1 \
  --backend baseline
```

Evaluate on the frozen test set (with optional `--baseline-checkpoint` for a bridge run):

```bash
python3 -m scripts.evaluator \
  --checkpoint examples/vn-groupchat-mvp/models/v1.0.0-baseline \
  --test examples/vn-groupchat-mvp/versions/v1.0.0/test.jsonl \
  --output examples/vn-groupchat-mvp/eval/v1.0.0-eval.json \
  --max-p95-latency-ms 1500 \
  --min-win-rate 0.55
```

## Keep / Discard Decision Logic

`scripts/evaluator/engine.py` (`decide_promotion`) returns `KEEP` only when every gate passes:
1. **Latency gate:** `latency_p95_ms < 1500.0`.
2. **Guardrails:** `empty_rate <= 0.01`, `off_topic_rate <= 0.05`, `dup_rate <= 0.03`.
3. **Quality floor (always enforced):** `mean_quality_score >= 0.65` (including bridge runs).
4. **Bridge win-rate gate (when `--baseline-checkpoint` is set):** `candidate_win_rate >= 0.55` on the frozen test set, where ties count as `0.5` (`(candidate_wins + 0.5 * ties) / total`). Because ties dilute win-rate toward `0.50`, a candidate must win by a clear margin over the full test set rather than only on a handful of samples.
5. **Provenance gate:** `frozen_test_verified` must be `True`. For a regular checkpoint, the `--test` SHA-256 is compared to `manifest.json["split_sha256"]["test"]` from `checkpoint_meta.json["data_dir"]`. For `--infer-backend ollama|llama-cli`, it is compared only to the committed `versions/v{dataset_version}/manifest.json` for the model's own dataset version (`--dataset-version`, or `dataset_version` in a sibling `deploy_manifest.json` / `checkpoint_meta.json`), even when `--checkpoint` is a directory that contains `checkpoint_meta.json`. An explicit `--dataset-version` must agree with that lineage or the evaluator raises. A SHA that matches a different version's test split is not verified (`False`). If the version cannot be determined, `frozen_test_verified` is `None`. The matching path is recorded as `frozen_test_source`. The versions directory comes from `--versions-root` or `data.versions_root` in `params.yaml`. A sibling `manifest.json` next to a copied test file is not sufficient. Both `False` (SHA-256 mismatch) and `None` (missing manifest/provenance) trigger `DISCARD` by default; pass `--allow-unverified-test` only for ad-hoc local runs without a versioned manifest.

If any gate fails, the decision is `DISCARD` with concrete failure reasons, and `python3 -m scripts.evaluator` exits with code **`2`** (after writing `--output` and printing the JSON report) so CI/automation fails closed on rejected checkpoints. Exit code `0` indicates `KEEP`; exit code `1` indicates a runtime/input error.

## Provenance & Frozen Test Note
- `scripts/run_e2e.py --bridge` exercises the full 2-version bridge loop end-to-end (`v(N)` → `v(N+1)` with `--frozen-test` → continue-train with `train.replay_ratio` from `params.yaml` → pairwise `--baseline-checkpoint` evaluation with `evaluate.min_bridge_win_rate >= 0.55` → Keep/Discard recorded in `CHANGELOG.md`).
- `checkpoint_meta.json` records `code_version` (short Git SHA) alongside `dataset_version`, hyperparameters, `replay_ratio`, `replay_samples`, `previous_checkpoint`, and artifact files.
- Evaluation reports record `test_sha256` (raw bytes SHA-256 of `--test`), `frozen_test_verified`, and `frozen_test_source` (canonical manifest path when verification used one). For `--infer-backend ollama|llama-cli`, the evaluator runs one unmeasured warm-up predict before timing the test turns.
- **Committed MVP baseline status:** Under the strict MVP gate (`max_dup_rate=0.03`), `examples/vn-groupchat-mvp/eval/v1.0.0-eval.json` evaluates `v1.0.0-baseline` as **`DISCARD`** (`dup_rate=0.0769 > 0.03`, `mean_quality_score=0.8678`, `latency_p95_ms` is a few ms wall-clock per run), demonstrating fail-closed promotion gating until replaced by a GPU `--backend unsloth` model.
- Manual release check (not enforced in `EvalConfig`): `examples/vn-groupchat-mvp/eval/v1.0.0-eval.json` evaluates on the 91-turn MVP test split in `v1.0.0`; before a production release, manually confirm the frozen test set has at least 200 turns per `examples/vn-groupchat-mvp/README.md`.

## Output
- Model checkpoint directory (`model.json` or LoRA adapter + `checkpoint_meta.json`)
- Evaluation report JSON (`test_sha256`, `frozen_test_verified`, `frozen_test_source`, `metrics`, optional `bridge`, and `promotion` decision)

## Continue-training the curated v1.2.0 batch

Use the [v1.2.0 snapshot](../../examples/vn-groupchat-mvp/versions/v1.2.0/manifest.json) on a CUDA host with the `train_gpu_v120` settings in `params.yaml`. Pass the published `v1.1.0-unsloth` adapter to both `--previous-checkpoint` and `--baseline-checkpoint`. Because `v1.2.0` is a 21-turn training delta batch, use `train_gpu_v120.replay_ratio` (`1.0`, yielding `21` replay rows from `v1.1.0-unsloth/replay_buffer.jsonl` for `42` effective rows) rather than `0.10` (`2` replay rows). Note that `versions/v1.2.0/val.jsonl` (6 turns, 2 per tone) is nominal/sanity-only and should not be used for early stopping; evaluate both checkpoints on frozen `versions/v1.1.0/test.jsonl` and record the result in the dataset changelog. Review the before/after examples against [ERROR_ANALYSIS.md](../../examples/vn-groupchat-mvp/scored/ERROR_ANALYSIS.md) and [v1.1.0-unsloth-gguf-q4_k_m-ollama-mac-pairwise.json](../../examples/vn-groupchat-mvp/eval/v1.1.0-unsloth-gguf-q4_k_m-ollama-mac-pairwise.json) before promoting.
