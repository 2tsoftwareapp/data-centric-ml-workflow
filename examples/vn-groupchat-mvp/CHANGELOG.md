# Dataset Changelog

## v1.0.0

- **Note**: Initial MVP dataset (611 scored Vietnamese group-chat samples, threshold 0.85)
- **Source**: `examples/vn-groupchat-mvp/scored/scored_vn_groupchat.jsonl` (sha256: `1ceca1de75f77969c8ec6f06d1db1c85e617da57572a14a97beacc3b56edce13`)
- **Stratify by**: `tone` | **Seed**: `42`
- **Frozen test preserved**: `no`
- **Counts**: total=611, train=428, val=92, test=91
- **Split SHA-256**:
  - `train.jsonl`: `da4cb2c0f8dba385e74b5cd601d01e2fa329165daf45688aa071421f96504482`
  - `val.jsonl`: `8ef8cf63536bccbbf9d9d84a8f712fbdc9ee376302d5236d84c05843e73372a1`
  - `test.jsonl`: `56e74f0237a078b611995500a625e9b6a128fffcf1fb3d4b9c96ee9418ab8137`
- **Tone distribution**:
  - `train`: formal=137, informal=155, teencode=136
  - `val`: formal=30, informal=33, teencode=29
  - `test`: formal=29, informal=33, teencode=29
- **Promotion (`v1.0.0-baseline`)**: `DISCARD` (`eval/v1.0.0-eval.json`: `mean_quality=0.8678`, `dup_rate=0.0769 > 0.0300`)

## v1.1.0

- **Note**: Dataset v1.1.0 (threshold 0.85) — scaled to 2,100 raw samples across 20 topics (1,439 kept). **Re-frozen test set:** `test.jsonl` was re-frozen once from `v1.0.0`'s 91-turn prototype split to reach the locked `>= 200`-turn floor (`215` turns), so `v1.0.0` and `v1.1.0` evaluation metrics are **not directly comparable**. Subsequent `v1.2.x` versions should pass `--frozen-test examples/vn-groupchat-mvp/versions/v1.1.0/test.jsonl` to `scripts.versioner`.
- **Source**: `examples/vn-groupchat-mvp/scored/scored_vn_groupchat.jsonl` (sha256: `a8dc10d9d82542b6d3a4cfb17139b5ade9c13e2c2ad024dc53c5e5c48e424acd`)
- **Stratify by**: `tone` | **Seed**: `42`
- **Frozen test preserved**: `no`
- **Counts**: total=1439, train=1008, val=216, test=215
- **Split SHA-256**:
  - `train.jsonl`: `eef37f391a81a886fd52072d728949be17dbf5be9b54b0e7545cf82fa5115bc2`
  - `val.jsonl`: `f09a094bf31f1778543a6aa8090e3ac8d832befb4fc9f9217aaa0b89a9d53887`
  - `test.jsonl`: `95ea13f26159467eccdd912ef5a914cfe5822be0a7735e5cd65b2ccb6303b35a`
- **Tone distribution**:
  - `train`: formal=324, informal=352, teencode=332
  - `val`: formal=69, informal=76, teencode=71
  - `test`: formal=69, informal=75, teencode=71
- **Promotion (`v1.1.0-baseline`)**: `DISCARD` (`eval/v1.1.0-eval.json`: `mean_quality=0.8632`, `dup_rate=0.0372 > 0.0300`)
- **Promotion (`v1.1.0-unsloth`)**: `KEEP` (`eval/v1.1.0-unsloth-eval.json`, Kaggle batch rerun = the DVC-tracked checkpoint: Qwen2.5-1.5B-Instruct QLoRA on Kaggle Tesla T4, code `acad515`, notebook `truongdq/notebookaba4e932e4` version 1, `epochs=3`, `lora_r=16`, `lr=2e-4`, `seed=42`, training `516.4s`, peak VRAM `5.49 GB`; `mean_quality=0.8978` vs `0.8632`, `mean_token_f1=0.4011` vs `0.3236`, `dup_rate=0.0000`, `latency_p50=789.0ms`, `latency_p95=981.7ms`, pairwise bridge win-rate `74.19%` (`152W / 48L / 15T`, bootstrap 95% CI `[68.60%, 79.77%]`, 1000 resamples, seed 42) >= `55%`. The first interactive Kaggle run (not saved, artifacts lost) also scored `KEEP`: `mean_quality=0.8985`, `mean_token_f1=0.3961`, `latency_p95=950.2ms`, `149W / 45L / 21T`.)
- **DVC** (FPT Object Storage remote `s3://dcmw-dvc/data-centric-ml-workflow/dvc`, `dvc push` verified, fresh-clone `dvc pull` md5s match): LoRA adapter `models/v1.1.0-unsloth` (includes `checkpoint_meta.json`; md5 `3fb27a3dc2a5c883e436bbbdce9648fb.dir`, 8 files, 86,398,338 B) and merged 16-bit checkpoint `models/v1.1.0-unsloth-merged` (md5 `c9671118c43e7f8dd61a62c8f0cc9f31.dir`, 6 files, 3,098,900,863 B).
- **Deploy (`v1.1.0-unsloth`, #24)**: merged checkpoint → GGUF F16 → `Q4_K_M` (llama.cpp `b5092`, 986 MB, md5 `e1be072ff9b6447c39aa8e2874350e7b`, DVC `deploy/v1.1.0-unsloth/vn-groupchat-mvp-Q4_K_M.gguf.dvc`), Ollama `0.40.21`. CPU-only (8 vCPU Xeon, 15.6 GB RAM), 215 frozen test turns: Ollama p50 `995ms` / p95 `1505ms`, llama-cli p50 `2027ms` / p95 `3173ms`; latency gate `< 1500ms` not met on this host. Manual 24-turn quality sample in `deploy/v1.1.0-unsloth/quality_sample.md`. Frozen-test eval of the GGUF via Ollama (seed 42, one unmeasured warm-up, verified against the canonical `versions/v1.1.0/manifest.json` test SHA, `eval/v1.1.0-unsloth-gguf-q4_k_m-ollama-eval.json`): quality `0.9101`, token-F1 `0.3858`, empty/off-topic/dup `0`, win-rate `71.63%` (`143W / 50L / 22T`) vs baseline; `DISCARD` only because CPU p95 `1653ms` >= `1500ms` (was `1782ms` cold). Baseline `deploy/v1.1.0` manifest `code_version` regenerated from a clean tree at `3e3b404`. A Kaggle Tesla T4 Ollama benchmark was submitted (`truongdq/dcmw-ollama-t4-latency-benchmark`) but stayed queued, so at that point only the CPU reports were recorded (superseded by the T4 latency entry below).
- **T4 latency (`v1.1.0-unsloth`, #24/#36)**: cloud GPU, not local hardware. Kaggle Tesla T4 (1 of 2 GPUs, `ollama ps` 100% GPU), Ollama `0.40.21`, same GGUF md5, code `dcc7225`, 215 frozen test turns, seed 42, preload plus one warm-up unmeasured: p50 `304ms` / p95 `407ms`, gate `< 1500ms` **passed** (`deploy/v1.1.0-unsloth/latency_report_ollama_t4.json`). Kernel `truongdq/dcmw-ollama-t4-bench` (the slug named above was wrong); run interactively because committed versions stayed queued. The report was copied from the cell output. Decision: `KEEP` the `Q4_K_M` GGUF for GPU serving on latency; its frozen-test eval was not re-run on T4, so that report still reads `DISCARD` from CPU p95.

## v1.2.0

- **Note**: Curated 27-turn grounding/tone delta batch (threshold 0.85); continue-train with `train_gpu_v120.replay_ratio=1.0` (21 new + 21 replay = 42 effective turns). **Nominal val split:** `val.jsonl` has 6 turns (2/tone) for pipeline sanity only, not for early stopping. **Test-informed curation:** scenarios target failure modes observed on `v1.1.0/test.jsonl` (zero shared IDs/prompts, max token Jaccard similarity <= 0.14); pair frozen-test eval with an external held-out check on future iterations.
- **Source**: `examples/vn-groupchat-mvp/scored/curated_grounding_v1.2.0.jsonl` (sha256: `212d3de28cb2a17f8015d08e6cb14d938822e4c6cb7ff2c6dc308755fe96463c`)
- **Stratify by**: `tone` | **Seed**: `42`
- **Frozen test preserved**: `yes`
- **Counts**: total=242, train=21, val=6, test=215
- **Split SHA-256**:
  - `train.jsonl`: `52a33c719023239895daa9944211597ffea58e6c755cc0efa5a6f7ebbcfdd093`
  - `val.jsonl`: `4053a8c1391bde301255a40956629e3e2b3073e25d0389734539fa9e720e5673`
  - `test.jsonl`: `95ea13f26159467eccdd912ef5a914cfe5822be0a7735e5cd65b2ccb6303b35a`
- **Tone distribution**:
  - `train`: formal=7, informal=7, teencode=7
  - `val`: formal=2, informal=2, teencode=2
  - `test`: formal=69, informal=75, teencode=71
- **Promotion (`v1.2.0-unsloth`)**: `DISCARD` (`eval/v1.2.0-unsloth-eval.json`, train metadata `eval/v1.2.0-unsloth-train-meta.json`, Kaggle Tesla T4, code `cfc6ddd`, notebook `dcmw v1.2.0 replay evaluation`, `train_gpu_v120`: `epochs=3`, `lora_r=16`, `lr=2e-4`, `seed=42`, `replay_ratio=1.0`, `train_samples=21`, `replay_samples=21`, `total_effective_samples=42`, `train_loss=0.6589`, training `110.4s`, peak VRAM `3.81 GB`; evaluated vs. incumbent `v1.1.0-unsloth` on frozen `v1.1.0/test.jsonl` (`95ea13f2…`): `mean_quality=0.9055` vs `0.8978` (`+0.0078`), `mean_token_f1=0.3758` vs `0.4011` (`-0.0253`), `empty/off_topic/dup=0.0`, `latency_p50=798.3ms`, `latency_p95=1101.9ms` vs in-session incumbent `777.7/942.5ms` — re-measured in the same T4 session, vs `789.0/981.7ms` in `v1.1.0-unsloth-eval.json`, pairwise bridge win-rate `44.42%` (`85W / 109L / 21T`, bootstrap 95% CI `[37.91%, 50.70%]` from aggregate W/L/T counts or `[37.91%, 50.47%]` from per-turn `pairwise_details` order, 1000 resamples, seed 42: formal `36W/26L/7T`, informal `27W/43L/5T`, teencode `22W/40L/9T`) < `55%` gate). Checkpoint was **not** promoted or pushed to DVC. Working hypothesis (unverified without val loss or ablation): 3 epochs at `lr=2e-4` on 42 turns may have overfit and caused cross-topic phrase bleed on `informal`/`teencode`; next iteration (`v1.3.0`) should track val loss on a large val set, scale the targeted batch, and ablate LR/scratch vs. continue-training.
