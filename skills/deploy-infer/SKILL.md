---
name: deploy-infer
description: Prepare a kept model for fast inference (quantization, packaging, simple serving). Optional stage after a version is kept.
---

# Deploy & Infer Skill

## When to use
After `skills/train-eval` returns `KEEP` for a model checkpoint and you want to package, benchmark, or demo it.

## Implementation
Core deployment and inference package: `scripts/deployer/` (pure Python stdlib, runnable as `python3 -m scripts.deployer <package|demo|benchmark>`).

For the published Vietnamese MVP checkpoint, see the `<project>/deploy/v1.1.0-unsloth/MODEL_CARD.md` (v1.1.0-unsloth model card) and the [GitHub release](https://github.com/2tsoftwareapp/data-centric-ml-workflow/releases/tag/v1.1.0-unsloth).

## CLI Usage

1. Package a kept, merged Hugging Face checkpoint for GGUF quantization and Ollama serving (keeps the original checkpoint untouched for future continue-training). `--eval-report` is required and must have `promotion.decision == "KEEP"` unless `--force` is passed explicitly to inspect packaging for a `DISCARD` baseline. Note that `scripts/trainer --backend unsloth` saves a LoRA adapter; merge it first (`model.save_pretrained_merged("<merged_dir>", tokenizer, save_method="merged_16bit")`) before running `convert_and_quantize.sh`:

```bash
python3 -m scripts.deployer package \
  --checkpoint <merged_hf_checkpoint_dir> \
  --output-dir <project>/deploy/v1.0.0 \
  --eval-report <project>/eval/v1.0.0-eval.json \
  --model-name vn-groupchat-mvp \
  --quantization Q4_K_M
```

2. Run a single-turn demo query (supports `--backend local`, `--backend ollama`, or `--backend llama-cli`):

```bash
python3 -m scripts.deployer demo \
  --backend local \
  --checkpoint <project>/models/v1.0.0-baseline \
  --context "Nhóm đang bàn địa điểm ăn trưa gần công ty." \
  --question "Trưa nay ăn cơm tấm hay bún bò mọi người?" \
  --tone informal
```

3. Measure real latency on target hardware against the frozen test set:

```bash
python3 -m scripts.deployer benchmark \
  --backend local \
  --checkpoint <project>/models/v1.0.0-baseline \
  --input <project>/versions/v1.0.0/test.jsonl \
  --output <project>/deploy/v1.0.0/latency_report.json \
  --target-p95-ms 1500
```

## Fine-tuned model deployment (`v1.1.0-unsloth`, measured for #24)

End-to-end on a CPU-only host (Ubuntu, Intel(R) Xeon(R) Processor, 8 vCPU, 15.6 GB RAM, no GPU), llama.cpp `b5092`, Ollama `0.40.21`:

```bash
# 1. Pull the merged checkpoint + the adapter whose eval is the KEEP gate (FPT remote)
dvc pull <project>/models/v1.1.0-unsloth-merged <project>/models/v1.1.0-unsloth
# or, for the ready-made GGUF only (vitext T4 default: vn-groupchat-mvp-Q5_K_M.gguf.dvc, MD5 4ea342a880a08c975d86b4d3f3549ffe):
dvc pull <project>/deploy/v1.1.0-unsloth/vn-groupchat-mvp-Q4_K_M.gguf.dvc

# 2. KEEP-gated packaging + GGUF F16 -> Q4_K_M + `ollama create` (no --force needed:
#    the adapter's checkpoint_meta.json names this merged dir)
<project>/infra/fptcloud/deploy_and_benchmark.sh \
  --deploy-dir <project>/deploy/v1.1.0-unsloth \
  --output <project>/deploy/v1.1.0-unsloth/latency_report_ollama.json \
  --limit 215 --skip-demo   # exits 2 at the p95 gate on this CPU host (see table below)

# 3. Demo (Ollama server on OLLAMA_HOST, default 127.0.0.1:11434)
python3 -m scripts.deployer demo --backend ollama --model-name vn-groupchat-mvp --tone teencode \
  --context "An: Tối nay nhóm mình ăn gì đây mọi người? | Bình: Lẩu Thái đi, lâu rồi chưa ăn." \
  --question "Mấy giờ tập trung được?"
python3 -m scripts.deployer demo --backend llama-cli \
  --gguf <project>/deploy/v1.1.0-unsloth/vn-groupchat-mvp-Q4_K_M.gguf \
  --tone formal --context "..." --question "..."

# 4. Benchmark both backends on all 215 frozen test turns
python3 -m scripts.deployer benchmark --backend ollama --model-name vn-groupchat-mvp \
  --input <project>/versions/v1.1.0/test.jsonl --limit 215 \
  --output <project>/deploy/v1.1.0-unsloth/latency_report_ollama.json --target-p95-ms 1500
python3 -m scripts.deployer benchmark --backend llama-cli \
  --gguf <project>/deploy/v1.1.0-unsloth/vn-groupchat-mvp-Q4_K_M.gguf \
  --input <project>/versions/v1.1.0/test.jsonl --limit 215 \
  --output <project>/deploy/v1.1.0-unsloth/latency_report_llama-cli.json --target-p95-ms 1500
```

Measured (215 turns, 1 warm-up excluded, `num_predict`/`-n` 128, temperature 0.4):

| Backend | p50 | p95 | mean | max | Gate `p95 < 1500ms` |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `ollama` (`/api/chat`, model kept loaded) | 995 ms | **1505 ms** | 1036 ms | 2989 ms | fail (by 5 ms) |
| `llama-cli` (new process + model load per request) | 2027 ms | **3173 ms** | 2297 ms | 28588 ms | fail |

Both rows above are CPU-only. On a Kaggle Tesla T4 (cloud GPU, 1 of 2 cards) Ollama reaches p50 304 ms / **p95 407 ms** / mean 308 ms / max 654 ms and passes the gate (`latency_report_ollama_t4.json`). Reproduce it by running `deploy/v1.1.0-unsloth/kaggle_t4_bench.py` as a cell in a Kaggle notebook with accelerator GPU T4, Internet on and the private dataset `truongdq/dcmw-v1-1-0-unsloth-gguf` attached (kernel `truongdq/dcmw-ollama-t4-bench`). If a "Save & Run All" run stays queued, run the cell in an interactive session; the report is then only in the cell output and `/kaggle/working`, not in a saved Kaggle version. A cold model load has taken over 80 s, longer than the benchmark's 30 s request timeout, so the script preloads the model; with the benchmark's own warm-up, two requests are unmeasured.

GGUF `Q4_K_M` is 986 MB (DVC: `deploy/v1.1.0-unsloth/vn-groupchat-mvp-Q4_K_M.gguf.dvc`; `vitext` T4 default is now `deploy/v1.1.0-unsloth/vn-groupchat-mvp-Q5_K_M.gguf.dvc`, 1072.93 MiB / 1125.05 MB, MD5 `4ea342a880a08c975d86b4d3f3549ffe`). Manual quality sample (24 turns, 3 tones): `<project>/deploy/v1.1.0-unsloth/quality_sample.md`.

`--backend ollama` / `--backend llama-cli` and `scripts.evaluator --infer-backend ollama` pass a fixed sampling seed (default 42), `temperature` 0.4 and `num_predict` 128. The seed is recorded in `latency_report.json`.

Evaluate the GGUF on the frozen test set without Unsloth/CUDA (writes a **new** report; does not overwrite `eval/v1.1.0-unsloth-eval.json`):

```bash
python3 -m scripts.evaluator \
  --checkpoint <project>/deploy/v1.1.0-unsloth/vn-groupchat-mvp-Q4_K_M.gguf \
  --infer-backend ollama --model-name vn-groupchat-mvp --seed 42 \
  --test <project>/versions/v1.1.0/test.jsonl \
  --baseline-checkpoint <project>/models/v1.1.0-baseline \
  --output <project>/eval/v1.1.0-unsloth-gguf-q4_k_m-ollama-eval.json \
  --no-fail-on-discard
```

Measured GGUF eval (215 turns, seed 42, one unmeasured warm-up, Ollama on the same CPU host, `frozen_test_verified` against `versions/v1.1.0/manifest.json`): quality `0.9101` (adapter `0.8978`, baseline `0.8632`), token-F1 `0.3858` (adapter `0.4011`), empty/off-topic/dup `0`, win-rate `71.63%` (`143W / 50L / 22T`, adapter `74.19%`). Promotion is `DISCARD` only because p95 was `1653ms` (was `1782ms` without a warm-up) vs the `1500ms` gate; quality, guardrails and win-rate all pass. Re-running `Q4_K_M` on Kaggle Tesla T4 (see table below) reaches p95 `431.2 ms` (`KEEP`), compared with `407 ms` in `latency_report_ollama_t4.json` above, illustrating normal run-to-run variance on T4.

### Quantization trade-off on Kaggle Tesla T4 (`Q4_K_M` vs `Q5_K_M` vs `Q8_0`, Issue #63)

Converted in one run from the same merged `v1.1.0-unsloth-merged` checkpoint with `llama.cpp b5092` (`d3bd719`) and evaluated via Ollama `0.40.21` (100% GPU on Kaggle Tesla T4, 215 frozen test turns, seed 42, preload + warm-up; Kaggle kernel `truongdq/dcmw-63-quant-bench-v2`, full JSON recorded in private project repo `2tsoftwareapp/vitext` at `examples/vn-groupchat-mvp/eval/v1.1.0-quant-comparison-63.json`):

| Quantization | Size (MiB / MB, evaluated artifact) | Kaggle #63/#89 eval MD5 | Published DVC MD5 (FPT S3) | Quality | Token-F1 | Win-rate vs TF-IDF (95% CI) | p50 (ms) | p95 (ms) | Promotion |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `Q4_K_M` (legacy) | 940.37 MiB (986.05 MB) | `0d2238a7f9e7bb89298132c0a4cad488` | `e1be072ff9b6447c39aa8e2874350e7b` | 0.9097 | 0.3933 | 69.30% (`143W / 60L / 12T`, `[63.72%, 75.12%]`) | 314.6 | 431.2 | `KEEP` |
| `Q5_K_M` (**default**) | 1072.93 MiB (1125.05 MB) | `4ea342a880a08c975d86b4d3f3549ffe` | `4ea342a880a08c975d86b4d3f3549ffe` | **0.9172** | 0.3955 | **77.21%** (`159W / 42L / 14T`) | 353.5 | **494.8** | `KEEP` |
| `Q8_0` | 1570.29 MiB (1646.57 MB) | `22884ba7a864c89f335153c8499657fb` | `22884ba7a864c89f335153c8499657fb` | 0.9121 | **0.4031** | **78.37%** (`161W / 39L / 15T`, `[73.49%, 83.72%]`) | 409.3 | **570.4** | `KEEP` |

- **Artifact & MD5 provenance (Issues #63, #88, #89)**:
  - The size column reports the evaluated `#63`/`#89` artifacts (`Q4_K_M` control `986,047,776 B`, `Q5_K_M` `1,125,049,632 B`, `Q8_0` `1,646,572,320 B`). The earlier FPT-published `Q4_K_M` (`e1be072ff9b6447c39aa8e2874350e7b`) is `986,047,808 B` and differs from the `#63` control (`0d2238a7f9e7bb89298132c0a4cad488`) because `convert_hf_to_gguf.py` embeds the staging directory basename (`general.name = Hf_Stage`) into GGUF metadata.
  - Both published `Q5_K_M` (`4ea342a880a08c975d86b4d3f3549ffe`, `1,125,049,632 B`) and `Q8_0` (`22884ba7a864c89f335153c8499657fb`, `1,646,572,320 B`) `.dvc` pointers are pushed to FPT S3 (`s3://dcmw-dvc/data-centric-ml-workflow/dvc`), verified by a clean `dvc pull` matching all 32 MD5 characters, and are **byte-identical** to the Kaggle `#63`/`#89` evaluated artifacts.
- **Paired 3-seed check (Issue #89)**: same MD5-identical artifacts (`0d2238a7…` / `4ea342a8…` / `22884ba7…`), seeds 42/43/44 (seed 42 reproduces the table above), per-turn win score averaged over seeds (win 1, tie 0.5), paired bootstrap and exact McNemar on majority-of-seeds wins. Raw outcomes and report are in `2tsoftwareapp/vitext` `examples/vn-groupchat-mvp/eval/v1.1.0-quant-paired-89*.json`.

| Comparison | Δ win-rate (paired 95% CI) | McNemar p | Result |
| :--- | :--- | ---: | :--- |
| `Q5_K_M` − `Q4_K_M` | +6.20 pp `[+2.56, +9.84]` | 0.024 | significant |
| `Q8_0` − `Q4_K_M` | +8.29 pp `[+4.57, +12.09]` | 0.020 | significant |
| `Q8_0` − `Q5_K_M` | +2.09 pp `[-0.85, +5.12]` | 0.86 | not significant |

  Mean win-rate over seeds: `Q4_K_M` 71.47%, `Q5_K_M` 77.67%, `Q8_0` 79.77%; worst p95 426.7 / 519.7 / 589.6 ms. Both comparisons against `Q4_K_M` still pass with a Holm correction. The metric is the lexical/quality heuristic, not a human judgment.
- **Default policy**: for T4 GPU serving in `2tsoftwareapp/vitext`, the default quantization is now **`Q5_K_M`** (the smallest quant that beats `Q4_K_M` and is not significantly beaten by a larger one; `vitext/params.yaml` `deploy.quantization`, `Modelfile`, `MODEL_CARD.md`, `deploy_manifest.json`, `build_provenance.json`, `dvc.lock`, and `LEADERBOARD.md` all point to `Q5_K_M` as of Issue #88). The framework's neutral default in `scripts/common/default_params.yaml` stays `Q4_K_M`. On the measured CPU-only Xeon host even `Q4_K_M` exceeds the `1500 ms` gate (`1505–1653 ms`), so no quantization passes the CPU latency gate.


## GGUF smoke check

CI compares the published Modelfile and build metadata against the packaging code, parameters, and KEEP report. On `main` pushes and manual runs of `main`, CI also pulls the GGUF and checks its MD5 when `DVC_REMOTE_URL` is configured. CI does not start Ollama or run the latency benchmark.

On a host with DVC access and a running Ollama server, verify the file and run one turn from the repository root. Install the dev dependencies to read the DVC pointer on Linux or macOS.

```bash
deploy=<project>/deploy/v1.1.0-unsloth
gguf="$deploy/vn-groupchat-mvp-Q4_K_M.gguf"
dvc pull "$gguf.dvc" &&
  python3 -m scripts.check_gguf_checksum "$gguf.dvc" &&
  ollama create vn-groupchat-mvp-smoke -f "$deploy/Modelfile" &&
  python3 -m scripts.deployer demo --backend ollama --model-name vn-groupchat-mvp-smoke \
    --tone informal --context "An: Nhóm mình gặp ở cổng lúc 18h nhé." \
    --question "Mấy giờ tập trung?"
```

Confirm that the JSON response contains a short Vietnamese reply that uses the time from the prompt. The `demo` subcommand runs one inference request.

## Backend Notes
- `convert_and_quantize.sh` requires a **merged Hugging Face checkpoint** (exported from `--backend unsloth`, e.g. via `--save-merged-dir` or `model.save_pretrained_merged(..., save_method="merged_16bit")`). The generated script checks for incompatible TF-IDF baseline or unmerged LoRA adapter checkpoints before calling `convert_hf_to_gguf.py`.
- `--backend ollama` calls Ollama's `/api/chat` (`OLLAMA_HOST`, default `127.0.0.1:11434`) with exactly the trainer's chat messages, plus `options.seed` (default 42), `temperature` 0.4 and `num_predict` 128: `build_system_prompt(tone)` as the system message and `Ngữ cảnh: …\nCâu hỏi: …` as the user message, so `--tone formal|informal|teencode` reaches the model the same way it did in SFT. The per-request system message replaces the Modelfile `SYSTEM`, which is the untoned `DEFAULT_SYSTEM_PROMPT` for plain `ollama run`.
- The generated `Modelfile` carries an explicit Qwen2.5 ChatML `TEMPLATE` and `<|im_start|>`/`<|im_end|>` stops. Without it Ollama `0.40.21` falls back to `TEMPLATE {{ .Prompt }}` for this GGUF and silently drops the system prompt.
- `convert_and_quantize.sh` converts transformers-5 exports (list-valued `extra_special_tokens`) through a symlinked staging copy with a normalized `tokenizer_config.json`, because the pinned llama.cpp converter uses transformers<5. The checkpoint itself is not modified.
- `--backend llama-cli` starts a new `llama-cli` process per request (model load included in latency) and strips its `[end of text]` marker.
- `--backend local` runs the lightweight TF-IDF baseline checkpoint for fast local/CI demos and records `"model_type": "baseline-tfidf-lookup"` in `latency_report.json` (while `--backend ollama` and `--backend llama-cli` record `"gguf-ollama"` and `"gguf-llama-cli"`).
- `latency_report.json` records `hardware` (`machine`, `cpu`, `cpu_count`, `accelerator`, `ram_gb`) alongside `p50_ms`, `p95_ms`, `mean_ms`, and `passed_gate`.

## Rules
- Measure latency directly on the actual target stack before reporting numbers.
- Enforce reply length constraints (`max_reply_chars = 300`) at the inference boundary.
- Never overwrite or mutate the original kept checkpoint.

## Output
- Packaging artifacts (`Modelfile`, `convert_and_quantize.sh`, `deploy_manifest.json`)
- Measured latency report (`latency_report.json` with `backend`, `model_type`, `p50_ms`, `p95_ms`, `mean_ms`, `passed_gate`, and `platform`)
- Runnable demo CLI
