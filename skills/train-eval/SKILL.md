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
  --data-dir <project>/versions/v1.0.0 \
  --output-dir <project>/models/v1.0.0-baseline \
  --backend baseline \
  --seed 42
```

Run from the repo root and pass `--output-dir` / `--save-merged-dir` as repo-relative paths (as above, not `/kaggle/working/...`): `checkpoint_meta.json` records `merged_checkpoint_dir` verbatim, and `scripts.deployer package` uses it to accept the adapter's eval report as the KEEP gate for the merged checkpoint.

For GPU QLoRA fine-tuning on an NVIDIA CUDA host (Colab, Kaggle, RunPod, or local CUDA GPU):

```bash
# On a fresh CUDA host:
python3 -m pip install -r requirements-train.txt
# Alternative set for trl 1.15 (resolver-checked; Kaggle ORPO run #61 confirms trl 1.15.0 only):
# python3 -m pip install -r requirements-train-trl115.txt   # or: pip install -e '.[train-trl115]'
# Use the default set for SFT; SFT on the trl 1.15 set has not been run on a GPU.
# On Kaggle (Python 3.13 + preinstalled PyTorch+CUDA), keep the system PyTorch to avoid
# building xformers from source:
# python3 -m pip install -q --no-deps unsloth unsloth_zoo
# python3 -m pip install -q bitsandbytes peft trl accelerate datasets sentencepiece protobuf cut_cross_entropy tyro msgspec hf_transfer

# Pin CUDA_VISIBLE_DEVICES=0 on multi-GPU hosts (e.g., Kaggle T4 x2) so Unsloth runs single-GPU.
CUDA_VISIBLE_DEVICES=0 python3 -m scripts.trainer \
  --data-dir <project>/versions/v1.1.0 \
  --output-dir <project>/models/v1.1.0-unsloth \
  --save-merged-dir <project>/models/v1.1.0-unsloth-merged \
  --backend unsloth \
  --base-model Qwen/Qwen2.5-1.5B-Instruct \
  --epochs 3 \
  --learning-rate 2e-4 \
  --lora-r 16 \
  --max-seq-length 512 \
  --seed 42

CUDA_VISIBLE_DEVICES=0 python3 -m scripts.evaluator \
  --checkpoint <project>/models/v1.1.0-unsloth \
  --baseline-checkpoint <project>/models/v1.1.0-baseline \
  --test <project>/versions/v1.1.0/test.jsonl \
  --output <project>/eval/v1.1.0-unsloth-eval.json \
  --max-p95-latency-ms 1500 \
  --min-win-rate 0.55
```

`checkpoint_meta.json` automatically records `hardware` (platform, CUDA GPU name, GPU count, total/peak VRAM), `packages` (installed `trl`, `unsloth`, `transformers`, `peft`, and `torch` versions; missing packages are `null`), `trainer_import_source` (the imported trainer class module), and `merged_checkpoint_dir` alongside hyperparameters. `SFTConfig` automatically selects `fp16` on Turing GPUs (Tesla T4) vs `bf16` on Ampere+ GPUs via `is_bfloat16_supported()`. Track and push GPU checkpoints via DVC (`dvc add <project>/models/v1.1.0-unsloth <project>/models/v1.1.0-unsloth-merged`, commit the generated `.dvc` files, then `dvc push`) rather than committing model weights to Git.

**Verified Tesla T4 reference run (`<project>/eval/v1.1.0-unsloth-eval.json`; Kaggle batch rerun at code `acad515`, the checkpoint tracked in DVC as `models/v1.1.0-unsloth*.dvc`):**
- Hardware: Kaggle `Tesla T4` (`14.56 GB` VRAM, peak `5.49 GB`), training `516.4s` (3 epochs / 378 steps); the 16-bit merge and frozen-test evaluation run after training and are not included in that number.
- Frozen `v1.1.0` test set (`215` turns, `frozen_test_verified: true`): `mean_quality_score=0.8978` (+0.0346 vs baseline `0.8632`), `mean_token_f1=0.4011` (+0.0774 vs `0.3236`), `empty_rate=0.0`, `off_topic_rate=0.0`, `dup_rate=0.0` (vs baseline `0.0372`), `latency_p50_ms=789.0`, `latency_p95_ms=981.7`, pairwise bridge win-rate `74.19%` (`152W / 48L / 15T`) → **`KEEP`**. (An earlier unsaved interactive run scored `0.8985` / `0.3961` / p95 `950.2ms` / `149W / 45L / 21T`; its weights were not kept.)

Continue-train on a newer data version with a replay buffer:

```bash
python3 -m scripts.trainer \
  --data-dir <project>/versions/v1.1.0 \
  --output-dir <project>/models/v1.1.0-candidate \
  --previous-checkpoint <project>/models/v1.0.0-baseline \
  --replay-ratio 0.1 \
  --backend baseline
```

Evaluate on the frozen test set (with optional `--baseline-checkpoint` for a bridge run):

```bash
python3 -m scripts.evaluator \
  --checkpoint <project>/models/v1.0.0-baseline \
  --test <project>/versions/v1.0.0/test.jsonl \
  --output <project>/eval/v1.0.0-eval.json \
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

## Pairwise judge and human spot-check

The automated bridge gate uses the larger `0.6 × quality_score + 0.4 × token_F1` per turn. Absolute differences at or below 0.01 are ties. Candidate win-rate is `(wins + 0.5 × ties) / turns`. The heuristic threshold stays at 55%. Judge agreement is audit evidence and does not change the automated decision.

For a full audit, use a separate instruction model installed on the Ollama server as `--judge <ollama-model>` in the bridge command. Keep the frozen test, the incumbent checkpoint and the inference seed fixed. Use `--pairwise-details` to export both replies and heuristic outcomes when you do not have a judge. These options add the test prompts and model replies to the report. Keep the detailed report outside Git (`*-pairwise*.json` and `*-judge*.json` are gitignored by default; use `git add -f` only for reviewed evidence artifacts cleared for release). Commit aggregate counts and selected examples cleared for release.

For example, after restoring the benchmark artifacts and importing the GGUF into Ollama:

```bash
mvp=<project>
python3 -m scripts.evaluator \
  --checkpoint "$mvp/deploy/v1.1.0-unsloth/vn-groupchat-mvp-Q4_K_M.gguf" \
  --infer-backend ollama --model-name vn-groupchat-mvp --dataset-version 1.1.0 \
  --baseline-checkpoint "$mvp/models/v1.1.0-baseline" \
  --test "$mvp/versions/v1.1.0/test.jsonl" --seed 42 \
  --judge "$JUDGE_MODEL" --output /tmp/v1.1.0-judge-audit.json
```

The judge sees the replies in both orders. Identical replies are ties. When swapping the order changes the verdict, the report records `order_sensitive` (and maps `debiased_outcome` to `tie` so position-inconsistent turns are never counted as a one-sided win). Invalid verdicts (`invalid`) and transport-aborted turns (`not_judged`) are recorded in `agreement_by_heuristic` and excluded from `judged_turns`, `agreement_rate`, `debiased_agreement_rate`, `order_sensitive_rate`, and `debiased_win_rate`. A server error stops judging and records `not_judged` for the remaining turns.

To re-judge committed `pairwise_details` with a stronger Ollama model (without copying frozen-test prompts/replies into the output JSON), compare two judges, or run a balanced round-robin blind human calibration (`>= 40` turns) with Cohen's κ (note: `*-judge*.json` is gitignored by default, so name committed verdict-only outputs `*-verdicts.json` or stage with `git add -f`; store blind human labels in a persistent local directory outside Git rather than `/tmp`; and re-run `rejudge` for legacy 7B JSONs that lacked per-turn `heuristic` fields before comparing):

```bash
python3 -m scripts.evaluator.judge_audit rejudge \
  --input <project>/eval/<run>-pairwise.json --model qwen2.5:14b \
  --output <project>/eval/<run>-judge-14b-verdicts.json

python3 -m scripts.evaluator.judge_audit compare \
  --judge-a <project>/eval/<run>-judge-7b-verdicts.json \
  --judge-b <project>/eval/<run>-judge-14b-verdicts.json

python3 -m scripts.evaluator.judge_audit sample-calibration \
  --input <project>/eval/<run>-pairwise.json --count 45 --seed 42 \
  --output-blind .local-audit/calibration-blind.jsonl \
  --output-key <project>/eval/calibration-key.json

python3 -m scripts.evaluator.judge_audit calibrate \
  --labels .local-audit/calibration-blind.jsonl --key <project>/eval/calibration-key.json \
  --judge 7b=<project>/eval/<run>-judge-7b-verdicts.json \
  --judge 14b=<project>/eval/<run>-judge-14b-verdicts.json
```

The `off_topic_rate` guardrail detects low lexical overlap. It can pass a reply that repeats on-topic terms while inventing an address or claiming to have placed an order. Check those errors against the prompt with the judge and human review. Keep the lexical floor for comparison with previous reports.

Before promoting a checkpoint, sort frozen rows by ID within each tone and select 8 evenly spaced rows per tone, including the first and last row. For a bucket of size `n`, use zero-based offsets `floor(i × (n - 1) / 7)` for `i = 0…7`. Take every row when a tone has fewer than 8. Hide model identities while reviewing both replies. Grade Vietnamese fluency, relevance, tone, and grounding, including unsupported claims about actions. Escalate unsupported confirmations before promotion. Save the completed `<project>/eval/SPOT_CHECK_TEMPLATE.md` (spot-check template) as `<checkpoint>-spot-check.md` alongside the evaluation report.

## Provenance & Frozen Test Note
- `scripts/run_e2e.py --bridge` exercises the full 2-version bridge loop end-to-end (`v(N)` → `v(N+1)` with `--frozen-test` → continue-train with `train.replay_ratio` from `params.yaml` → pairwise `--baseline-checkpoint` evaluation with `evaluate.min_bridge_win_rate >= 0.55` → Keep/Discard recorded in `CHANGELOG.md`).
- `checkpoint_meta.json` records `code_version` (short Git SHA) alongside `dataset_version`, hyperparameters, `replay_ratio`, `replay_samples`, `previous_checkpoint`, and artifact files.
- Evaluation reports record `test_sha256` (raw bytes SHA-256 of `--test`), `frozen_test_verified`, and `frozen_test_source` (canonical manifest path when verification used one). For `--infer-backend ollama|llama-cli`, the evaluator runs one unmeasured warm-up predict before timing the test turns.
- **Committed MVP baseline status:** Under the strict MVP gate (`max_dup_rate=0.03`), `<project>/eval/v1.0.0-eval.json` evaluates `v1.0.0-baseline` as **`DISCARD`** (`dup_rate=0.0769 > 0.03`, `mean_quality_score=0.8678`, `latency_p95_ms` is a few ms wall-clock per run), demonstrating fail-closed promotion gating until replaced by a GPU `--backend unsloth` model.
- Manual release check (not enforced in `EvalConfig`): `<project>/eval/v1.0.0-eval.json` evaluates on the 91-turn MVP test split in `v1.0.0`; before a production release, manually confirm the frozen test set has at least 200 turns per `<project>/README.md`.

## Output
- Model checkpoint directory (`model.json` or LoRA adapter + `checkpoint_meta.json`, plus optional `trainer_log.jsonl` for Unsloth runs)
- Evaluation report JSON (`test_sha256`, `frozen_test_verified`, `frozen_test_source`, `metrics`, optional `bridge` with `win_rate_ci95`, `quality_delta_ci95`, `token_f1_delta_ci95`, `bootstrap_resamples`, `bootstrap_seed`, and `by_tone`, plus `promotion` decision)
- Run leaderboard entry in `<project>/eval/runs.jsonl` and `<project>/eval/LEADERBOARD.md` updated via `python3 -m scripts.leaderboard record` (mandatory for every training PR, including `DISCARD` runs; never push `DISCARD` weights to DVC)

## Bootstrap CI & Proposed Gate Policy
- Every bridge evaluation computes deterministic paired bootstrap 95% CIs (`1000` resamples, `seed=42` or `--seed`) for win-rate, quality delta, and token-F1 delta, plus a per-tone breakdown (`bridge.by_tone`).
- Record `win_rate_ci95` in `CHANGELOG.md` alongside the point estimate.
- **Proposed promotion gate** (do not silently change `params.yaml` defaults without explicit sign-off): require `candidate_win_rate >= 0.55` AND `win_rate_ci95[0] >= 0.50`, in-session latency comparison, passing guardrails, and (once debiased pairwise judge calibration against human labels reaches `κ >= 0.4`) a passing judge secondary audit.

## Persisting training artifacts (KEEP and DISCARD)

Every GPU (`--backend unsloth`) run must persist its training metadata (`lora_r`, `lora_alpha`, `replay_ratio`, `replay_samples`, `train_samples`, `seed`, `code_version`, `training_time_sec`, `train_loss`, `train_loss_history`, `val_loss`, `val_loss_history`, and `hardware` including `peak_vram_gb`) so runs remain comparable even when discarded:

- Pass `--meta-output <project>/eval/<run>-train-meta.json` to `python3 -m scripts.trainer` to write the compact metadata JSON directly into `eval/` alongside `checkpoint_meta.json`.
- **On `KEEP`**: run `dvc add` + `dvc push` on the checkpoint (and merged checkpoint if exported), and commit both the `.dvc` pointer and `eval/<run>-train-meta.json`.
- **On `DISCARD`**: do **not** push model weights to DVC; still commit the compact `eval/<run>-train-meta.json` and `eval/<run>-eval.json` and record the decision in `CHANGELOG.md`.
- Raw `trainer_log.jsonl` files are gitignored by default; track them with DVC if full step-level logs are needed.

## Validation split policy (val_loss & early stopping)
- Never run early stopping or draw overfitting conclusions on a small nominal split (such as `v1.2.0/val.jsonl` with 6 turns).
- For every GPU (`--backend unsloth`) run, pass `--val <project>/versions/v1.1.0/val.jsonl` (`216` stratified turns, or a `v1.3.0+` val split with `>= 200` turns disjoint from frozen test).
- `scripts/trainer` enables `eval_strategy="epoch"` when validation data is present and warns (or fails with `--strict-val`) if validation size is below `--min-val-samples` (`50`).
- Pass `--early-stopping-patience <N>` (e.g. `1` or `2`, Unsloth backend only) to restore the best `val_loss` epoch (`load_best_model_at_end=True`); it fails closed when validation size is below `max(min_val_samples, 200)`. When active, `checkpoint_meta.json` records `early_stopping_patience`, `best_epoch`, `val_loss` (of the restored best epoch), and `final_val_loss` (of the final epoch; note `train_loss` remains the HF average across all executed steps).

## Continue-training the curated v1.2.0 batch

Use the `<project>/versions/v1.2.0/manifest.json` (v1.2.0 snapshot) on a CUDA host with the `train_gpu_v120` settings in `params.yaml`. Pass the published `v1.1.0-unsloth` adapter to both `--previous-checkpoint` and `--baseline-checkpoint`. Because `v1.2.0` is a 21-turn training delta batch, explicitly pass `--replay-ratio 1.0` from `train_gpu_v120.replay_ratio` (yielding `21` replay rows from `v1.1.0-unsloth/replay_buffer.jsonl` for `42` effective rows) rather than relying on the CLI default `0.10` (`2` replay rows):

```bash
python3 - <<'PY'
import subprocess, sys, yaml
cfg = yaml.safe_load(open("params.yaml"))["train_gpu_v120"]
subprocess.run([
    sys.executable, "-m", "scripts.trainer",
    "--backend", cfg["backend"],
    "--base-model", cfg["base_model"],
    "--data-dir", "<project>/versions/v1.2.0",
    "--output-dir", cfg["output_dir"],
    "--previous-checkpoint", cfg["previous_checkpoint"],
    "--replay-ratio", str(cfg["replay_ratio"]),
    "--epochs", str(cfg["epochs"]),
    "--learning-rate", str(cfg["learning_rate"]),
    "--lora-r", str(cfg["lora_r"]),
    "--max-seq-length", str(cfg["max_seq_length"]),
    "--seed", str(cfg["seed"]),
], check=True)
subprocess.run([
    sys.executable, "-m", "scripts.evaluator",
    "--checkpoint", cfg["output_dir"],
    "--baseline-checkpoint", cfg["previous_checkpoint"],
    "--test", "<project>/versions/v1.1.0/test.jsonl",
    "--pairwise-details", "--no-fail-on-discard",
    "--output", "<project>/eval/v1.2.0-unsloth-eval.json",
], check=True)
PY
```

Note that `versions/v1.2.0/val.jsonl` (6 turns, 2 per tone) is nominal/sanity-only and should not be used for early stopping; evaluate both checkpoints on frozen `versions/v1.1.0/test.jsonl` and record the result (plus training metadata even on `DISCARD`) in the dataset changelog. Review the before/after examples against `<project>/scored/ERROR_ANALYSIS.md` (ERROR_ANALYSIS.md) and `<project>/eval/v1.1.0-unsloth-gguf-q4_k_m-ollama-mac-pairwise.json` (v1.1.0-unsloth-gguf-q4_k_m-ollama-mac-pairwise.json) before promoting.

### Replay ratio sizing (`target_count` & buffer cap)

`_select_replay_records` returns `0` rows when `replay_ratio == 0.0`, and otherwise draws `min(max(1, round(N * replay_ratio)), len(candidates))` replay rows (with a floor of `1` whenever `replay_ratio > 0` and at least one candidate remains, using Python's round-half-to-even e.g. `round(21 * 0.5) == 10`). Here `N` is the current training split size and `candidates` are the previous checkpoint's `replay_buffer.jsonl` rows **after excluding any rows whose ID or normalized reply already appear in the current train/val split**. Ratios `> 1.0` (e.g. `2.0`) are supported for small delta batches and automatically cap at `len(candidates)`.

Illustrative sizing assuming **1,008 non-overlapping candidates** after deduplication (when merging prior `v1.1.0` data directly into `v1.3.0`, overlapping rows are filtered out first, so always record the actual `replay_samples` from `checkpoint_meta.json` on every sweep run):

| `replay_ratio` | Delta batch `N = 21` (1,008 non-overlapping candidates) | Full batch `N = 1000` (1,008 non-overlapping candidates) |
| ---: | ---: | ---: |
| `0.00` | `0` replay (`21` total) | `0` replay (`1000` total) |
| `0.25` | `5` replay (`26` total) | `250` replay (`1250` total) |
| `0.50` | `10` replay (`31` total) | `500` replay (`1500` total) |
| `1.00` | `21` replay (`42` total) | `1000` replay (`2000` total) |
| `2.00` | `42` replay (`63` total) | `1008` replay (capped by candidates; `2008` total) |

## Automated Kaggle T4 train + eval loop (`scripts.kaggle_train`)

Use `python3 -m scripts.kaggle_train` to run the full Unsloth train + frozen-test eval loop on Kaggle T4 without hand-editing notebooks.

### 1. One-command local push, poll, and artifact download

Requires `~/.kaggle/kaggle.json` (`chmod 600`) locally and `kaggle` CLI installed (`pip install kaggle`). Optional S3/FPT DVC credentials (`DVC_REMOTE_URL`, `DVC_S3_ENDPOINT_URL`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`) must be configured as **Kaggle UserSecrets** on your Kaggle account — never committed to git. For kernels pushed via `kaggle kernels push`, attach those UserSecrets to the kernel once in the Kaggle UI (Add-ons → Secrets) so batch runs can access them.

`scripts.kaggle_train` installs the framework package at `--framework-sha` (`pip install git+...@<sha>`) and clones the downstream project repository (`--project-repo-url` + `--project-sha`, using runtime Kaggle UserSecret `GITHUB_TOKEN` if the project repo is private) into `/tmp/dcmw-project`. It intentionally derives `output_dir` from `--run-id` (and omits `save_merged_dir` unless passed explicitly) so sweep/smoke runs never overwrite a promoted incumbent checkpoint. If neither `--incumbent-checkpoint` nor `previous_checkpoint` is set, evaluation runs standalone against absolute gates without bridge comparison; pass `--incumbent-checkpoint` for pairwise bridge promotion. Before deleting `/tmp/dcmw-project`, the kernel exports `<run_id>-eval.json` and `<run_id>-train-meta.json` to `/kaggle/working/`, and when `promotion.decision == "KEEP"` (or `--export-adapter` is passed), also exports the LoRA adapter directory to `/kaggle/working/<run_id>/` (stripping intermediate `checkpoint-*` / optimizer state). Downloaded outputs land in `kaggle-output/<run_id>/`: copy the two JSON files into `<project>/eval/`, and on `KEEP` move `kaggle-output/<run_id>/<run_id>/` to `<project>/models/<run_id>/` before running `dvc add` + `dvc push`.

```bash
# Full run using params.yaml [train_gpu] + overrides:
python3 -m scripts.kaggle_train push \
  --run-id v1.3.0-unsloth \
  --params-section train_gpu \
  --data-dir <project>/versions/v1.3.0 \
  --kaggle-username "$KAGGLE_USERNAME" \
  --kernel-slug dcmw-train-eval

# Fast smoke run (1 epoch, 20 test turns; ~10-15 min on T4):
python3 -m scripts.kaggle_train push \
  --run-id v1.1.0-unsloth-smoke \
  --params-section train_gpu \
  --epochs 1 --eval-subset 20 \
  --kaggle-username "$KAGGLE_USERNAME" \
  --kernel-slug dcmw-train-eval-smoke
```

Or trigger via GitHub Actions **`Kaggle T4 Train & Eval`** (`workflow_dispatch` in `.github/workflows/kaggle-train.yml`, using repository secrets `KAGGLE_USERNAME` and `KAGGLE_KEY`; PR CI never blocks on Kaggle GPU).

### 2. Interactive fallback when Kaggle stays `QUEUED`

If `kaggle kernels status` stays `QUEUED` longer than `--queue-timeout-sec` (default `900s`), `scripts.kaggle_train push` exits with code `2` and points to `.kaggle-build/<slug>/kernel_entry.py`:

1. Package locally without pushing (if needed):
   ```bash
   python3 -m scripts.kaggle_train package \
     --run-id v1.1.0-unsloth-smoke --epochs 1 --eval-subset 20 \
     --kaggle-username "$KAGGLE_USERNAME" --kernel-slug dcmw-train-eval-smoke
   ```
2. Open `https://www.kaggle.com/code/<username>/<slug>`, enable **Accelerator: GPU T4 x2** and **Internet ON**, and attach your DVC UserSecrets (if pulling incumbent from S3).
3. Run `.kaggle-build/<slug>/kernel_entry.py` in a cell and wait for `KAGGLE_TRAIN_DONE`.
4. Download `/kaggle/working/<run_id>-eval.json` and `/kaggle/working/<run_id>-train-meta.json` into `<project>/eval/`, then record the row via `python3 -m scripts.leaderboard record`.

### 3. Kaggle T4 quota & limits
- **Weekly GPU quota**: 30 hours / week across all T4 / P100 sessions (stop interactive Draft Sessions immediately after copying outputs).
- **Single-session cap**: 12 hours max runtime; `/kaggle/working` limit is 20 GB (do not keep multiple unmerged 16-bit checkpoints on disk).
- **Concurrency**: at most 1–2 active GPU sessions; batch commits can queue for hours during peak times (use the interactive fallback above).

## Preference alignment after SFT (ORPO / DPO, `scripts.trainer.preference`)

Run only after an SFT checkpoint has been promoted. Pairs come from **train/val turns only** (never frozen-test prompts):

```bash
# 1) Build pairs: chosen = reference reply, rejected = incumbent reply on train/val turns.
#    --exclude drops any id/normalized (context, question) present in the frozen test.
#    --judge (optional) MUST be a chosen-vs-rejected verdict JSON evaluated on those same train/val
#    turns (with reference as baseline_reply and incumbent as candidate_reply), NOT a frozen-test
#    audit file; zero ID overlap fails closed. Fails if fewer than --min-pairs (default 200) survive.
python3 -m scripts.trainer.preference build \
  --replies <project>/eval/<run>-train-val-replies.jsonl \
  --exclude <project>/versions/v1.1.0/test.jsonl \
  --judge <project>/eval/<run>-train-val-ref-vs-incumbent-verdicts.json \
  --output <project>/preference/<run>-pairs.jsonl --stats-output <project>/preference/<run>-pairs-stats.json

# 2) Train on a CUDA host (Kaggle T4). ORPO is the default (lr=5e-5; sweep 2e-5..1e-4 for LoRA):
#    it needs no reference model, so it is correct when refining an SFT LoRA adapter.
python3 -m scripts.trainer.preference train \
  --pairs <project>/preference/<run>-pairs.jsonl \
  --previous-checkpoint <project>/models/<sft-run> --output-dir <project>/models/<run>-orpo
```

Evaluate the result against the incumbent SFT with `scripts.evaluator --baseline-checkpoint` on the frozen test, audit the false-confirmation / invented-detail groups before and after, and promote only on `KEEP` (commit meta + eval even on `DISCARD`). This stage does not replace SFT.
