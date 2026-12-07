# FPT Cloud Infrastructure (Prepaid)

Scripts and configuration for using **FPT Cloud Prepaid** services with this repo:

1. **FPT Object Storage (S3-compatible)** as the shared **DVC remote** (`#21`).
2. **FPT Cloud General Instance (CPU)** for **GGUF quantization (`llama.cpp`)** and **Ollama inference benchmarking / demo** (`#24`).

> **Note on GPU training (`#22`):** FPT Cloud Console currently restricts GPU Instances and Managed GPU Clusters to Postpaid accounts. Run `--backend unsloth` GPU fine-tuning on Colab / Kaggle / RunPod, track and push the merged checkpoint via DVC to FPT Object Storage, then pull and benchmark on the FPT Cloud CPU instance.

---

## 1. FPT Object Storage as Shared DVC Remote (`#21`)

1. In FPT Cloud Console → **Object Storage**, create a bucket (e.g. `ml-workflow-dvc`) and generate an **Access Key** + **Secret Key**. Note the S3 Endpoint URL (e.g. `https://s3-han02.fptcloud.com`).
2. Copy the env template and fill in your values (never commit `.env`):
   ```bash
   cp infra/fptcloud/.env.example infra/fptcloud/.env
   ```
3. Configure your local DVC remote (writes only to git-ignored `.dvc/config.local`):
   ```bash
   ./infra/fptcloud/configure_dvc_remote.sh --env-file infra/fptcloud/.env
   ```
4. Export S3 credentials in your shell and push/pull artifacts:
   ```bash
   export AWS_ACCESS_KEY_ID="<your-access-key>"
   export AWS_SECRET_ACCESS_KEY="<your-secret-key>"
   dvc push
   dvc pull
   ```
   *(Alternatively, on a single-user machine you may pass `--persist-creds` to `configure_dvc_remote.sh` to store credentials in `.dvc/config.local` with `chmod 600`; note that `.dvc/config.local` stores secrets in plaintext and should remain readable only by the operator.)*
5. Set GitHub Actions repository secrets so `.github/workflows/ci.yml` can pull from FPT Object Storage:
   - `DVC_REMOTE_URL` = `s3://<bucket>/data-centric-ml-workflow/dvc`
   - `DVC_REMOTE_ENDPOINT_URL` = `https://s3-han02.fptcloud.com` (your bucket endpoint)
   - `DVC_REMOTE_REGION` = *(optional, if required by endpoint)*
   - `AWS_ACCESS_KEY_ID` = `<your-access-key>`
   - `AWS_SECRET_ACCESS_KEY` = `<your-secret-key>`

---

## 2. Tracking the GPU Checkpoints in DVC (GPU Host Handoff)

`dvc.yaml` tracks the CPU baseline checkpoint (`models/v1.1.0-baseline`). The GPU run (`--backend unsloth`, see `skills/train-eval/SKILL.md`) produces two directories that are tracked as standalone `dvc add` outputs instead:

- `models/v1.1.0-unsloth`: the LoRA adapter plus `checkpoint_meta.json` (backend, hyper-params, GPU, `merged_checkpoint_dir`)
- `models/v1.1.0-unsloth-merged`: the merged 16-bit Hugging Face checkpoint written by `--save-merged-dir`, which is what `convert_and_quantize.sh` converts to GGUF

The promotion decision comes from evaluating the adapter on the frozen test set (`eval/v1.1.0-unsloth-eval.json`; do NOT overwrite `eval/v1.1.0-eval.json`, which is the DVC `evaluate` stage output for the baseline). The merged checkpoint is linked to that report through the adapter's `checkpoint_meta.json` (`merged_checkpoint_dir`).

```bash
# On the GPU host after training with --save-merged-dir and evaluating the adapter:
dvc add examples/vn-groupchat-mvp/models/v1.1.0-unsloth examples/vn-groupchat-mvp/models/v1.1.0-unsloth-merged
git add examples/vn-groupchat-mvp/models/v1.1.0-unsloth.dvc \
  examples/vn-groupchat-mvp/models/v1.1.0-unsloth-merged.dvc \
  examples/vn-groupchat-mvp/eval/v1.1.0-unsloth-eval.json
git commit -m "chore(models): track v1.1.0-unsloth adapter, merged checkpoint and eval report"
dvc push
git push
```

`deploy_and_benchmark.sh` passes the KEEP gate for the merged checkpoint through that lineage: `scripts.deployer package` accepts an eval report whose `checkpoint_dir` is an adapter whose `checkpoint_meta.json` names the target as `merged_checkpoint_dir` (recorded as `evaluated_adapter` in `deploy_manifest.json`). A DISCARD on the adapter still blocks the merged export, and an unrelated checkpoint is still a mismatch. `--pull` therefore pulls both the merged checkpoint (~3.1 GB) and the adapter (~86 MB).

**`v1.1.0-baseline` cache.** The original baseline cache (`md5 96acf8e9…dir`) was never pushed and cannot be restored byte-for-byte because `checkpoint_meta.json` carries a `created_at` timestamp. It was regenerated with `dvc repro deploy` (CPU, a few seconds; same `DISCARD` decision and quality metrics) and pushed to the FPT remote, so `dvc pull` now finds every `dvc.lock` output. If it is ever lost again, run `dvc repro deploy` (re-runs `train`, `evaluate` and `deploy`), `dvc push`, then commit `dvc.lock` together with the changed outputs (`eval/v1.1.0-eval.json`, `deploy/v1.1.0/*`); otherwise a fresh clone still asks for the old md5.

`scripts/check_dvc_lock.py` (CI) treats outputs of these standalone `.dvc` files like `cache: true` stage outputs: `not in cache` on a fresh clone is expected, any other change still fails.

**Path-style addressing:** FPT Object Storage needs path-style S3 requests, and DVC 3.67 rejects `addressing_style` in `.dvc/config.local`. Set it in the AWS config file that DVC's S3 client reads. A repo-specific file keeps other tools on the machine unaffected:

```bash
mkdir -p ~/.aws
printf '[default]\ns3 =\n    addressing_style = path\n' > ~/.aws/fpt-dvc.config
export AWS_CONFIG_FILE=~/.aws/fpt-dvc.config   # or add the same block to ~/.aws/config
```

---

## 3. FPT Cloud CPU Instance for GGUF & Ollama (`#24`)

Starting VM sizing estimate on FPT Cloud (**Compute Engine → Create Instance → General Instance**, Prepaid) — validate actual p95 latency against the `1500ms` gate using `deploy_and_benchmark.sh`:
- **OS:** Ubuntu 22.04 LTS or 24.04 LTS
- **CPU / RAM:** 4–8 vCPU, 8–16 GB RAM (starting estimate for 1.5B–3B F16 → `Q4_K_M` quantization and CPU Ollama inference)
- **Disk:** 50 GB SSD

On the VM:
```bash
git clone <your-repo-url>
cd data-centric-ml-workflow

# 1. Create your local env file (git-ignored)
cp infra/fptcloud/.env.example infra/fptcloud/.env
# Edit infra/fptcloud/.env with your bucket, endpoint, LLAMA_CPP_DIR / LLAMA_CPP_REF, and OLLAMA_HOST

# 2. Install build tools, Python venv + dvc[s3], pinned llama.cpp, and Ollama (configured with OLLAMA_HOST)
./infra/fptcloud/setup_cpu_host.sh --env-file infra/fptcloud/.env

# 3. Activate venv, configure FPT Object Storage DVC remote, and export S3 credentials
source .venv/bin/activate
./infra/fptcloud/configure_dvc_remote.sh --env-file infra/fptcloud/.env
export AWS_ACCESS_KEY_ID="<your-access-key>"
export AWS_SECRET_ACCESS_KEY="<your-secret-key>"

# 4. Pull DVC-tracked merged checkpoint, run KEEP-gated packaging + GGUF/Ollama registration, and enforce p95 latency gate
# Outputs are written to git-ignored `infra/fptcloud/out/<version>/` so DVC-tracked deploy outputs stay clean.
./infra/fptcloud/deploy_and_benchmark.sh --env-file infra/fptcloud/.env --pull
```

### Dry-run verification
All three scripts support `--dry-run` to validate arguments and preview commands without side effects:
```bash
FPT_S3_BUCKET=demo-bucket FPT_S3_ENDPOINT_URL=https://s3-han02.fptcloud.com \
  ./infra/fptcloud/configure_dvc_remote.sh --dry-run
./infra/fptcloud/setup_cpu_host.sh --dry-run
./infra/fptcloud/deploy_and_benchmark.sh --dry-run --pull
```
