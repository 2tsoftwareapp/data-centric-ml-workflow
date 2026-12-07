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

## 2. Tracking the Merged GPU Checkpoint in DVC (GPU Host Handoff)

`dvc.yaml` tracks the baseline checkpoint (`models/v1.1.0-baseline`), not an exported merged Hugging Face checkpoint (`models/<version>-merged`). Before running `deploy_and_benchmark.sh --pull` on the CPU VM, track and push your merged checkpoint and its `KEEP` evaluation report from the GPU training host:

```bash
# On the GPU host after `python3 -m scripts.trainer --backend unsloth ...` and evaluating the merged checkpoint
# into a dedicated report (do NOT overwrite `eval/v1.1.0-eval.json`, which is a DVC `evaluate` stage output):
python3 -m scripts.evaluator \
  --checkpoint examples/vn-groupchat-mvp/models/v1.1.0-merged \
  --test examples/vn-groupchat-mvp/versions/v1.1.0/test.jsonl \
  --output examples/vn-groupchat-mvp/eval/v1.1.0-merged-eval.json

dvc add examples/vn-groupchat-mvp/models/v1.1.0-merged
git add examples/vn-groupchat-mvp/models/v1.1.0-merged.dvc examples/vn-groupchat-mvp/eval/v1.1.0-merged-eval.json
git commit -m "chore(models): track v1.1.0-merged checkpoint and eval report"
dvc push
git push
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
