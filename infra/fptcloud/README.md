# FPT Cloud Infrastructure (Prepaid)

Scripts and configuration for using **FPT Cloud Prepaid** services with this repo:

1. **FPT Object Storage (S3-compatible)** as the shared **DVC remote** (`#21`).
2. **FPT Cloud General Instance (CPU)** for **GGUF quantization (`llama.cpp`)** and **Ollama inference benchmarking / demo** (`#24`).

> **Note on GPU training (`#22`):** FPT Cloud Console currently restricts GPU Instances and Managed GPU Clusters to Postpaid accounts. Run `--backend unsloth` GPU fine-tuning on Colab / Kaggle / RunPod, push the merged checkpoint via DVC to FPT Object Storage, then pull and benchmark on the FPT Cloud CPU instance.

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
   # Add --persist-creds if you want credentials saved in .dvc/config.local
   ```
4. Push/pull artifacts:
   ```bash
   dvc push
   dvc pull
   ```
5. Set GitHub Actions repository secrets so `.github/workflows/ci.yml` can pull from FPT Object Storage:
   - `DVC_REMOTE_URL` = `s3://<bucket>/data-centric-ml-workflow/dvc`
   - `DVC_REMOTE_ENDPOINT_URL` = `https://s3-han02.fptcloud.com` (your bucket endpoint)
   - `DVC_REMOTE_REGION` = *(optional, if required by endpoint)*
   - `AWS_ACCESS_KEY_ID` = `<your-access-key>`
   - `AWS_SECRET_ACCESS_KEY` = `<your-secret-key>`

---

## 2. FPT Cloud CPU Instance for GGUF & Ollama (`#24`)

Recommended VM sizing on FPT Cloud (**Compute Engine → Create Instance → General Instance**, Prepaid):
- **OS:** Ubuntu 22.04 LTS or 24.04 LTS
- **CPU / RAM:** 4–8 vCPU, 8–16 GB RAM (enough for 1.5B–3B F16 → `Q4_K_M` conversion and `< 1.5s` CPU inference)
- **Disk:** 50 GB SSD

On the VM:
```bash
git clone <your-repo-url>
cd data-centric-ml-workflow

# 1. Install build tools, Python venv + dvc[s3], llama.cpp (llama-quantize), and Ollama
./infra/fptcloud/setup_cpu_host.sh

# 2. Activate venv and configure FPT Object Storage DVC remote
source .venv/bin/activate
cp infra/fptcloud/.env.example infra/fptcloud/.env
# Edit infra/fptcloud/.env with your bucket, endpoint, keys, and CHECKPOINT_DIR
./infra/fptcloud/configure_dvc_remote.sh --env-file infra/fptcloud/.env --persist-creds

# 3. Pull merged HF checkpoint from DVC, quantize to GGUF, register in Ollama, and benchmark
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
