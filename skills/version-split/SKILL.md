---
name: version-split
description: Version the scored dataset with DVC + Git, create immutable snapshot, changelog, and train/val/test splits. Ensures reproducibility.
---

# Version & Split Skill

## When to use
After `skills/quality-score` has produced a filtered, high-quality JSONL dataset.

## Implementation
Core versioning and splitting package: `scripts/versioner/` (pure Python stdlib, runnable as `python3 -m scripts.versioner`), paired with `params.yaml`, `dvc.yaml`, `dvc.lock`, and `.dvc/config` at the repo root.

## Reproducing the Full Pipeline with DVC
This section applies to a project that already has its own `dvc.yaml`; without one, run the stages from `docs/new-project.md`.

All tunable pipeline parameters live in `params.yaml`: `data`, `train`, `evaluate`, and `deploy` are tracked by `dvc.yaml` across all seven stages (`generate` → `clean` → `score` → `version_split` → `train` → `evaluate` → `deploy`), while `smoke_test` provides defaults for `scripts/run_e2e.py` (not tracked by DVC stages):

```bash
dvc dag
dvc repro
```

Changing a single DVC-tracked parameter in `params.yaml` (for example `data.threshold` or `evaluate.max_dup_rate`) re-runs only the affected downstream stages. The `evaluate` stage passes `--no-fail-on-discard` so `dvc repro` records `v<version>-eval.json` and logs any `DISCARD` decision clearly without aborting metric tracking; `deploy` honors `deploy.on_discard` (`allow-baseline` for local baseline benchmarking while still rejecting non-baseline `DISCARD` checkpoints, or `fail` to block all `DISCARD` checkpoints).

## CLI Usage

Create an initial semantic version (`v1.0.0`) with stratified `train`/`val`/`test` splits and a changelog entry:

```bash
python3 -m scripts.versioner \
  --input <project>/scored/scored_vn_groupchat.jsonl \
  --output-dir <project>/versions/v1.0.0 \
  --version 1.0.0 \
  --changelog <project>/CHANGELOG.md \
  --note "Initial MVP dataset (611 scored Vietnamese group-chat samples, threshold 0.85)" \
  --seed 42
```

Create a follow-up `MINOR` version (`v1.1.0`) while preserving the frozen test set from `v1.0.0`:

```bash
python3 -m scripts.versioner \
  --input <project>/scored/scored_vn_groupchat_v1_1.jsonl \
  --output-dir <project>/versions/v1.1.0 \
  --version 1.1.0 \
  --frozen-test <project>/versions/v1.0.0/test.jsonl \
  --changelog <project>/CHANGELOG.md \
  --note "Added new high-quality batch"
```

## DVC Remote Configuration
This framework repository ships no `dvc.yaml`, `dvc.lock` or `.dvc/config`; each project owns them (see `docs/new-project.md`). The commands below assume a project that has a remote named `localstore`; model checkpoints use `cache: true` and are restored with `dvc pull`. Small MVP artifacts (datasets, reports) use `cache: false` and stay in Git so tests run without credentials. To use a shared remote or move more data under DVC caching:

1. Install DVC with the backend extra you need (e.g., `pip install "dvc[s3,gs,ssh]"` for cloud/SSH remotes, or `pip install dvc` / `brew install dvc` for local storage).
2. Configure a persistent remote (avoid ephemeral `/tmp` paths). See `.dvc/config` for templates, or run one of:
   - S3: `dvc remote modify --local localstore url s3://your-bucket/data-centric-ml-workflow/dvc`
   - GCS: `dvc remote modify --local localstore url gs://your-bucket/data-centric-ml-workflow/dvc`
   - SSH: `dvc remote modify --local localstore url ssh://user@your-host/srv/dvc/data-centric-ml-workflow`
   - Persistent local directory: `dvc remote modify --local localstore url ~/dvc-storage/data-centric-ml-workflow`
3. Switch the relevant `outs` in `dvc.yaml` from `cache: false` to `cache: true` (after removing them from Git tracking with `git rm --cached ...`), or pass `--run-dvc` to `scripts.versioner` to invoke `dvc add <output-dir>`.
4. Run `dvc repro` and `dvc push` to sync versioned snapshots to remote storage.

## Rules
- Datasets are immutable once versioned (`scripts/versioner` refuses to overwrite an existing `manifest.json` or duplicate changelog header).
- Test set must stay frozen across `MINOR` and `PATCH` versions for fair model comparison.
- Zero leakage is enforced: `id` and normalized `reply` values must be disjoint across `train`, `val`, and `test`.
- For GPU runs, `KEEP` checkpoints are tracked via `dvc add` / `dvc push`; `DISCARD` runs must not push weights to DVC, but still commit compact training metadata (`eval/<run>-train-meta.json`) so `dvc.lock` stays clean and runs stay auditable.

## Output
- Versioned split directory (`train.jsonl`, `val.jsonl`, `test.jsonl`, `manifest.json` with SHA-256 checksums)
- Updated `CHANGELOG.md`
- Reproducible `dvc.yaml` pipeline and `.dvc/config` remote template
