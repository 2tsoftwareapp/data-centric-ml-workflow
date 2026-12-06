---
name: version-split
description: Version the scored dataset with DVC + Git, create immutable snapshot, changelog, and train/val/test splits. Ensures reproducibility.
---

# Version & Split Skill

## When to use
After `skills/quality-score` has produced a filtered, high-quality JSONL dataset.

## Implementation
Core versioning and splitting package: `scripts/versioner/` (pure Python stdlib, runnable as `python3 -m scripts.versioner`), paired with `dvc.yaml` and `.dvc/config` at the repo root.

## CLI Usage

Create an initial semantic version (`v1.0.0`) with stratified `train`/`val`/`test` splits and a changelog entry:

```bash
python3 -m scripts.versioner \
  --input examples/vn-groupchat-mvp/scored/scored_vn_groupchat.jsonl \
  --output-dir examples/vn-groupchat-mvp/versions/v1.0.0 \
  --version 1.0.0 \
  --changelog examples/vn-groupchat-mvp/CHANGELOG.md \
  --note "Initial MVP dataset (602 scored Vietnamese group-chat samples, threshold 0.85)" \
  --seed 42
```

Create a follow-up `MINOR` version (`v1.1.0`) while preserving the frozen test set from `v1.0.0`:

```bash
python3 -m scripts.versioner \
  --input examples/vn-groupchat-mvp/scored/scored_vn_groupchat_v1_1.jsonl \
  --output-dir examples/vn-groupchat-mvp/versions/v1.1.0 \
  --version 1.1.0 \
  --frozen-test examples/vn-groupchat-mvp/versions/v1.0.0/test.jsonl \
  --changelog examples/vn-groupchat-mvp/CHANGELOG.md \
  --note "Added new high-quality batch"
```

Optional DVC tracking (when `dvc` is installed):
- Pass `--run-dvc` to invoke `dvc add <output-dir>` automatically.
- Or run `dvc repro` using the repo-root `dvc.yaml` pipeline and configure a remote in `.dvc/config`.

## Rules
- Datasets are immutable once versioned (`scripts/versioner` refuses to overwrite an existing `manifest.json` or duplicate changelog header).
- Test set must stay frozen across `MINOR` and `PATCH` versions for fair model comparison.
- Zero leakage is enforced: `id` and normalized `reply` values must be disjoint across `train`, `val`, and `test`.

## Output
- Versioned split directory (`train.jsonl`, `val.jsonl`, `test.jsonl`, `manifest.json` with SHA-256 checksums)
- Updated `CHANGELOG.md`
- Reproducible `dvc.yaml` pipeline and `.dvc/config` remote template
