---
name: version-split
description: Version the scored dataset with DVC + Git, create immutable snapshot, changelog, and train/val/test splits. Ensures reproducibility.
---

# Version & Split Skill

## When to use
After quality scoring and filtering have produced a high-quality dataset.

## Steps
1. Confirm data is scored and filtered.
2. Initialize or update DVC tracking.
3. Create semantic version (MAJOR/MINOR/PATCH).
4. Write short changelog (what changed and why).
5. Create stratified or time-based train/val/test splits (no leakage).
6. Commit pointer files to Git + push data to remote storage.
7. Tag the version.

## Rules
- Datasets are immutable once versioned.
- Never edit a previous version in place.
- Test set must stay frozen for fair comparison across model versions.

## Output
- Version tag / commit
- Split paths
- Changelog entry
- DVC status