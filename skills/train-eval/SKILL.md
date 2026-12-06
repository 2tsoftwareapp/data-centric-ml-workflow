---
name: train-eval
description: Train or continue-train a model on the versioned dataset, evaluate against the frozen test set, and decide whether the new version improves the target metric enough to keep.
---

# Train & Evaluate Skill

## When to use
After a new data version has been created and split.

## Steps
1. Load the correct data version (train/val/test).
2. Train from scratch or continue from previous checkpoint.
3. Use replay buffer if continuing training.
4. Evaluate on the frozen test set.
5. Run bridge evaluation (old model on new data, new model on old data).
6. Measure secondary metrics (latency if relevant).
7. Compare against previous best version.
8. Decide: Keep or Discard.

## Rules
- Only promote if the primary metric improves (or stays equal with clear secondary gains).
- Record full experiment metadata (data version, code version, hyperparameters, metrics).
- Prefer verification over assumption.

## Output
- Model checkpoint path
- Metrics comparison table
- Keep / Discard decision + reason
- Suggested next data improvements