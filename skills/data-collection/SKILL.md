---
name: data-collection
description: Collect or generate raw data for the defined task. Supports real sources, synthetic generation, and public datasets. Outputs raw data ready for processing.
---

# Data Collection Skill

## When to use
After the task and schema have been defined.

## Sources
- Real anonymized data (user-provided or scraped ethically)
- Synthetic generation (strong LLM + careful prompting)
- Public / open datasets (cleaned later)

## Steps
1. Confirm schema from the define stage.
2. Choose or combine sources.
3. Collect or generate raw samples.
4. Basic validation (format, required fields present).
5. Save as JSONL (or agreed format) with provenance metadata.
6. Log collection stats (count, sources, date).

## Rules
- Never include PII without explicit anonymization.
- Record source and generation method for every batch.
- Prefer diversity over pure volume.

## Output
- Raw data path
- Collection report (volume, sources, issues)