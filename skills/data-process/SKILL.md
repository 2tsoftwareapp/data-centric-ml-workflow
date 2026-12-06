---
name: data-process
description: Clean, normalize, and prepare raw data for quality scoring. Handles encoding, deduplication, PII removal, and format standardization.
---

# Data Process Skill

## When to use
After raw data has been collected, before quality scoring.

## Common steps
1. Encoding normalization (e.g. Unicode NFC).
2. Remove or mask PII.
3. Deduplicate (exact + near-duplicate).
4. Fix formatting, missing fields, invalid values.
5. Language / domain filtering if needed.
6. Standardize to the defined schema.
7. Save cleaned dataset.

## Rules
- Keep a record of what was removed or changed.
- Do not invent labels or content.
- Output should be ready for scoring.

## Output
- Cleaned data path
- Processing report (dropped count, reasons, stats)