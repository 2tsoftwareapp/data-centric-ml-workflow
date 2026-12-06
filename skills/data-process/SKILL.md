---
name: data-process
description: Clean, normalize, and prepare raw data for quality scoring. Handles encoding, deduplication, PII removal, and format standardization.
---

# Data Process Skill

## When to use
After raw data has been collected (`skills/data-collection`), before running `skills/quality-score`.

## Implementation
Core cleaner package: `scripts/cleaner/` (pure Python stdlib, runnable as `python3 -m scripts.cleaner`).

### Processing steps enforced
1. **Schema enforcement** — validates dict records and required non-empty fields (`context`, `question`, `reply`), enforces reply length within `[4, 300]` characters (`reply_too_short` / `reply_too_long`), normalizes `input`/`prompt` and `output`/`response` aliases, and validates optional `tone` against `informal`, `formal`, `teencode` without inventing missing values.
2. **Unicode normalization** — converts text fields to Unicode NFC, strips C0 control and zero-width characters, and collapses repeated whitespace.
3. **PII masking** — masks emails (`[EMAIL]`), Vietnamese/international phone numbers (`[PHONE]`), and context-labeled 9 to 16 digit CCCD/CMND/bank account numbers (`CCCD`, `CMND`, `CMT`, `STK`, `số tài khoản`, `tài khoản`, `số thẻ` -> `<label> [ID]`), while preserving standalone money amounts and order/date codes.
4. **Deduplication** — removes exact duplicates and shingle-based near-duplicates (`--near-dedup-threshold`, default `0.50`) while keeping the first occurrence.

## CLI Usage
```bash
python3 -m scripts.cleaner \
  --input examples/vn-groupchat-mvp/raw/synthetic_vn_groupchat.jsonl \
  --output examples/vn-groupchat-mvp/processed/cleaned_vn_groupchat.jsonl \
  --report examples/vn-groupchat-mvp/processed/processing_report.json \
  --near-dedup-threshold 0.50
```

Optional flags:
- `--no-pii-mask` — skip PII regex masking.
- `--no-nfc` — skip Unicode NFC normalization.

## Rules
- Keep a processing report recording dropped counts, reasons, PII mask counts, and dedup stats.
- Never invent missing labels or content.
- Output JSONL ready for `python3 -m scripts.scorer`.

## Output
- Cleaned JSONL path (`--output`)
- Processing report JSON (`--report`)
