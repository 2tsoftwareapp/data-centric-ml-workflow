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
3. **PII masking** — masks emails (`[EMAIL]`), context-labeled 9 to 16 digit ID/account numbers (`CCCD`, `CMND`, `CMT`, `căn cước`, `căn cước công dân`, `STK`, `tài khoản`, `số tài khoản`, `số thẻ`, `thẻ số`, plus `số <label>` / `<label> số` variants and 3–4 digit group separators -> `<label> [ID]`), and Vietnamese/international phone numbers (`[PHONE]`), while preserving standalone money amounts and order/date codes. Unlabeled ID numbers and person names are not masked automatically.
4. **Deduplication** — removes exact duplicates and shingle-based near-duplicates (`--near-dedup-threshold`, default `0.50`, in `(0.0, 1.0]`) while keeping the first occurrence. Note: on clean synthetic MVP data already filtered at `0.50` by `scripts/generator`, this stage acts as a safety net (`0` drops expected) before real-world noisy logs are introduced.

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
- `--dedup-skeleton` — also drop slot-swapped template duplicates (numbers/times and mid-sentence capitalized entities masked via `reply_skeleton`). Required alongside `--near-dedup-threshold 0.50` for all `v1.3.0+` batches before scoring and versioning.

## Rules
- Keep a processing report recording dropped counts, reasons, PII mask counts, and dedup stats.
- Never invent missing labels or content.
- Output JSONL ready for `python3 -m scripts.scorer`.

## Output
- Cleaned JSONL path (`--output`)
- Processing report JSON (`--report`)
