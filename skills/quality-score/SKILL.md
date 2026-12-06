---
name: quality-score
description: Score training samples on multiple dimensions and filter low-quality ones. Use after cleaning and before versioning. Critical for the "only high-score data that improves metric" rule.
---

# Quality Score Skill

## When to use
After data has been cleaned and normalized, before creating a new DVC version.

## Implementation
Core scorer package: `scripts/scorer/` (pure Python stdlib, runnable as `python3 -m scripts.scorer`).

### Dimensions scored
1. `relevance` (default weight `0.35`, floor `0.40`) — topical overlap between `context` + `question` and `reply`, rejecting empty or trivial filler replies.
2. `completeness` (default weight `0.25`, floor `0.50`) — non-empty fields, reply length within bounds (`[4, 300]` chars), no truncated/unclosed endings.
3. `uniqueness` (default weight `0.20`, floor `0.50`) — prior-only exact and shingle-based near-duplicate detection (first occurrence stays unique, duplicates rejected).
4. `style` (default weight `0.20`, floor `0.50`) — penalizes ALL-CAPS shouting, repeated punctuation/character spam, raw URLs/HTML, and teencode spam unless `tone == "teencode"`.

## CLI Usage
```bash
python3 -m scripts.scorer \
  --input examples/vn-groupchat-mvp/sample_input.jsonl \
  --output examples/vn-groupchat-mvp/sample_output.jsonl \
  --report examples/vn-groupchat-mvp/sample_report.json \
  --threshold 0.65
```

Optional flags:
- `--scored-output <path.jsonl>` — write all samples (kept and rejected) with `quality_score`, `dimension_scores`, `kept`, and `reject_reasons`.
- `--weights relevance=0.35,completeness=0.25,uniqueness=0.20,style=0.20` — override dimension weights.

## Steps
1. Confirm cleaned JSONL input uses either `context`/`question`/`reply`/`tone` or generic `input`/`prompt` + `output`/`response` fields.
2. Run `python3 -m scripts.scorer` with `--output` and `--report` (and `--scored-output` when auditing rejects).
3. Inspect the generated JSON report (`reject_rate`, `dimension_means`, `reject_reason_counts`).
4. Adjust `--threshold` or `--weights` only if backed by manual inspection of borderline samples.
5. Pass the filtered JSONL to `skills/version-split` before training.

## Output
- Filtered dataset JSONL (`--output`)
- Quality report JSON (`--report`) with score summary, reject rate, dimension means, and reject reason counts
- Optional full scored dataset JSONL (`--scored-output`)
