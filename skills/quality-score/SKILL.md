---
name: quality-score
description: Score training samples on multiple dimensions and filter low-quality ones. Use after cleaning and before versioning. Critical for the "only high-score data that improves metric" rule.
---

# Quality Score Skill

## When to use
After data has been cleaned and normalized, before creating a new DVC version.

## Dimensions to score (customize per task)
- Relevance / correctness
- Completeness
- Consistency
- Uniqueness / no near-duplicates
- Style / tone match (if applicable)
- Safety / no hallucination proxy

## Steps
1. Load cleaned data (JSONL or similar).
2. Run scorers (scripts in `scripts/scorer/` or LLM-as-judge).
3. Compute composite score.
4. Filter: keep only samples above threshold (or top-N%).
5. Output scored + filtered dataset + quality report.
6. Recommend reject reasons for low-score samples.

## For Vietnamese group-chat MVP
Extra dimensions:
- Brevity
- Natural Vietnamese tone / xưng hô
- Context fit
- No teencode in output (unless style demands)

## Output
- Filtered dataset path
- Quality report (distribution, reject rate, examples)
- Suggested threshold adjustment if needed