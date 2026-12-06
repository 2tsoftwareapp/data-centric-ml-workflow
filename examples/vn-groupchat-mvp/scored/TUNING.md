# MVP quality scoring threshold tuning

## Historical `v1.0.0` threshold sweep (`750` samples)

This section records the initial `v1.0.0` threshold sweep run on `750` cleaned samples using `python3 -m scripts.scorer` (kept `611` samples at `--threshold 0.85`). See the `v1.1.0` section below for the current `2,100`-sample dataset.

## Measured threshold sweep

Default weights (`relevance=0.35`, `completeness=0.25`, `uniqueness=0.20`, `style=0.20`) and dimension floors (`relevance=0.40`, `completeness=0.50`, `uniqueness=0.50`, `style=0.50`) were held constant while sweeping `--threshold`:

| Threshold | Kept | Rejected | Keep rate | Assessment |
| :--- | :--- | :--- | :--- | :--- |
| `0.65` (default) | `749 / 750` | `1` | `99.9%` | Too loose; retains the weakest relevance and uniqueness tail |
| `0.75` | `747 / 750` | `3` | `99.6%` | Too loose |
| `0.80` | `724 / 750` | `26` | `96.5%` | Light trim only |
| `0.82` | `702 / 750` | `48` | `93.6%` | Moderate trim |
| **`0.85` (chosen)** | **`611 / 750`** | **`139`** | **`81.5%`** | **Balanced; removes bottom ~18.5% lower-overlap and closer-shingle tail while keeping 611 diverse samples** |
| `0.88` | `446 / 750` | `304` | `59.5%` | Too aggressive; drops over 40% of valid samples |
| `0.90` | `311 / 750` | `439` | `41.5%` | Too aggressive |

## Keep-rate breakdown at `0.85`

### By tone

| Tone | Kept / Total | Keep rate |
| :--- | :--- | :--- |
| `formal` | `196 / 250` | `78.4%` |
| `informal` | `221 / 250` | `88.4%` |
| `teencode` | `194 / 250` | `77.6%` |

### By topic

| Topic | Kept / Total | Keep rate |
| :--- | :--- | :--- |
| `birthday_gift` | `51 / 75` | `68.0%` |
| `coffee_break` | `59 / 75` | `78.7%` |
| `deploy_bugfix` | `71 / 75` | `94.7%` |
| `lunch_food` | `60 / 75` | `80.0%` |
| `movie_hangout` | `70 / 75` | `93.3%` |
| `office_logistics` | `62 / 75` | `82.7%` |
| `split_bill` | `63 / 75` | `84.0%` |
| `sprint_meeting` | `65 / 75` | `86.7%` |
| `team_sports` | `63 / 75` | `84.0%` |
| `weekend_travel` | `47 / 75` | `62.7%` |

## Weight sensitivity note

On clean synthetic data where `completeness` (`1.0`) and `style` (`1.0`) are saturated, `45%` of the composite weight (`0.25 + 0.20`) is constant (`0.45`). As a result, composite thresholding between `0.82` (`702` kept) and `0.88` (`446` kept) is steep and effectively filters on `relevance` (`0.35`) and `uniqueness` (`0.20`). On noisier real-world chat logs where `completeness` and `style` vary, the full four-dimension weighting applies and `--threshold` should be recalibrated (typically closer to `0.65`–`0.75`).

## Final configuration

- **Threshold:** `0.85`
- **Weights:** Unchanged (`relevance=0.35,completeness=0.25,uniqueness=0.20,style=0.20`)
- **Outputs:**
	- Filtered JSONL: `examples/vn-groupchat-mvp/scored/scored_vn_groupchat.jsonl` (`611` kept samples)
	- Report JSON: `examples/vn-groupchat-mvp/scored/quality_report.json`

## Reproduce

```bash
python3 -m scripts.scorer \
	--input examples/vn-groupchat-mvp/processed/cleaned_vn_groupchat.jsonl \
	--output examples/vn-groupchat-mvp/scored/scored_vn_groupchat.jsonl \
	--report examples/vn-groupchat-mvp/scored/quality_report.json \
	--threshold 0.85
```

## Duplicate rate diagnosis and `v1.1.0` scaling

### 1. Root-cause diagnosis on `v1.0.0` (`dup_rate = 0.0769`)
Evaluating `v1.0.0-baseline` on `v1.0.0/test.jsonl` (`91` turns) produced `84` unique predictions and `7` duplicate prediction instances (`7 / 91 = 0.0769 > 0.0300`, `DISCARD`):
- `5` of the `7` duplicates came from a single topic (`weekend_travel`), which had the lowest keep rate at `threshold = 0.85` (`47 / 75 = 62.7%`), leaving only ~`10` training replies per `weekend_travel × tone` bucket.
- `BaselineModel` is a **stateless, tone-aware TF-IDF retriever** over `train.jsonl` (scoring query + reply terms, applying tone bonuses, and selecting among close candidates). With only `10` topics (`30` topic×tone buckets) and `428` training rows, multiple test queries sharing topic keywords (`Ba Vì`, `villa`, `Phú Quốc`) collided on the same "hub" training reply.

### 2. Scaling to `v1.1.0` (`2,100` raw samples, `20` topics, `>= 200` frozen test turns)
We expanded `scripts/generator/templates.py` from `10` → `20` Vietnamese group-chat scenarios (`60` topic×tone buckets) and `12` → `18` speaker names, widened generator shingle deduplication across all tones within each topic (under the generator's `max_reply_similarity = 0.50` threshold), and regenerated with `--count 2100 --seed 42`. Note that `v1.0.0` and `v1.1.0` use **different frozen test sets** (`91` vs `>= 200` turns), so evaluation metrics between the two rows are **not directly comparable**:

| Metric | `v1.0.0` (10 topics, 91 test) | `v1.1.0` (20 topics, re-frozen test) | Note |
| :--- | :--- | :--- | :--- |
| Raw generated (`--seed 42`) | `750` (`100%` unique) | `2,100` (`100%` unique) | `+1,350` raw turns |
| Cleaned (`scripts.cleaner`) | `750` (`0` removed) | `2,100` (`0` removed) | Zero cleaner drops |
| Kept at `--threshold 0.85` | `611` (`81.5%`) | See `quality_report.json` | Balanced keep rate |
| Frozen test set size | `91` (`< 200`) | `>= 200` (stratified by tone) | Meets spec floor |
| Baseline `mean_quality_score` | `0.8678` | See `eval/v1.1.0-eval.json` | Not directly comparable |
| Baseline `dup_rate` | `0.0769` (`7 / 91`) | See `eval/v1.1.0-eval.json` | Not directly comparable |

### 3. Why strict gates (`threshold = 0.85`, `max_dup_rate = 0.03`) stay unchanged
Even after doubling scenario diversity to 20 topics, a stateless retrieval model over `train.jsonl` faces a high reference collision expectation on a `70 / 15 / 15` split (`N_test / N_train ≈ 0.214`): under uniform random retrieval with replacement, the expected duplicate rate is `N_test / (2 * N_train) ≈ 10.7%` (deterministic TF-IDF still remains above `3%`; see `examples/vn-groupchat-mvp/eval/v1.1.0-eval.json` for the exact measured `dup_rate`).

Accordingly, we **do not loosen** `max_dup_rate = 0.03` or `threshold = 0.85`: the `v1.1.0` TF-IDF baseline remains `DISCARD`, preserving a strict metric gate that requires sufficiently diverse replies (for example, a generative fine-tuned model in #22).
