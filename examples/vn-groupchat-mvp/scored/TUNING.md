# MVP quality scoring threshold tuning

This document records the threshold sweep run on `examples/vn-groupchat-mvp/processed/cleaned_vn_groupchat.jsonl` (`750` cleaned samples) using `python3 -m scripts.scorer`.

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
