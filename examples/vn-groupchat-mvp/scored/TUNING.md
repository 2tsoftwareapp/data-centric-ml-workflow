# MVP quality scoring threshold tuning

This document records the threshold sweep run on `examples/vn-groupchat-mvp/processed/cleaned_vn_groupchat.jsonl` (`750` cleaned samples) using `python3 -m scripts.scorer`.

## Measured threshold sweep

Default weights (`relevance=0.35`, `completeness=0.25`, `uniqueness=0.20`, `style=0.20`) and dimension floors (`relevance=0.40`, `completeness=0.50`, `uniqueness=0.50`, `style=0.50`) were held constant while sweeping `--threshold`:

| Threshold | Kept | Rejected | Keep rate | Assessment |
| :--- | :--- | :--- | :--- | :--- |
| `0.65` (default) | `750 / 750` | `0` | `100.0%` | Too loose; retains the weakest relevance and uniqueness tail |
| `0.75` | `750 / 750` | `0` | `100.0%` | Too loose |
| `0.80` | `733 / 750` | `17` | `97.7%` | Light trim only |
| `0.82` | `705 / 750` | `45` | `94.0%` | Moderate trim |
| **`0.85` (chosen)** | **`602 / 750`** | **`148`** | **`80.3%`** | **Balanced; removes bottom ~20% lower-overlap and closer-shingle tail while keeping 602 diverse samples** |
| `0.88` | `434 / 750` | `316` | `57.9%` | Too aggressive; drops over 40% of valid samples |
| `0.90` | `310 / 750` | `440` | `41.3%` | Too aggressive |

## Final configuration

- **Threshold:** `0.85`
- **Weights:** Unchanged (`relevance=0.35,completeness=0.25,uniqueness=0.20,style=0.20`). Both `completeness` (`1.0`) and `style` (`1.0`) are already clean after `scripts/cleaner/`, so `relevance` (`0.35`) and `uniqueness` (`0.20`) naturally drive separation in the lower tail without needing weight changes.
- **Outputs:**
	- Filtered JSONL: `examples/vn-groupchat-mvp/scored/scored_vn_groupchat.jsonl` (`602` kept samples)
	- Report JSON: `examples/vn-groupchat-mvp/scored/quality_report.json`

## Reproduce

```bash
python3 -m scripts.scorer \
	--input examples/vn-groupchat-mvp/processed/cleaned_vn_groupchat.jsonl \
	--output examples/vn-groupchat-mvp/scored/scored_vn_groupchat.jsonl \
	--report examples/vn-groupchat-mvp/scored/quality_report.json \
	--threshold 0.85
```
