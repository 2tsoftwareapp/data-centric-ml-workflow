# Vietnamese group-chat MVP specification

This document locks the task definition, data schema, success metrics, quality rules, versioning policy, and scope boundaries for the Vietnamese group-chat MVP demo. Do not start large-scale data collection or training until changes here are reviewed.

## Task definition

Fine-tune a small language model (1.5B to 3B parameters) to generate short, context-aware Vietnamese replies for group chats.

- **Input:** Recent group-chat context (`context`), the latest message or question (`question`), and an optional target tone (`tone`).
- **Output:** One concise, natural Vietnamese reply (`reply`) that answers the message, matches the group context, and respects the target tone.
- **Target runtime:** Local quantized GGUF model served via `llama.cpp` or Ollama.

## Success metrics and promotion gates

A new dataset version or model checkpoint promotes only when it passes the latency gate and improves the primary quality metric on the frozen test set.

| Metric | Role | Target / Gate | Measurement method |
| :--- | :--- | :--- | :--- |
| Preference win-rate | Primary quality metric | `>= 55%` vs baseline, or `+5` percentage points over the previous promoted checkpoint | Pairwise LLM-as-judge (plus human spot-check) on a frozen test set of at least 200 group-chat turns |
| End-to-end latency (p95) | Primary latency metric | `< 1.5s` (stretch `< 1.0s`) per reply | Wall-clock time from request to full reply on target local hardware using 4-bit GGUF |
| Empty or truncated reply rate | Guardrail | `< 1%` | Automated check on frozen test set outputs |
| Off-topic reply rate | Guardrail | `< 5%` | Automated relevance floor check plus judge rubric |
| Exact or near-duplicate rate | Guardrail | `< 3%` | `CorpusIndex` uniqueness check across test set outputs |

## Data schema

Each record is one JSON object per line (JSONL). The schema below matches `Sample.from_dict` and `ScoredSample.to_record` in `scripts/scorer/models.py`.

### Input record fields

| Field | Type | Required | Constraints |
| :--- | :--- | :--- | :--- |
| `id` | `string` | Yes | Unique stable identifier within the dataset (for example, `gc-001`) |
| `context` | `string` | Yes | Summary or last 2 to 5 group-chat turns; UTF-8 NFC; PII removed |
| `question` | `string` | Yes | Non-empty latest message or question being replied to |
| `reply` | `string` | Yes | Target Vietnamese reply; `4` to `300` characters; natural and complete |
| `tone` | `string` | Optional | One of `informal`, `formal`, or `teencode` (defaults to unspecified when omitted) |

### Scorer output fields

Running `python3 -m scripts.scorer` preserves all input fields and appends the following keys:

| Field | Type | Description |
| :--- | :--- | :--- |
| `quality_score` | `float` | Weighted composite score in `[0.0, 1.0]` |
| `dimension_scores` | `object` | Map of `relevance`, `completeness`, `uniqueness`, and `style` scores |
| `kept` | `boolean` | `true` when the sample passes the composite threshold and all dimension floors |
| `reject_reasons` | `array<string>` | Empty when `kept` is `true`; concrete failure reasons when rejected |

### JSONL examples

Input record (from `examples/vn-groupchat-mvp/sample_input.jsonl`):

```json
{"id": "gc-001", "context": "Nhóm đang bàn địa điểm ăn trưa gần công ty ở quận 3.", "question": "Trưa nay ăn bún bò hay cơm tấm mọi người ơi?", "reply": "Ăn cơm tấm ở quán đầu hẻm đi, trưa nay nắng nên đi gần cho tiện.", "tone": "informal"}
```

Scored and kept output record (from `examples/vn-groupchat-mvp/sample_output.jsonl`):

```json
{"id": "gc-001", "context": "Nhóm đang bàn địa điểm ăn trưa gần công ty ở quận 3.", "question": "Trưa nay ăn bún bò hay cơm tấm mọi người ơi?", "reply": "Ăn cơm tấm ở quán đầu hẻm đi, trưa nay nắng nên đi gần cho tiện.", "tone": "informal", "quality_score": 0.9673, "dimension_scores": {"relevance": 0.9066, "completeness": 1.0, "uniqueness": 1.0, "style": 1.0}, "kept": true, "reject_reasons": []}
```

## Label and annotation rules

1. **Brevity:** Keep replies to 1 or 2 natural sentences (`4` to `300` characters). Reject long paragraphs or single-word fillers.
2. **Vietnamese pronouns (`xưng hô`):** Match the group relationship implied by `context` (`mình`/`mọi người`, `em`/`anh`/`chị`, `tao`/`mày` only in clearly casual friend contexts).
3. **Tone labels:**
	- `informal`: Everyday coworker or friend chat with standard Vietnamese spelling.
	- `formal`: Polite team or work chat using respectful particles (`ạ`, `nhé`, `vâng`).
	- `teencode`: Casual chat with Vietnamese abbreviations (`ko`, `đc`, `mng`, `cx`). Only use this label when teencode is intentional.
4. **Privacy:** Mask or replace real personal names, phone numbers, email addresses, internal URLs, and private credentials before scoring.
5. **Grounding:** Do not invent facts that contradict `context` or `question`.

## Quality dimensions enforced by `scripts/scorer/`

The scoring engine (`scripts/scorer/engine.py`) evaluates every sample against four pure dimension scorers registered in `DIMENSION_SCORERS`. A sample is kept only if its composite score is at least `0.65` and every dimension meets its floor.

| Dimension | Default weight | Default floor | Enforced checks |
| :--- | :--- | :--- | :--- |
| `relevance` | `0.35` | `0.40` | Topical token overlap (exact and diacritic-folded) between `context` + `question` and `reply`; rejects empty or trivial filler replies (`ok`, `ừ`, `idk`) |
| `completeness` | `0.25` | `0.50` | Non-empty `question` and `reply`, reply length in `[4, 300]` characters, no dangling `...` or unfinished punctuation, no unclosed quotes or brackets |
| `uniqueness` | `0.20` | `0.50` | Prior-only exact and shingle-based near-duplicate check via `CorpusIndex`; keeps the first occurrence (`1.0`) and rejects exact duplicates (`0.0`) |
| `style` | `0.20` | `0.50` | Penalizes ALL-CAPS shouting, repeated punctuation (`!!!!`), repeated character spam (`aaaa`), raw URLs or HTML tags, and teencode spam unless `tone` is `teencode` |

Run the scorer against the bundled sample input to verify the contract:

```bash
python3 -m scripts.scorer \
	--input examples/vn-groupchat-mvp/sample_input.jsonl \
	--output examples/vn-groupchat-mvp/sample_output.jsonl \
	--report examples/vn-groupchat-mvp/sample_report.json \
	--threshold 0.65
```

## Versioning policy

Datasets are versioned with DVC and Git using semantic versions (`MAJOR.MINOR.PATCH`):

- **MAJOR:** Breaking schema change, revised `tone` taxonomy, or replacement of an established `>= 200`-turn frozen test set. (Pre-production `v1.1.0` performed a one-time re-freeze from `v1.0.0`'s 91-turn prototype split to reach the locked `>= 200`-turn floor; all post-`v1.1.0` frozen-test replacements require a MAJOR bump.)
- **MINOR:** New batch of high-quality training data that passes `scripts/scorer/` and improves the primary metric on the frozen test set.
- **PATCH:** Scorer threshold tuning, deduplication fix, or metadata cleanup that does not change the frozen test set.

## Decision log (edge cases and out-of-scope)

| Topic | Decision | Rationale |
| :--- | :--- | :--- |
| One-word acknowledgments (`ok`, `ừ`, `haha`) | Reject in training data | Teaches the model to collapse into low-value generic replies. |
| Teencode in replies | Reject unless `tone` is `teencode` | Prevents noisy abbreviations from leaking into normal or formal replies while keeping explicit teencode controllable. |
| Vietnamese + English code-switching | Allow technical and workplace terms (`sprint`, `deploy`, `wifi`, `onboarding`) | Standard in real Vietnamese group chats; `relevance` tokenizes Unicode and ASCII words equally. |
| Duplicate records in a batch | Keep the first occurrence and reject later copies | Preserves valid examples without inflating their weight during fine-tuning. |
| Long chat histories | Summarize or trim to the last 2 to 5 turns in `context` | Keeps prompt length bounded to stay under the `1.5s` p95 latency gate on 1.5B to 3B models. |
| Stickers, images, voice notes, and reactions | Out of scope for MVP | MVP targets text-only group-chat replies. |
| Web search, tool calling, and RAG over external docs | Out of scope for MVP | Adds latency and complexity outside the core data-centric fine-tuning loop. |
| Multi-paragraph essays or formal document drafting | Out of scope for MVP | Conflicts with the short group-chat reply objective and `max_reply_chars` (`300`). |
| Automated moderation or group-chat routing | Out of scope for MVP | Separate classification task; not part of reply generation. |

## Follow-up roadmap

Current MVP artifacts (`v1.0.0`) establish the end-to-end contract with a pure-stdlib TF-IDF baseline. Remaining production milestones are tracked in GitHub issues:

- **#19:** Shared `params.yaml` and complete `dvc.yaml` stages (`train` / `evaluate` / `deploy`).
- **#20:** Scale dataset to `v1.1.0` with a frozen test set of `>= 200` turns and reduce `dup_rate` under the strict `< 3%` gate.
- **#21:** Configure a persistent DVC remote and CI reproducibility checks.
- **#22:** Fine-tune a real 1.5B–3B model with `--backend unsloth` on GPU and evaluate against the TF-IDF baseline.
- **#23:** Exercise bridge continue-training with replay and the `>= 55%` old-vs-new win-rate gate in `scripts/run_e2e.py`.
- **#24:** Quantize and deploy the fine-tuned model via GGUF/Ollama with verified `< 1.5s` p95 latency on target hardware.
