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
| Preference win-rate | Primary quality metric | `>= 55%` vs baseline, or `+5` percentage points over the previous promoted checkpoint | Heuristic bridge win-rate on a frozen test set of at least 200 group-chat turns. Audit with pairwise LLM-as-judge and a human spot-check. |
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

## Deployment demo (`v1.1.0-unsloth`, #24)

The KEEP'd Qwen2.5-1.5B QLoRA model (`eval/v1.1.0-unsloth-eval.json`) is merged to 16-bit, converted to GGUF and quantized to `Q4_K_M` (986 MB, DVC-tracked at `deploy/v1.1.0-unsloth/vn-groupchat-mvp-Q4_K_M.gguf.dvc` on the FPT remote), then served with Ollama `0.40.21` or llama.cpp `b5092`. Full recipe: `skills/deploy-infer/SKILL.md`.

```bash
dvc pull examples/vn-groupchat-mvp/deploy/v1.1.0-unsloth/vn-groupchat-mvp-Q4_K_M.gguf.dvc
(cd examples/vn-groupchat-mvp/deploy/v1.1.0-unsloth && ollama create vn-groupchat-mvp -f ./Modelfile)
python3 -m scripts.deployer demo --backend ollama --model-name vn-groupchat-mvp --tone teencode \
  --context "An: Tối nay nhóm mình ăn gì đây mọi người? | Bình: Lẩu Thái đi, lâu rồi chưa ăn." \
  --question "Mấy giờ tập trung được?"
# {"reply": "Mik mua thêm nước ngọt đá cho lẩu Thái nhanh hết.", "latency_ms": 604.4, "backend": "ollama", ...}
```

Measured on all 215 frozen test turns on a CPU-only host (Intel(R) Xeon(R) Processor, 8 vCPU, 15.6 GB RAM, no GPU; seed 42, temperature 0.4, 128 max new tokens):

| Backend | p50 | p95 | Gate `< 1500ms` | Report |
| :--- | ---: | ---: | :--- | :--- |
| Ollama (`/api/chat`) | 995 ms | 1505 ms | fail (by 5 ms) | `deploy/v1.1.0-unsloth/latency_report_ollama.json` |
| llama-cli (process per request) | 2027 ms | 3173 ms | fail | `deploy/v1.1.0-unsloth/latency_report_llama-cli.json` |

The same 215 turns and sampling settings on a Kaggle Tesla T4 (cloud GPU, 1 card, Ollama 0.40.21, a preload plus one warm-up unmeasured) pass the gate. It was run in an interactive session, so the report was copied from the cell output and there is no saved Kaggle version:

| Backend | p50 | p95 | Gate `< 1500ms` | Report |
| :--- | ---: | ---: | :--- | :--- |
| Ollama (`/api/chat`), T4 | 304 ms | 407 ms | pass | `deploy/v1.1.0-unsloth/latency_report_ollama_t4.json` (script: `kaggle_t4_bench.py`) |

Manual quality sample (24 turns across `formal`/`informal`/`teencode`): `deploy/v1.1.0-unsloth/quality_sample.md`. All replies are Vietnamese and tone is visible; one of 24 drifted off-topic.

Frozen-test evaluation of the `Q4_K_M` GGUF itself, via Ollama `/api/chat` (seed 42, 215 turns, one unmeasured warm-up, `frozen_test_verified: true` against the canonical `versions/v1.1.0/manifest.json` test SHA): `eval/v1.1.0-unsloth-gguf-q4_k_m-ollama-eval.json`. This does **not** overwrite the adapter report (`eval/v1.1.0-unsloth-eval.json`). Quality and the bridge vs `v1.1.0-baseline` still pass; the only failed gate is CPU latency.

| Artifact | quality | token-F1 | empty / off-topic / dup | win-rate vs baseline | p95 |
| :--- | ---: | ---: | :--- | ---: | ---: |
| Adapter on T4 (`v1.1.0-unsloth-eval.json`) | 0.8978 | 0.4011 | 0 / 0 / 0 | 74.19% (152W / 48L / 15T) | 982 ms |
| GGUF `Q4_K_M` on CPU Ollama | **0.9101** | 0.3858 | 0 / 0 / 0 | 71.63% (143W / 50L / 22T) | 1653 ms (1 warm-up excluded; was 1782 ms cold) |
| TF-IDF baseline | 0.8632 | 0.3236 | 0 / 0 / 0.0372 | — | ~2 ms |

The evaluator records `promotion: DISCARD` for the GGUF solely because `latency_p95_ms` (1653 ms) >= 1500 ms. Quality (0.9101 >= 0.65), guardrails, and win-rate (71.63% >= 55%) all pass.

## Run leaderboard

All published and discarded train+eval runs are tracked in [eval/LEADERBOARD.md](eval/LEADERBOARD.md) (generated from [eval/runs.jsonl](eval/runs.jsonl) via `python3 -m scripts.leaderboard record`). Every training PR must add a row (including `DISCARD` runs, without pushing discarded weights to DVC).

## Bootstrap 95% CI & Tone Breakdown (#55)

`scripts/evaluator` computes deterministic paired bootstrap 95% confidence intervals (`1000` resamples, `seed=42`) on every bridge comparison for `win_rate_ci95`, `quality_delta_ci95`, and `token_f1_delta_ci95`, plus a formal `by_tone` breakdown (`formal`, `informal`, `teencode`).

- **Historical CIs (decisions unchanged)**: `v1.1.0-unsloth` `74.19%` (`[68.60%, 79.77%]`, `KEEP`); `v1.2.0-unsloth` `44.42%` (`[37.91%, 50.70%]`, `DISCARD`).
- **Proposed CI-aware gate (discussion before changing `params.yaml`)**: promote (`KEEP`) only when `candidate_win_rate >= 0.55` **and** `win_rate_ci95[0] >= 0.50` (lower bound above coin-flip), all guardrails pass, latency is measured in-session, and — once a debiased LLM judge reaches human calibration `κ >= 0.4` — the judge audit agrees as a secondary gate. Until agreed, `params.yaml` keeps `evaluate.min_bridge_win_rate: 0.55` unchanged.

How to re-run:

```bash
python3 -m scripts.evaluator \
  --checkpoint examples/vn-groupchat-mvp/deploy/v1.1.0-unsloth/vn-groupchat-mvp-Q4_K_M.gguf \
  --infer-backend ollama --model-name vn-groupchat-mvp --seed 42 \
  --test examples/vn-groupchat-mvp/versions/v1.1.0/test.jsonl \
  --baseline-checkpoint examples/vn-groupchat-mvp/models/v1.1.0-baseline \
  --output examples/vn-groupchat-mvp/eval/v1.1.0-unsloth-gguf-q4_k_m-ollama-eval.json \
  --no-fail-on-discard
```

The current bridge gate compares `0.6 × quality_score + 0.4 × token_F1` per turn. A difference greater than 0.01 wins, and ties count as half a win. The reported 74.19% adapter and 71.63% GGUF win rates use this heuristic. Pairwise judge results are audit evidence. Use the [spot-check procedure](../../skills/train-eval/SKILL.md#pairwise-judge-and-human-spot-check) before promoting a new checkpoint.

## Known limitations

- **Latency gate not met on CPU.** On the 8-vCPU Xeon host the best path (Ollama) reaches p95 1505 ms, 5 ms over the `1500ms` gate; p50 is 995 ms. Generation length was not cut to pass the gate. The gate is met on a Kaggle cloud Tesla T4 (p95 407 ms), not on local hardware; CPU-only serving remains over it.
- **llama-cli is a cold-start path.** `--backend llama-cli` spawns a process and reloads the 986 MB GGUF on every request, so its p95 (3173 ms) measures load + generate; use `llama-server` or Ollama for serving.
- **Packaging KEEP comes from the adapter eval.** `scripts.deployer package` still gates the merged checkpoint on `eval/v1.1.0-unsloth-eval.json` (T4, Unsloth). The GGUF now has its own frozen-test report (`eval/v1.1.0-unsloth-gguf-q4_k_m-ollama-eval.json`); quality and win-rate hold, but that report is `DISCARD` because of CPU p95.
- **Hallucinated commitments.** The model sometimes states an action as already done ("lỗi đã được xử lý", "đã đặt") or invents a detail; do not let it confirm actions on a user's behalf.
- **Teencode is light.** Teencode replies use "mik/mng/nha/r" but fewer abbreviations than the references.

## Follow-up roadmap

Issues #19–#23 delivered the parameterized pipeline, the v1.1.0 dataset, shared DVC support, the Unsloth fine-tune, and the replay evaluation. Issue #24 closed after Ollama met the latency gate on T4. The CPU-only paths measured above remain over the gate.

The [v1.1.0-unsloth model card](deploy/v1.1.0-unsloth/MODEL_CARD.md) describes the training run, limitations, and DVC restore steps for the adapter, merged checkpoint and GGUF.
