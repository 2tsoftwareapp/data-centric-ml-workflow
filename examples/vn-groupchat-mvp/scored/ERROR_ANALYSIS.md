# v1.1.0-unsloth error analysis

## Evidence

The [seeded GGUF evaluation](../eval/v1.1.0-unsloth-gguf-q4_k_m-ollama-eval.json) records 143 wins, 50 losses, and 22 ties against the TF-IDF baseline on 215 frozen turns. The JSON contains aggregate counts only. The [24-turn manual sample](../deploy/v1.1.0-unsloth/quality_sample.md) predates the pinned inference seed. Its IDs and replies establish the examples below. The loss and tie cohorts still require a seeded rerun with both replies saved per turn.

| Label | What to check | Example from the manual sample |
| --- | --- | --- |
| Off-topic | The reply skips the question or answers a different one. | `gc-0469` skips the soda question. |
| Invented detail | A factual detail has no support in the context or question. | `gc-0469` adds a street address. `gc-0368` adds a staging environment. |
| False confirmation | The reply claims someone completed a task, made a booking, or verified a status without evidence. | `gc-0303` confirms a drink order. `gc-1963` claims the printer is fixed. `gc-1337` claims testing is complete. |
| Weak teencode | A teencode reply uses mostly standard forms even where a natural abbreviation would fit. | `gc-0046` stays in standard Vietnamese. `gc-1023` uses informal slang but few abbreviations. |
| Context copying | The reply echoes a context line without resolving the prompt. | `gc-0891` nearly repeats the reminder to keep the surprise secret and skips the request for help. |
| Other | The reply has a separate defect, or the reference is weak and the bridge loss needs adjudication. | For `gc-0469`, the reference also skips the soda question. Evaluate both replies against the actual request. |

## Seeded loss and tie review

Reran the published GGUF on an Apple Silicon host with Ollama 0.40.21, temperature 0.4, num_predict 128, and seed 42 against a TF-IDF baseline regenerated from v1.1.0 ([per-turn pairwise report](../eval/v1.1.0-unsloth-gguf-q4_k_m-ollama-mac-pairwise.json)). The GGUF MD5 matched DVC (`e1be072ff9b6447c39aa8e2874350e7b`) and the served blob SHA-256 matched the local file. The frozen test matched `95ea13f26159467eccdd912ef5a914cfe5822be0a7735e5cd65b2ccb6303b35a`. This host produced 144 wins, 52 losses and 19 ties (71.40%). The historical FPT CPU report gives 143/50/22 and does not contain turn IDs, so the labels below apply to the reproduced Mac cohort and can be audited turn-by-turn against the committed pairwise JSON.

One primary label per heuristic loss is listed below. Word overlap can favor the baseline even when it answers a different question. For example, `gc-0179` answers the request to help with drinks and fruit, while the higher-scoring baseline offers to write a card. Keep these cases separate from grounded defects when curating data.

| Primary label | Count | Frozen turn IDs |
| --- | ---: | --- |
| Missed request | 23 | `gc-0599`, `gc-1901`, `gc-1717`, `gc-0522`, `gc-0573`, `gc-0770`, `gc-0876`, `gc-1138`, `gc-0101`, `gc-0713`, `gc-1296`, `gc-1713`, `gc-0948`, `gc-0827`, `gc-0184`, `gc-1252`, `gc-1151`, `gc-0363`, `gc-1324`, `gc-1557`, `gc-0493`, `gc-1358`, `gc-0969` |
| Invented detail | 9 | `gc-0491`, `gc-0021`, `gc-0202`, `gc-1721`, `gc-1146`, `gc-0028`, `gc-1590`, `gc-0539`, `gc-0907` |
| Unsupported confirmation | 6 | `gc-0643`, `gc-0060`, `gc-2013`, `gc-0851`, `gc-1680`, `gc-0417` |
| Weak teencode | 5 | `gc-0469`, `gc-0470`, `gc-2055`, `gc-0052`, `gc-1238` |
| Context or question echo | 2 | `gc-2084`, `gc-2028` |
| Other or no clear defect | 7 | `gc-0209`, `gc-0505`, `gc-0179`, `gc-0364`, `gc-1981`, `gc-1638`, `gc-0315` |

The primary missed-request label covers replies that omit what was asked, from an unanswered timing question to a completely unrelated travel answer in `gc-1324`. In `gc-2013`, the model says QA is complete while the context says it is still checking. `gc-1146` invents a discount unrelated to the pet-care question. `gc-2084` repeats the schedule instead of giving a short confirmation. These cases support collecting examples with direct answers, explicit uncertainty, and grounded facts.

For ties, selected the first three IDs per tone in lexical order.

| Tone | Turn | Review of the GGUF reply |
| --- | --- | --- |
| Formal | `gc-0175` | Chooses the drink and adds a promise to contact reception. |
| Formal | `gc-0237` | Direct RSVP in the requested tone. |
| Formal | `gc-0427` | Gives criteria and a budget opinion, with no specific model. |
| Informal | `gc-0547` | Answers with the drink choice but repeats the sugar and ice request. |
| Informal | `gc-0606` | Grounded practical reply using the known warranty. |
| Informal | `gc-1033` | Repeats the clinic review and skips the wait-time question. |
| Teencode | `gc-0260` | Supports the gift idea and echoes the secrecy reminder. |
| Teencode | `gc-0787` | Uses the right tone and time, with no answer about the seats. |
| Teencode | `gc-1389` | Answers about drinks and leaving early in the requested tone. |

In the older 24-turn sample, `gc-0469` invents a street address. The seeded reply mentions the soda and no street, while still losing the heuristic comparison. The seeded `gc-1963` suggests checking the printer cable instead of claiming the issue was fixed. `gc-0891` still echoes the secrecy reminder, and `gc-0303` still speaks on behalf of a participant. Sample-level differences are evidence of output variation at inference time. They cannot establish a before/after training improvement.

## Candidate data

The [curated batch](../raw/curated_grounding_v1.2.0.jsonl) contains 27 synthetic turns across three tones. The replies address the request, preserve unknown details, and tie confirmations to facts in the context. Teencode examples use common abbreviations in otherwise legible replies. The batch uses new scenarios and IDs; the frozen-set prompts and replies remain evaluation material. Because this batch was curated after inspecting frozen-test failure modes (test-informed curation), scenarios were checked for novelty (zero shared IDs or questions; max token Jaccard similarity <= 0.14 vs. frozen test), and subsequent iterations should pair frozen-test eval with an external held-out check.

Build the scored batch and versioned snapshot from the repository root via DVC:

```bash
dvc repro clean_score_grounding_v120 version_split_grounding_v120
cmp examples/vn-groupchat-mvp/versions/v1.2.0/test.jsonl examples/vn-groupchat-mvp/versions/v1.1.0/test.jsonl
```

All 27 turns passed cleaning and the `0.85` (`data.threshold`) quality threshold. The snapshot has 21 new training turns, 6 nominal validation turns (2 per tone — sanity-only, too small for meaningful validation loss or early stopping), and the unchanged 215-turn frozen test set (`test.jsonl` is byte-identical to v1.1.0).

## Continue-training decision

On a CUDA host, pull the `v1.1.0-unsloth` adapter from DVC and use it as both the trainer's `--previous-checkpoint` and evaluator's `--baseline-checkpoint`. Read the `train_gpu_v120` settings from `params.yaml`: because `v1.2.0` has 21 training turns, `train_gpu_v120.replay_ratio` is set to `1.0` (`round(21 * 1.0) = 21` replay turns drawn from `v1.1.0-unsloth/replay_buffer.jsonl`, for `42` effective turns in a 1:1 new:replay mix, rather than `0.10` which would draw only `2` replay turns). Check that the previous checkpoint provides its replay buffer and the new training metadata reports `replay_samples == 21`. Because `versions/v1.2.0/val.jsonl` is nominal (6 turns), pair with `versions/v1.1.0/val.jsonl` if tracking validation loss during training, or evaluate directly on the frozen v1.1.0 test set.

Evaluate on the original v1.1.0 test file. Require a bridge win rate of at least 55%, passing evaluator guardrails, and a before/after review of false confirmations and teencode against the committed [Mac pairwise baseline](../eval/v1.1.0-unsloth-gguf-q4_k_m-ollama-mac-pairwise.json). Record the result and its evidence in the dataset changelog. Upload the adapter and merged checkpoint to the shared DVC remote only after KEEP.

### v1.2.0-unsloth continue-training result (`DISCARD`)

Ran `train_gpu_v120` on Kaggle Tesla T4 at `cfc6ddd` ([train metadata](../eval/v1.2.0-unsloth-train-meta.json): `train_samples=21`, `replay_samples=21` at `replay_ratio=1.0`, `total_effective_samples=42`, `epochs=3`, `lr=2e-4`, `train_loss=0.6589`, `110.4s`, peak VRAM `3.81 GB`) and evaluated against `v1.1.0-unsloth` on frozen `versions/v1.1.0/test.jsonl` ([v1.2.0-unsloth-eval.json](../eval/v1.2.0-unsloth-eval.json)):

| Metric | `v1.1.0-unsloth` (incumbent) | `v1.2.0-unsloth` (candidate) | Delta |
| --- | ---: | ---: | ---: |
| Mean quality score | `0.8978` | `0.9055` | `+0.0078` |
| Mean token F1 | `0.4011` | `0.3758` | `-0.0253` |
| Empty / off-topic / dup rate | `0 / 0 / 0` | `0 / 0 / 0` | `0` |
| Latency p50 / p95 (ms)* | `777.7 / 942.5` | `798.3 / 1101.9` | `+20.5 / +159.4` |
| Bridge win-rate vs incumbent | — | `44.42%` (`85W / 109L / 21T`) | `< 55%` → **`DISCARD`** |

\* Incumbent latency (`777.7 / 942.5 ms`) was re-measured in the same Kaggle T4 session as `v1.2.0-unsloth`, so it differs slightly from the earlier `v1.1.0-unsloth-eval.json` run (`789.0 / 981.7 ms`).

By tone: `formal` improved (`36W / 26L / 7T`), while `informal` (`27W / 43L / 5T`) and `teencode` (`22W / 40L / 9T`) regressed.

Selected before/after examples on targeted failure modes:

| Turn (tone) | Targeted defect | `v1.1.0-unsloth` (before) | `v1.2.0-unsloth` (after) | Outcome |
| --- | --- | --- | --- | --- |
| `gc-0469` (teencode) | False confirmation / off-topic pivot | Mentions soda but falsely claims it already bought it (`"phụ mua thêm soda chanh muối r"`) while pivoting to lẩu thái. | Directly endorses bringing soda chanh muối using `mik`, `đc` without claiming it was already bought. | Improved (`candidate` win) |
| `gc-0643` (informal) | False confirmation | Claims `"Mình đã chuẩn bị sẵn đồ gọn nhẹ rồi"`. | Drops the false completion claim and reminds the group about the 16h00 prep deadline. | Improved (`candidate` win) |
| `gc-1963` (informal) | False confirmation | Claims `"Mình đã kiểm tra lại dây kết nối..."`. | Still claims it checked the cable and bleeds a software bug phrase (`"trùng bản ghi khi tải lớn"`) into an office-printer prompt. | Regressed (`baseline` win) |
| `gc-1337` (informal) | False confirmation | Notes QA updated the bug list and proposes 17h00 deploy. | Falsely claims QA confirmed auto-tests passed, then says deploy time is unclear. | Regressed (`baseline` win) |
| `gc-1146` (informal) | Invented detail | Generic grounded comment about the vet clinic. | Invents a vet promotion and `"chiều thứ Tư"`. | Regressed (`baseline` win) |

**Decision:** `DISCARD` — keep `v1.1.0-unsloth` as the promoted checkpoint and do not upload `v1.2.0-unsloth` to DVC. **Working hypothesis** (not yet verified by validation loss or ablation, and win/loss comes from the lexical heuristic): 3 epochs at `lr=2e-4` on a 42-turn batch may have overfit and introduced cross-topic phrase bleed. For `v1.3.0`, track validation loss on a large val set, expand the targeted batch (or mix with full `v1.1.0` train), and ablate learning rate / scratch vs. continue-training before locking hyperparameters.
