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

Apply every matching label. After the seeded rerun, review all baseline wins and a deterministic sample of ties across all three tones. Keep the sample and rerun cohorts separate. Save the turn ID, both replies, heuristic outcome, labels, and a short reason. Use the observed counts to decide whether the candidate batch needs more examples.

## Candidate data

The [curated batch](../raw/curated_grounding_v1.2.0.jsonl) contains 27 synthetic turns across three tones. The replies address the request, preserve unknown details, and tie confirmations to facts in the context. Teencode examples use common abbreviations in otherwise legible replies. The batch uses new scenarios and IDs. The frozen-set prompts and replies remain evaluation material.

Run the candidate pipeline from the repository root.

```bash
mvp=examples/vn-groupchat-mvp
work=$(mktemp -d)
cp "$mvp/CHANGELOG.md" "$work/CHANGELOG.md"
python3 -m scripts.cleaner \
  --input "$mvp/raw/curated_grounding_v1.2.0.jsonl" \
  --output "$work/cleaned.jsonl" --report "$work/processing.json"
python3 -m scripts.scorer \
  --input "$work/cleaned.jsonl" --output "$work/kept.jsonl" \
  --report "$work/quality.json" --threshold 0.85
python3 -m scripts.versioner \
  --input "$work/kept.jsonl" --output-dir "$work/v1.2.0" --version 1.2.0 \
  --frozen-test "$mvp/versions/v1.1.0/test.jsonl" --seed 42 \
  --changelog "$work/CHANGELOG.md" --note "Candidate grounding batch"
cmp "$work/v1.2.0/test.jsonl" "$mvp/versions/v1.1.0/test.jsonl"
```

All 27 turns passed cleaning and the 0.85 quality threshold. The candidate split has 21 training turns, 6 validation turns, and the unchanged 215-turn test set. Its test SHA-256 is `95ea13f26159467eccdd912ef5a914cfe5822be0a7735e5cd65b2ccb6303b35a`.

## Continue-training decision

The working split is provisional until loss review confirms the data priorities. On a CUDA host, pull the `v1.1.0-unsloth` adapter from DVC and use it as both the trainer's `--previous-checkpoint` and evaluator's `--baseline-checkpoint`. Read `train_gpu.replay_ratio` from `params.yaml`. Check that the previous checkpoint provides its replay buffer and the new training metadata reports a nonzero replay count.

Evaluate on the original v1.1.0 test file. Require a bridge win rate of at least 55%, passing evaluator guardrails, and a before/after review of false confirmations and teencode. Record the result and its evidence in the dataset changelog. Upload the adapter and merged checkpoint to the shared DVC remote only after KEEP.
