# Frozen-test spot-check

- Candidate checkpoint and eval report
- Incumbent checkpoint and eval report
- Frozen test SHA-256 and inference seed
- Reviewer and date

Review both replies with model identities hidden. Record pass/fail for fluent Vietnamese, answering the question, matching the requested tone, and grounding facts in the prompt. Flag unsupported addresses, bookings, orders, actions, and status confirmations. Add rows according to the [sampling procedure](../../../skills/train-eval/SKILL.md#pairwise-judge-and-human-spot-check).

| Frozen ID | Tone | Reply | Vietnamese | Relevance | Tone match | Grounding | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| | | A | | | | | |
| | | B | | | | | |

Record the preferred reply or tie for each ID and summarize failure counts by tone and category. Decode the model identities after recording the verdicts. Record how any unsupported confirmations affect the promotion decision.
