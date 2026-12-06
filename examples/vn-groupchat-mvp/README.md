# Vietnamese Group-Chat MVP Example

This is the first concrete demo of the general pipeline.

## Goal
Fine-tune a small model (1.5B–3B) that generates ultra-fast, context-aware, natural short replies for Vietnamese group chats.

## Success Metrics
- Latency p95 < 1–1.5s on target hardware (GGUF + llama.cpp/Ollama)
- Preference win-rate or LLM-as-judge score improves over baseline
- Natural tone + correct context usage

## Data Schema (draft)
```json
{
  "context": "last N messages or summary",
  "question": "user question",
  "reply": "desired short reply",
  "tone": "informal|formal|teencode",
  "quality_score": 0.0
}
```

## Next
1. Generate or collect 5–10k high-quality samples.
2. Run quality-score skill.
3. Version with DVC.
4. Train with Unsloth QLoRA.
5. Evaluate latency + judge.

Place raw / processed data and training configs here when ready.