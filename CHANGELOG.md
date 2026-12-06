# Changelog

## v0.1.0 — Vietnamese Group-Chat MVP Pipeline

End-to-end data-centric ML pipeline implemented and verified across all 7 stages:

- **Define (`#1`):** Locked MVP task, JSONL schema, primary metrics (`>= 55%` win-rate, `< 1.5s` p95 latency), quality dimensions, and scope boundaries in `examples/vn-groupchat-mvp/README.md`.
- **Collect (`#2`):** Built deterministic pure-stdlib `scripts/generator/` across 10 Vietnamese group-chat topics and 3 tones (`informal`, `formal`, `teencode`), with contiguous 2–5 turn contexts, zero consecutive repeated words, shingle near-dedup, `pytest` CI, and 750 generated raw samples.
- **Process (`#8`):** Built `scripts/cleaner/` with Unicode NFC normalization, contextual PII masking (`[EMAIL]`, `[PHONE]`, `[ID]`), strict schema/tone enforcement, and exact + near-duplicate removal.
- **Quality-score (`#7`):** Built `scripts/scorer/` (4 dimensions: `relevance`, `completeness`, `uniqueness`, `style`) and tuned MVP threshold to `0.85` (`611/750` kept, `81.5%` keep rate).
- **Version & Split (`#6`):** Built `scripts/versioner/` with SemVer immutability, byte-exact SHA-256 manifests, zero-leakage stratified `train`/`val`/`test` splits (`v1.0.0`), frozen test preservation, `dvc.yaml`, and `.dvc/config`.
- **Train & Eval (`#5`):** Built `scripts/trainer/` (`baseline` + `unsloth` QLoRA paths, replay-buffer continue-training) and `scripts/evaluator/` (wall-clock p50/p95 latency, quality score, token F1, bridge comparison, provenance verification, and `KEEP`/`DISCARD` exit-code gating). Under the strict MVP gate (`v1.0.0`, 91 frozen test turns, `max_dup_rate=0.03`), the TF-IDF `v1.0.0-baseline` recorded `DISCARD` (`dup_rate=0.0769`, `mean_quality_score=0.8678`, `latency_p95_ms=1.60ms`).
- **Deploy & Infer (`#4`):** Built `scripts/deployer/` (`package`, `demo`, `benchmark`) generating Ollama `Modelfile`, `convert_and_quantize.sh`, and latency benchmarking with explicit `model_type` reporting.
- **Orchestration (`#3`):** Added `scripts/run_e2e.py`, `tests/test_e2e_pipeline.py`, updated `skills/orchestrator/SKILL.md`, `README.md`, and `AGENTS.md`.
