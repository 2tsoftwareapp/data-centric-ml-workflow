---
name: deploy-infer
description: Prepare a kept model for fast inference (quantization, packaging, simple serving). Optional stage after a version is kept.
---

# Deploy & Infer Skill

## When to use
After a model version has been kept and needs to be served or demoed.

## Steps
1. Convert to efficient format (GGUF, ONNX, etc.) if needed.
2. Apply quantization suitable for target hardware.
3. Create a simple inference wrapper or API.
4. Measure real latency on target environment.
5. Add basic safety / length constraints if required.
6. Document how to run the demo.

## Rules
- Latency must be measured on the actual deployment stack.
- Do not claim speed improvements without numbers.
- Keep the original checkpoint for future continue-training.

## Output
- Inference package / script
- Latency numbers
- Usage instructions