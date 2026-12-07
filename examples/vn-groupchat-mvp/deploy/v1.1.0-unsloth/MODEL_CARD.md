# Vietnamese group-chat MVP model card

`v1.1.0-unsloth` generates a single short Vietnamese reply from a group-chat context, a question, and a requested tone (`formal`, `informal`, or `teencode`). Use it to draft replies for review in the MVP demo.

**Out of scope.** A person should check facts and schedules before sending a reply. Keep confirmations of bookings, orders, payments and completed actions with the person or system that performed them.

## Training and data

The adapter fine-tunes Qwen2.5-1.5B-Instruct with Unsloth QLoRA on a Kaggle Tesla T4. The tracked run used code `acad515`, 3 epochs, learning rate `2e-4`, LoRA rank 16, sequence length 512 and seed 42. See [the `train_gpu` parameters](../../../../params.yaml) and [training instructions](../../../../skills/train-eval/SKILL.md).

The [v1.1.0 dataset](../../versions/v1.1.0/manifest.json) contains 1,439 filtered synthetic turns (1,008 train, 216 validation, 215 frozen test). The prompts model everyday Vietnamese group-chat situations. Real chat logs and real-world outcome data were outside this evaluation.

## Frozen-test results

Both quality evaluations use the same 215 turns. Win-rate is a heuristic preference score against the TF-IDF baseline, with half credit for ties.

| Run | Hardware | Quality | Heuristic win-rate | p95 | Result |
| --- | --- | ---: | ---: | ---: | --- |
| [LoRA adapter eval](../../eval/v1.1.0-unsloth-eval.json) | Kaggle Tesla T4 | 0.8978 | 74.19% | 982 ms | KEEP |
| [GGUF Q4_K_M eval via Ollama](../../eval/v1.1.0-unsloth-gguf-q4_k_m-ollama-eval.json) | Intel Xeon, 8 vCPU | 0.9101 | 71.63% | 1,653 ms | DISCARD on latency |
| [GGUF Ollama benchmark on CPU](latency_report_ollama.json) | Intel Xeon, 8 vCPU | | | 1,505 ms | Above the 1,500 ms gate |
| [GGUF Ollama benchmark on GPU](latency_report_ollama_t4.json) | Kaggle, one Tesla T4 used | | | 407 ms | Below the 1,500 ms gate |

The T4 Ollama run measures serving latency. The GGUF frozen-test quality and promotion report above comes from the CPU evaluation. Both model evaluations recorded zero empty replies, zero exact duplicates and zero off-topic predictions under the automated overlap metric. The [24-turn manual sample](quality_sample.md) identified one off-topic reply with an invented address, unsupported confirmations of actions, echoing of context, and lighter teencode than the references.

## Restore and run

Configure an authorized [shared DVC remote](../../../../infra/fptcloud/README.md) and install the DVC backend for that remote. Run from the repository root.

```bash
mvp=examples/vn-groupchat-mvp
deploy="$mvp/deploy/v1.1.0-unsloth"
dvc pull "$deploy/vn-groupchat-mvp-Q4_K_M.gguf.dvc"
ollama create vn-groupchat-mvp -f "$deploy/Modelfile"
python3 -m scripts.deployer demo --backend ollama --model-name vn-groupchat-mvp \
  --tone informal --context "An: Nhóm mình gặp ở cổng lúc 18h nhé." \
  --question "Mấy giờ tập trung?"
```

The GGUF is about 986 MB and has MD5 `e1be072ff9b6447c39aa8e2874350e7b`. For continued training or requantization, pull `models/v1.1.0-unsloth.dvc` or `models/v1.1.0-unsloth-merged.dvc` under the same example. See the [deployment guide](../../../../skills/deploy-infer/SKILL.md) for model packaging and benchmark commands.

## License status

The upstream [Qwen2.5-1.5B-Instruct license](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/LICENSE) is Apache 2.0. This repository currently has no LICENSE file and declares no separate license for its code, dataset, or fine-tuned artifacts.
