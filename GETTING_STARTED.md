# Start a new project

Runs every stage up to an evaluated baseline on CPU. Work in an empty directory that becomes your project; the framework is installed as a package, not copied into it.

The generator and the `context` / `question` / `reply` schema cover Vietnamese group-chat replies. For another task, replace the collect stage with your own JSONL in that schema.

## 0. Settle what to train

If the project has a goal of its own, follow `skills/grill/SKILL.md` first and get the brief confirmed. The commands below are the synthetic example and need no brief.

## 1. Install

Needs Python 3.10 or newer; check `python3 --version` first, and if it is older call a newer one (for example `python3.12`) to create the venv.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install "git+https://github.com/2tsoftwareapp/data-centric-ml-workflow.git"
export DCMW_PROJECT_ROOT="$PWD"
```

Without a `params.yaml` in the project, bundled defaults apply. The commands below pass the values that matter.

## 2. Collect, clean, score, version

```bash
python3 -m scripts.generator --count 750 --output raw/synthetic.jsonl --report raw/collection_report.json
python3 -m scripts.cleaner --input raw/synthetic.jsonl --output processed/cleaned.jsonl --report processed/processing_report.json
python3 -m scripts.scorer --input processed/cleaned.jsonl --output scored/scored.jsonl --report scored/quality_report.json --threshold 0.85
python3 -m scripts.versioner --input scored/scored.jsonl --output-dir versions/v1.0.0 --version 1.0.0 --changelog CHANGELOG.md --idempotent
```

## 3. Train and evaluate the baseline

```bash
python3 -m scripts.trainer --data-dir versions/v1.0.0 --output-dir models/v1.0.0-baseline --backend baseline
python3 -m scripts.evaluator --checkpoint models/v1.0.0-baseline --test versions/v1.0.0/test.jsonl --output eval/v1.0.0-eval.json
```

The evaluator exits `0` for `KEEP` and `2` for `DISCARD`. `DISCARD` is a valid result, not a broken setup: read `promotion.reasons`, record the run, and improve the data. Do not loosen a gate to pass. With these settings the TF-IDF baseline is expected to be close to the duplicate-rate gate.

## 4. Record the run

Record every run, including `DISCARD`, and note the keep/discard decision in `CHANGELOG.md`:

```bash
python3 -m scripts.leaderboard record --run-id v1.0.0-baseline --method baseline --hardware CPU \
  --eval-report eval/v1.0.0-eval.json --train-meta models/v1.0.0-baseline/checkpoint_meta.json \
  --code-version "<framework commit you installed>" \
  --runs-file eval/runs.jsonl --markdown-file eval/LEADERBOARD.md
```

## Next

- Package and measure latency, only after `KEEP`: `skills/deploy-infer/SKILL.md`.
- GPU fine-tuning needs a CUDA host or Kaggle credentials: `skills/train-eval/SKILL.md`.
- Data versioning with DVC: add your own `dvc.yaml` and remote (`skills/version-split/SKILL.md`).
- Stage-by-stage guidance: `skills/orchestrator/SKILL.md`. These files are in the framework repository, not in the installed package.
