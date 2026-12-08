# AGENTS.md

Repository instructions for coding agents working in `data-centric-ml-workflow`.

## Using the framework vs. changing it

To build your own project with this framework, follow `GETTING_STARTED.md`; the rules below are for contributors to this repository.

## Skills & Workflows

This repo uses **pstack** (`PickleBoxer/pstack`, Lauren Tan / `@poteto`) alongside project-specific ML pipeline skills:

- **Engineering workflow skills (pstack)**: installed locally in `.agents/skills/` (symlinked to `.claude/skills/` for Claude Code) and tracked in `skills-lock.json`.
  - Start non-trivial engineering work with **`poteto-mode`** (`.agents/skills/poteto-mode/SKILL.md`), which selects a playbook (feature, bug-fix, hillclimb, eval, refactoring, etc.) and enforces verification.
  - For metric-driven ML iteration (data filtering, scoring thresholds, training runs), prefer the `hillclimb` playbook combined with `principle-prove-it-works` and `principle-explain-the-number`.
  - Restore or update pstack skills via `bunx skills install` / `bunx skills update`.
- **ML pipeline domain skills**: located in `skills/`:
  - `skills/orchestrator/SKILL.md` — end-to-end router (`grill → define → data-collection → data-process → quality-score → version-split → train-eval → deploy-infer`).
  - Stage skills: `grill`, `define`, `data-collection`, `data-process`, `quality-score`, `version-split`, `train-eval`, `deploy-infer`.

## Core Invariants

1. **Prove it works**: Never claim a pipeline stage, script, or dataset change works without running it and showing concrete verification output.
2. **Metric-gated promotion**: Never promote a new dataset version or model checkpoint unless it measurably improves the target metric on a frozen test set.
3. **No low-quality data in training**: Filter and reject low-score samples before versioning or continue-training.
4. **Reproducible snapshots**: Version datasets immutably with DVC + Git and record keep/discard decisions in a changelog.
5. **Minimal, grounded changes**: Keep scripts and skills modular, avoid speculative abstractions, and match the planned layout in `README.md`.
6. **PR-only workflow**: Never push directly to `main`. Always branch off `main` (or the parent stack branch), verify tests locally, and open a ready PR linked to its issue (`Closes #<N>` — note that GitHub applies closing keywords only when merged into the default branch `main`, so stacked PRs close their issues once the stack merges to `main` or manually).

## Repository Layout

- `.agents/skills/` — Installed `pstack` skills (source of truth; `.claude/skills/` symlinks here)
- `skills/` — Reusable data-centric ML pipeline skills
- `scripts/` — Installable pipeline implementation package (`pyproject.toml`, consumed by downstream project repos such as private `2tsoftwareapp/vitext`)
- `tests/` — Framework unit and end-to-end tests (project-specific datasets and DVC pipelines live in their own project repositories)
