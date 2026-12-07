"""Validate a candidate training batch against Issue #52 acceptance gates (CPU only).

``python3 -m scripts.batch_validator --batch <scored.jsonl> --frozen-test <test.jsonl>
[--source-prompts <train.jsonl>]`` checks, and exits non-zero when any gate fails:

- size >= ``--min-turns`` (default 250);
- tone balance: each tone within ``--tone-tolerance`` (default 0.10) of an equal share;
- refusal/deferral ratio <= ``--max-refusal-rate`` (default 0.25);
- no id or (context, question) overlap with the frozen test;
- max token Jaccard of batch prompts vs the frozen test (and optionally vs source
  train prompts) <= ``--max-jaccard`` (default 0.14).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
# Vietnamese markers of refusing, deferring or not committing to an answer.
_REFUSAL_MARKERS: tuple[str, ...] = (
    "để mình xem",
    "để mình kiểm tra",
    "để mình hỏi",
    "mình chưa chắc",
    "mình chưa rõ",
    "chưa thể xác nhận",
    "không thể xác nhận",
    "chưa có thông tin",
    "mình không chắc",
    "mình không rõ",
    "mình sẽ báo lại",
    "báo sau",
    "xin lỗi, mình không",
    "chưa chốt",
    "chưa biết",
)


def _load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _tokens(text: str) -> frozenset[str]:
    return frozenset(t.lower() for t in _TOKEN_RE.findall(text))


def _prompt_text(rec: dict[str, Any]) -> str:
    return f"{rec.get('context', '')} {rec.get('question', '')}"


def is_refusal(reply: str) -> bool:
    lowered = " ".join(reply.lower().split())
    return any(marker in lowered for marker in _REFUSAL_MARKERS)


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def max_prompt_jaccard(batch: Sequence[dict[str, Any]], reference: Sequence[dict[str, Any]]) -> float:
    ref_tokens = [_tokens(_prompt_text(r)) for r in reference]
    best = 0.0
    for rec in batch:
        tok = _tokens(_prompt_text(rec))
        for rt in ref_tokens:
            best = max(best, jaccard(tok, rt))
    return round(best, 4)


def validate_batch(
    batch: Sequence[dict[str, Any]],
    frozen_test: Sequence[dict[str, Any]],
    *,
    source_prompts: Sequence[dict[str, Any]] = (),
    min_turns: int = 250,
    tone_tolerance: float = 0.10,
    max_refusal_rate: float = 0.25,
    max_jaccard: float = 0.14,
) -> dict[str, Any]:
    n = len(batch)
    tones = Counter(str(r.get("tone")) for r in batch)
    share = {t: round(c / n, 4) for t, c in sorted(tones.items())} if n else {}
    expected = 1 / len(tones) if tones else 0.0
    tone_ok = bool(tones) and all(abs(s - expected) <= tone_tolerance for s in share.values())

    refusals = sum(1 for r in batch if is_refusal(str(r.get("reply", ""))))
    refusal_rate = round(refusals / n, 4) if n else 0.0

    test_ids = {str(r["id"]) for r in frozen_test if r.get("id")}
    test_prompts = {(str(r.get("context", "")).strip(), str(r.get("question", "")).strip()) for r in frozen_test}
    overlap = [
        str(r.get("id"))
        for r in batch
        if str(r.get("id")) in test_ids
        or (str(r.get("context", "")).strip(), str(r.get("question", "")).strip()) in test_prompts
    ]

    jac_test = max_prompt_jaccard(batch, frozen_test)
    jac_source = max_prompt_jaccard(batch, source_prompts) if source_prompts else None

    gates = {
        "min_turns": n >= min_turns,
        "tone_balance": tone_ok,
        "refusal_rate": refusal_rate <= max_refusal_rate,
        "no_test_overlap": not overlap,
        "jaccard_vs_test": jac_test <= max_jaccard,
        "jaccard_vs_source": True if jac_source is None else jac_source <= max_jaccard,
    }
    return {
        "turns": n,
        "tone_share": share,
        "refusal_rate": refusal_rate,
        "test_overlap_ids": overlap,
        "max_jaccard_vs_test": jac_test,
        "max_jaccard_vs_source": jac_source,
        "gates": gates,
        "passed": all(gates.values()),
    }


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python3 -m scripts.batch_validator", description=__doc__.splitlines()[0])
    p.add_argument("--batch", required=True)
    p.add_argument("--frozen-test", required=True)
    p.add_argument("--source-prompts", default=None)
    p.add_argument("--min-turns", type=int, default=250)
    p.add_argument("--tone-tolerance", type=float, default=0.10)
    p.add_argument("--max-refusal-rate", type=float, default=0.25)
    p.add_argument("--max-jaccard", type=float, default=0.14)
    p.add_argument("--output", default=None)
    args = p.parse_args(argv)
    try:
        report = validate_batch(
            _load(Path(args.batch)),
            _load(Path(args.frozen_test)),
            source_prompts=_load(Path(args.source_prompts)) if args.source_prompts else (),
            min_turns=args.min_turns,
            tone_tolerance=args.tone_tolerance,
            max_refusal_rate=args.max_refusal_rate,
            max_jaccard=args.max_jaccard,
        )
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.output:
        Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
