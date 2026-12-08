"""Validate a candidate training batch against core Issue #52 CPU gates.

``python3 -m scripts.batch_validator --batch <scored.jsonl> --frozen-test <test.jsonl>
--source-prompts <train.jsonl>`` checks these automated gates and exits ``2`` if any fail:

- size >= ``--min-turns`` (default 250);
- 3-tone balance: every required tone (default ``formal,informal,teencode``) present and
  within ``--tone-tolerance`` (default 0.10) of ``1 / len(required_tones)``, with no
  missing/unknown tones;
- refusal/deferral ratio <= ``--max-refusal-rate`` (default 0.25);
- no duplicate ``id`` or normalized ``(context, question)`` within the batch;
- no ``id`` or normalized ``(context, question)`` overlap with ``--frozen-test``;
- max token Jaccard on ``context + question`` vs ``--frozen-test`` and vs
  ``--source-prompts`` <= ``--max-jaccard`` (default 0.14). Pass ``--allow-missing-source``
  only when no source train split exists yet (records ``jaccard_vs_source: "skipped"``).

Note: error-category stratification and val-split size (>= 80 turns) are verified
separately during curation and ``scripts.versioner`` runs.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from scripts.common.text import strip_diacritics, tokenize

DEFAULT_REQUIRED_TONES: tuple[str, ...] = ("formal", "informal", "teencode")

# Chat spellings expanded before diacritics are removed, so that e.g. "tối" (evening)
# and "ê" (interjection) are never read as the pronouns "tôi"/"t" and "e".
_TEENCODE: dict[str, str] = {
    **dict.fromkeys(("mik", "mk", "m", "t", "tui"), "mình"),
    **dict.fromkeys(("hok", "khum", "hong", "hông", "k", "ko"), "không"),
    **dict.fromkeys(("bít", "bik"), "biết"),
    "e": "em",
    "dc": "được",
    "đc": "được",
}

# A bare "minh" after a form of address is the name Minh, not the pronoun "mình".
# Only unambiguous spellings are listed ("co minh" could be "có mình").
_NAME_MINH = re.compile(r"\b(anh|chị|chi|bạn|cô|chú|bác|ông|bà|thầy|bé|thằng)\s+minh\b")

# Contextual regexes for Vietnamese refusal/deferral/non-committal replies, matched
# against diacritic-free text so unaccented chat is covered too.
# Anchored or phrasing-specific to avoid flagging direct answers such as
# "Ai chưa biết đường thì nhắn mình nhé, 19h tập trung ở cổng".
_REFUSAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:de (?:minh|em)|(?:minh|em) se)\s+(?:xem lai|kiem tra|hoi lai|hoi them|check lai)\b"),
    re.compile(r"\b(?:minh|em)\s+(?:chua chac|khong chac|chua ro|khong ro|khong biet nua|chua biet nua|chua co thong tin)\b"),
    re.compile(r"\b(?:chua the|khong the)\s+(?:xac nhan|chot|tra loi)\b"),
    re.compile(r"\b(?:xin loi|sr|sorry)[,.]?\s*(?:minh|em)?\s*(?:chua|khong)\s+(?:biet|ro|chac|the|co thong tin)\b"),
    re.compile(r"(?:^|[,.!?]\s*)(?:minh\s+)?(?:chua chot|chua quyet|de sau|hen dip khac|roi bao lai sau|bao lai sau)\b"),
)


def _load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _extract_fields(rec: dict[str, Any]) -> tuple[str, str, str]:
    """Extract (context, question, reply) supporting scorer schema aliases."""
    context = str(rec.get("context") or "").strip()
    question = str(rec.get("question") or rec.get("input") or rec.get("prompt") or "").strip()
    reply = str(rec.get("reply") or rec.get("output") or rec.get("response") or "").strip()
    return context, question, reply


def _prompt_key(rec: dict[str, Any]) -> tuple[str, str] | None:
    ctx, q, _ = _extract_fields(rec)
    norm_ctx = " ".join(ctx.lower().split())
    norm_q = " ".join(q.lower().split())
    if not norm_ctx and not norm_q:
        return None
    return (norm_ctx, norm_q)


def _prompt_tokens(rec: dict[str, Any]) -> frozenset[str]:
    ctx, q, _ = _extract_fields(rec)
    return frozenset(tokenize(f"{ctx} {q}"))


def is_refusal(reply: str) -> bool:
    """Detect non-committal/refusal/deferral replies without flagging direct answers."""
    lowered = " ".join(unicodedata.normalize("NFC", reply).lower().split())
    lowered = _NAME_MINH.sub(r"\1 _", lowered)
    expanded = re.sub(r"\w+", lambda m: _TEENCODE.get(m[0], m[0]), lowered)
    folded = strip_diacritics(expanded)
    return any(pat.search(folded) for pat in _REFUSAL_PATTERNS)


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def max_prompt_jaccard(batch: Sequence[dict[str, Any]], reference: Sequence[dict[str, Any]]) -> float:
    ref_tokens = [_prompt_tokens(r) for r in reference]
    best = 0.0
    for rec in batch:
        tok = _prompt_tokens(rec)
        for rt in ref_tokens:
            best = max(best, jaccard(tok, rt))
    return round(best, 4)


def validate_batch(
    batch: Sequence[dict[str, Any]],
    frozen_test: Sequence[dict[str, Any]],
    *,
    source_prompts: Sequence[dict[str, Any]] | None = None,
    required_tones: Sequence[str] = DEFAULT_REQUIRED_TONES,
    min_turns: int = 250,
    tone_tolerance: float = 0.10,
    max_refusal_rate: float = 0.25,
    max_jaccard: float = 0.14,
) -> dict[str, Any]:
    n = len(batch)
    req_tones = tuple(t.strip().lower() for t in required_tones if t.strip())
    if not req_tones:
        raise ValueError("required_tones must be non-empty")

    raw_tones = Counter(
        str(r["tone"]).strip().lower() if isinstance(r.get("tone"), str) and r["tone"].strip() else "<missing>"
        for r in batch
    )
    share: dict[str, float] = {t: round(raw_tones.get(t, 0) / n, 4) if n else 0.0 for t in req_tones}
    unexpected_tones = sorted(t for t in raw_tones if t not in req_tones)
    for ut in unexpected_tones:
        share[ut] = round(raw_tones[ut] / n, 4) if n else 0.0

    expected = 1.0 / len(req_tones)
    tone_ok = (
        n > 0
        and not unexpected_tones
        and all(abs(share[t] - expected) <= tone_tolerance for t in req_tones)
    )

    refusals = sum(1 for r in batch if is_refusal(_extract_fields(r)[2]))
    refusal_rate = round(refusals / n, 4) if n else 0.0

    seen_ids: set[str] = set()
    seen_prompts: set[tuple[str, str]] = set()
    intra_dup_ids: list[str] = []
    for r in batch:
        rid = str(r.get("id") or "")
        pkey = _prompt_key(r)
        if (rid and rid in seen_ids) or (pkey is not None and pkey in seen_prompts):
            intra_dup_ids.append(rid or "<no-id>")
        if rid:
            seen_ids.add(rid)
        if pkey is not None:
            seen_prompts.add(pkey)

    test_ids = {str(r["id"]) for r in frozen_test if r.get("id")}
    test_prompts = {k for r in frozen_test if (k := _prompt_key(r)) is not None}
    overlap = [
        str(r.get("id"))
        for r in batch
        if str(r.get("id")) in test_ids
        or ((pk := _prompt_key(r)) is not None and pk in test_prompts)
    ]

    jac_test = max_prompt_jaccard(batch, frozen_test)
    jac_source = max_prompt_jaccard(batch, source_prompts) if source_prompts is not None else None

    gates: dict[str, bool | str] = {
        "min_turns": n >= min_turns,
        "tone_balance": tone_ok,
        "refusal_rate": refusal_rate <= max_refusal_rate,
        "no_intra_batch_duplicates": not intra_dup_ids,
        "no_test_overlap": not overlap,
        "jaccard_vs_test": jac_test <= max_jaccard,
        "jaccard_vs_source": "skipped" if jac_source is None else (jac_source <= max_jaccard),
    }
    passed = all(v is True for v in gates.values() if v != "skipped")
    return {
        "turns": n,
        "required_tones": list(req_tones),
        "unexpected_tones": unexpected_tones,
        "tone_share": share,
        "refusal_rate": refusal_rate,
        "intra_batch_duplicate_ids": intra_dup_ids,
        "test_overlap_ids": overlap,
        "max_jaccard_vs_test": jac_test,
        "max_jaccard_vs_source": jac_source,
        "gates": gates,
        "passed": passed,
    }


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python3 -m scripts.batch_validator", description=__doc__.splitlines()[0])
    p.add_argument("--batch", required=True)
    p.add_argument("--frozen-test", required=True)
    p.add_argument(
        "--source-prompts",
        action="append",
        default=None,
        help="Earlier train/val JSONL to check prompt Jaccard against; repeat for every earlier version.",
    )
    p.add_argument(
        "--allow-missing-source",
        action="store_true",
        help="Allow omitting --source-prompts (marks jaccard_vs_source as 'skipped').",
    )
    p.add_argument(
        "--tones",
        default=",".join(DEFAULT_REQUIRED_TONES),
        help="Comma-separated required tones (default: formal,informal,teencode).",
    )
    p.add_argument("--min-turns", type=int, default=250)
    p.add_argument("--tone-tolerance", type=float, default=0.10)
    p.add_argument("--max-refusal-rate", type=float, default=0.25)
    p.add_argument("--max-jaccard", type=float, default=0.14)
    p.add_argument("--output", default=None)
    args = p.parse_args(argv)
    try:
        if args.source_prompts is None and not args.allow_missing_source:
            raise ValueError(
                "--source-prompts is required to verify Jaccard vs source train prompts "
                "(pass --allow-missing-source explicitly to skip)."
            )
        required_tones = [t.strip() for t in args.tones.split(",") if t.strip()]
        report = validate_batch(
            _load(Path(args.batch)),
            _load(Path(args.frozen_test)),
            source_prompts=(
                [r for src in args.source_prompts for r in _load(Path(src))] if args.source_prompts else None
            ),
            required_tones=required_tones,
            min_turns=args.min_turns,
            tone_tolerance=args.tone_tolerance,
            max_refusal_rate=args.max_refusal_rate,
            max_jaccard=args.max_jaccard,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
