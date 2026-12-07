"""Offline pairwise judge re-judging, judge comparison, and human calibration CLI (Issue #54).

Subcommands:
- ``rejudge``: Re-score committed ``pairwise_details`` with a stronger Ollama judge model,
  emitting verdict-only JSON (never copying frozen-test contexts/replies into the output).
- ``compare``: Compare two judge verdict JSON files (agreement vs heuristic,
  ``order_sensitive_rate``, ``debiased_win_rate``, inter-judge agreement & Cohen's kappa).
- ``sample-calibration``: Deterministically sample >= 40 turns stratified by
  ``(tone, heuristic)`` into a blind human annotation file (randomized A/B order) + key file.
- ``calibrate``: Compute accuracy and Cohen's kappa of heuristic and judge JSONs against
  independent human gold labels.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import warnings
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .judge import PairwiseTurn, cohens_kappa, debiased_verdict, judge_pairs

_VALID_HUMAN_VERDICTS: frozenset[str] = frozenset({"candidate", "baseline", "tie"})


def _load_pairwise_payload(path: Path) -> tuple[list[PairwiseTurn], str | None]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    details = payload.get("pairwise_details") if isinstance(payload, dict) else payload
    if not isinstance(details, list) or not details:
        raise ValueError(f"{path}: expected non-empty 'pairwise_details' list")
    candidate_digest: str | None = None
    if isinstance(payload, dict):
        infer = payload.get("inference")
        if isinstance(infer, dict):
            raw_digest = infer.get("ollama_manifest_digest")
            if isinstance(raw_digest, str) and raw_digest.strip():
                candidate_digest = raw_digest.strip()
    return details, candidate_digest  # type: ignore[return-value]


def _load_pairwise_turns(path: Path) -> list[PairwiseTurn]:
    turns, _ = _load_pairwise_payload(path)
    return turns


def _extract_judge_block(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("judge"), dict):
        return payload["judge"]
    if isinstance(payload, dict) and isinstance(payload.get("turns"), list):
        return payload
    raise ValueError(f"{path}: expected judge report dict with 'turns'")


def _normalize_turn_map(judge_block: dict[str, Any]) -> dict[int, dict[str, Any]]:
    by_idx: dict[int, dict[str, Any]] = {}
    for row in judge_block.get("turns", []):
        idx = int(row["index"])
        outcome = str(row["outcome"])
        by_idx[idx] = {
            **row,
            "index": idx,
            "outcome": outcome,
            "debiased_outcome": row.get("debiased_outcome") or debiased_verdict(outcome),
        }
    return by_idx


def _summarize_judge(judge_block: dict[str, Any]) -> dict[str, Any]:
    turns = list(_normalize_turn_map(judge_block).values())
    judged = [t for t in turns if t["outcome"] not in {"invalid", "not_judged"}]
    n = len(judged)
    if n == 0:
        return {
            "model": judge_block.get("model", "unknown"),
            "judged_turns": 0,
            "order_sensitive_count": 0,
            "order_sensitive_rate": None,
            "agreement_rate": None,
            "debiased_agreement_rate": None,
            "debiased_win_rate": None,
        }
    os_count = sum(1 for t in judged if t["outcome"] == "order_sensitive")
    cand_wins = sum(1 for t in judged if t["debiased_outcome"] == "candidate")
    ties = sum(1 for t in judged if t["debiased_outcome"] == "tie")
    debiased_win_rate = round((cand_wins + 0.5 * ties) / n, 4)

    agreement_rate = judge_block.get("agreement_rate")
    debiased_agreement_rate = judge_block.get("debiased_agreement_rate")
    if all(t.get("heuristic") in _VALID_HUMAN_VERDICTS for t in judged):
        raw_matches = sum(1 for t in judged if t["outcome"] == t["heuristic"])
        deb_matches = sum(1 for t in judged if t["debiased_outcome"] == t["heuristic"])
        agreement_rate = round(raw_matches / n, 4)
        debiased_agreement_rate = round(deb_matches / n, 4)

    return {
        "model": judge_block.get("model", "unknown"),
        "judged_turns": n,
        "order_sensitive_count": os_count,
        "order_sensitive_rate": round(os_count / n, 4),
        "agreement_rate": agreement_rate,
        "debiased_agreement_rate": debiased_agreement_rate,
        "debiased_win_rate": debiased_win_rate,
    }


def compare_judges(judge_a: dict[str, Any], judge_b: dict[str, Any]) -> dict[str, Any]:
    """Compare two judge verdict dicts on their shared judged turns."""
    map_a = _normalize_turn_map(judge_a)
    map_b = _normalize_turn_map(judge_b)
    shared_indices = sorted(set(map_a) & set(map_b))

    raw_a: list[str] = []
    raw_b: list[str] = []
    deb_a: list[str] = []
    deb_b: list[str] = []
    for idx in shared_indices:
        ta, tb = map_a[idx], map_b[idx]
        if ta.get("id") and tb.get("id") and str(ta["id"]) != str(tb["id"]):
            raise ValueError(
                f"Turn ID mismatch at index {idx}: judge_a={ta['id']!r} vs judge_b={tb['id']!r}"
            )
        if ta["outcome"] in {"invalid", "not_judged"} or tb["outcome"] in {"invalid", "not_judged"}:
            continue
        raw_a.append(ta["outcome"])
        raw_b.append(tb["outcome"])
        deb_a.append(ta["debiased_outcome"])
        deb_b.append(tb["debiased_outcome"])

    shared_n = len(deb_a)
    raw_agree = round(sum(1 for a, b in zip(raw_a, raw_b) if a == b) / shared_n, 4) if shared_n else None
    deb_agree = round(sum(1 for a, b in zip(deb_a, deb_b) if a == b) / shared_n, 4) if shared_n else None

    return {
        "judge_a": _summarize_judge(judge_a),
        "judge_b": _summarize_judge(judge_b),
        "shared_judged_turns": shared_n,
        "inter_judge_raw_agreement": raw_agree,
        "inter_judge_raw_kappa": cohens_kappa(raw_a, raw_b),
        "inter_judge_debiased_agreement": deb_agree,
        "inter_judge_debiased_kappa": cohens_kappa(deb_a, deb_b),
    }


def sample_calibration_turns(
    turns: list[PairwiseTurn],
    *,
    count: int = 45,
    seed: int = 42,
    min_recommended: int = 40,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Balanced round-robin sample across ``(tone, heuristic)`` strata with blind A/B order."""
    if count <= 0:
        raise ValueError("count must be positive")
    if count < min_recommended:
        warnings.warn(
            f"Calibration sample count={count} is below recommended floor ({min_recommended}).",
            RuntimeWarning,
            stacklevel=2,
        )
    if count > len(turns):
        warnings.warn(
            f"Requested count={count} exceeds available turns ({len(turns)}); clamping to {len(turns)}.",
            RuntimeWarning,
            stacklevel=2,
        )
        count = len(turns)

    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[PairwiseTurn]] = defaultdict(list)
    for t in turns:
        buckets[(str(t.get("tone") or "unknown"), str(t["heuristic"]))].append(t)

    for key in sorted(buckets):
        buckets[key].sort(key=lambda r: (str(r.get("id", "")), int(r["index"])))
        rng.shuffle(buckets[key])

    selected: list[PairwiseTurn] = []
    bucket_keys = sorted(buckets)
    # Balanced round-robin across strata (equal representation per (tone, heuristic) bucket).
    while len(selected) < count:
        progressed = False
        for key in bucket_keys:
            if buckets[key] and len(selected) < count:
                selected.append(buckets[key].pop())
                progressed = True
        if not progressed:
            break

    selected.sort(key=lambda r: int(r["index"]))
    blind_rows: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    for t in selected:
        a_is_candidate = bool(rng.getrandbits(1))
        reply_a = t["candidate_reply"] if a_is_candidate else t["baseline_reply"]
        reply_b = t["baseline_reply"] if a_is_candidate else t["candidate_reply"]
        blind_rows.append(
            {
                "index": int(t["index"]),
                "id": t["id"],
                "tone": t.get("tone"),
                "context": t["context"],
                "question": t["question"],
                "reply_A": reply_a,
                "reply_B": reply_b,
                "human_verdict": "",
                "notes": "",
            }
        )
        key_rows.append(
            {
                "index": int(t["index"]),
                "id": t["id"],
                "tone": t.get("tone"),
                "heuristic": t["heuristic"],
                "a_is_candidate": a_is_candidate,
            }
        )
    return blind_rows, key_rows


def _load_human_labels(
    labels_path: Path,
    *,
    key_path: Path | None = None,
) -> tuple[dict[int, str], dict[int, str], dict[int, str], dict[int, str]]:
    """Load human gold labels (candidate|baseline|tie or blind A|B|TIE with key).

    Returns ``(human_labels, heuristic_labels, turn_ids, strata_by_index)``.
    """
    key_map: dict[int, dict[str, Any]] = {}
    if key_path is not None:
        raw_key = json.loads(key_path.read_text(encoding="utf-8"))
        for row in raw_key:
            key_map[int(row["index"])] = row

    text = labels_path.read_text(encoding="utf-8").strip()
    rows = json.loads(text) if text.startswith("[") else [json.loads(ln) for ln in text.splitlines() if ln.strip()]

    human: dict[int, str] = {}
    heuristic_from_key: dict[int, str] = {}
    turn_ids: dict[int, str] = {}
    strata: dict[int, str] = {}
    for row in rows:
        idx = int(row["index"])
        if idx in human:
            raise ValueError(f"Duplicate index {idx} in human labels {labels_path}")
        row_id = str(row["id"]).strip() if row.get("id") else None
        if idx in key_map:
            key_id = str(key_map[idx]["id"]).strip() if key_map[idx].get("id") else None
            if row_id and key_id and row_id != key_id:
                raise ValueError(
                    f"Turn ID mismatch at index {idx}: labels={row_id!r} vs key={key_id!r}"
                )
            if not row_id and key_id:
                row_id = key_id
        raw_v = str(row.get("human_verdict", "")).strip()
        if not raw_v:
            continue
        upper = raw_v.upper()
        if upper in {"A", "B", "TIE"}:
            if upper == "TIE":
                verdict = "tie"
            else:
                if idx not in key_map:
                    raise ValueError(f"Blind verdict {raw_v!r} at index {idx} requires --key")
                a_is_cand = bool(key_map[idx]["a_is_candidate"])
                verdict = ("candidate" if a_is_cand else "baseline") if upper == "A" else ("baseline" if a_is_cand else "candidate")
        else:
            verdict = raw_v.lower()
            if verdict not in _VALID_HUMAN_VERDICTS:
                raise ValueError(f"Invalid human_verdict {raw_v!r} at index {idx}")
        human[idx] = verdict
        if row_id:
            turn_ids[idx] = row_id
        if idx in key_map:
            if key_map[idx].get("heuristic") in _VALID_HUMAN_VERDICTS:
                heuristic_from_key[idx] = str(key_map[idx]["heuristic"])
            tone = str(key_map[idx].get("tone") or "unknown")
            heur = str(key_map[idx].get("heuristic") or "unknown")
            strata[idx] = f"{tone}:{heur}"
    return human, heuristic_from_key, turn_ids, strata


def evaluate_calibration(
    human_labels: dict[int, str],
    *,
    judges: dict[str, dict[str, Any]],
    heuristic_labels: dict[int, str] | None = None,
    turn_ids: dict[int, str] | None = None,
    strata_by_index: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Compute accuracy and Cohen's kappa of heuristic and each judge against human labels."""
    results: dict[str, Any] = {"human_labeled_turns": len(human_labels), "raters": {}}

    if heuristic_labels:
        shared = sorted(set(human_labels) & set(heuristic_labels))
        h_vals = [human_labels[i] for i in shared]
        p_vals = [heuristic_labels[i] for i in shared]
        acc = round(sum(1 for a, b in zip(h_vals, p_vals) if a == b) / len(shared), 4) if shared else None
        results["raters"]["heuristic"] = {
            "compared_turns": len(shared),
            "accuracy": acc,
            "cohens_kappa": cohens_kappa(h_vals, p_vals),
        }

    for name, block in judges.items():
        jmap = _normalize_turn_map(block)
        shared = sorted(
            i for i in (set(human_labels) & set(jmap))
            if jmap[i]["outcome"] not in {"invalid", "not_judged"}
        )
        if turn_ids:
            for idx in shared:
                jid = jmap[idx].get("id")
                if jid and idx in turn_ids and str(jid) != turn_ids[idx]:
                    raise ValueError(
                        f"Turn ID mismatch at index {idx}: labels={turn_ids[idx]!r} vs judge[{name}]={jid!r}"
                    )
        h_vals = [human_labels[i] for i in shared]
        raw_vals = [jmap[i]["outcome"] for i in shared]
        deb_vals = [jmap[i]["debiased_outcome"] for i in shared]
        n = len(shared)
        rater_entry: dict[str, Any] = {
            "compared_turns": n,
            "raw_accuracy": round(sum(1 for a, b in zip(h_vals, raw_vals) if a == b) / n, 4) if n else None,
            "raw_cohens_kappa": cohens_kappa(h_vals, raw_vals),
            "debiased_accuracy": round(sum(1 for a, b in zip(h_vals, deb_vals) if a == b) / n, 4) if n else None,
            "debiased_cohens_kappa": cohens_kappa(h_vals, deb_vals),
        }
        if strata_by_index:
            by_stratum: dict[str, dict[str, Any]] = {}
            grouped: dict[str, list[int]] = defaultdict(list)
            for idx in shared:
                grouped[strata_by_index.get(idx, "unknown")].append(idx)
            for stratum in sorted(grouped):
                idxs = grouped[stratum]
                sh = [human_labels[i] for i in idxs]
                sd = [jmap[i]["debiased_outcome"] for i in idxs]
                by_stratum[stratum] = {
                    "count": len(idxs),
                    "debiased_accuracy": round(sum(1 for a, b in zip(sh, sd) if a == b) / len(idxs), 4),
                }
            rater_entry["by_stratum"] = by_stratum
        results["raters"][name] = rater_entry
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m scripts.evaluator.judge_audit",
        description="Offline pairwise judge debiasing, comparison, and human calibration CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    rej = sub.add_parser("rejudge", help="Re-judge committed pairwise_details with an Ollama judge model.")
    rej.add_argument("--input", required=True, help="Eval JSON containing pairwise_details.")
    rej.add_argument("--model", required=True, help="Ollama judge model (e.g. qwen2.5:14b).")
    rej.add_argument("--seed", type=int, default=42)
    rej.add_argument("--candidate-digest", default=None, help="Optional candidate manifest digest to prevent self-preference.")
    rej.add_argument("--output", required=True, help="Output path for verdict-only JSON (no frozen-test text).")

    cmp_p = sub.add_parser("compare", help="Compare two judge verdict JSON files.")
    cmp_p.add_argument("--judge-a", required=True, help="First judge JSON file.")
    cmp_p.add_argument("--judge-b", required=True, help="Second judge JSON file.")
    cmp_p.add_argument("--output", default=None, help="Optional path to write comparison JSON.")

    samp = sub.add_parser("sample-calibration", help="Create a stratified blind human calibration set.")
    samp.add_argument("--input", required=True, help="Eval JSON containing pairwise_details.")
    samp.add_argument("--count", type=int, default=45, help="Number of turns to sample (default: 45, >= 40).")
    samp.add_argument("--seed", type=int, default=42)
    samp.add_argument("--output-blind", required=True, help="Path for blind JSONL for human annotation (keep out of git).")
    samp.add_argument("--output-key", required=True, help="Path for blinding key JSON.")

    cal = sub.add_parser("calibrate", help="Score judges and heuristic against human gold labels.")
    cal.add_argument("--labels", required=True, help="Human-labeled JSON or JSONL file.")
    cal.add_argument("--key", default=None, help="Blinding key JSON (required when labels use A/B/TIE).")
    cal.add_argument("--judge", action="append", default=[], help="Repeatable NAME=PATH judge verdict JSON.")
    cal.add_argument("--output", default=None, help="Optional path to write calibration report JSON.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "rejudge":
            turns, inferred_digest = _load_pairwise_payload(Path(args.input))
            candidate_digest = args.candidate_digest or inferred_digest
            if candidate_digest is None:
                print(
                    "[judge_audit] Warning: no candidate Ollama manifest digest found in input or "
                    "--candidate-digest; self-preference check cannot verify digest equality.",
                    file=sys.stderr,
                )
            result = judge_pairs(
                turns,
                args.model,
                args.seed,
                candidate_manifest_digest=candidate_digest,
            )
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(_summarize_judge(result), ensure_ascii=False, indent=2))
            return 0 if result["error"] is None else 1

        if args.command == "compare":
            report = compare_judges(_extract_judge_block(Path(args.judge_a)), _extract_judge_block(Path(args.judge_b)))
            if args.output:
                Path(args.output).parent.mkdir(parents=True, exist_ok=True)
                Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0

        if args.command == "sample-calibration":
            turns = _load_pairwise_turns(Path(args.input))
            blind_rows, key_rows = sample_calibration_turns(turns, count=args.count, seed=args.seed)
            b_path = Path(args.output_blind)
            k_path = Path(args.output_key)
            b_path.parent.mkdir(parents=True, exist_ok=True)
            k_path.parent.mkdir(parents=True, exist_ok=True)
            b_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in blind_rows) + "\n",
                encoding="utf-8",
            )
            k_path.write_text(json.dumps(key_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"Wrote {len(blind_rows)} blind calibration turns to {b_path} (key: {k_path})")
            return 0

        human_labels, heuristic_labels, turn_ids, strata = _load_human_labels(
            Path(args.labels),
            key_path=Path(args.key) if args.key else None,
        )
        judges: dict[str, dict[str, Any]] = {}
        for spec in args.judge:
            if "=" not in spec:
                raise ValueError(f"--judge must be NAME=PATH, got {spec!r}")
            name, raw_path = spec.split("=", 1)
            judges[name.strip()] = _extract_judge_block(Path(raw_path.strip()))
        report = evaluate_calibration(
            human_labels,
            judges=judges,
            heuristic_labels=heuristic_labels,
            turn_ids=turn_ids,
            strata_by_index=strata,
        )
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
