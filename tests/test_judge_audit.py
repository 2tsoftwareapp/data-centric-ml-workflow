from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.evaluator.judge import cohens_kappa, debiased_verdict, judge_pairs
from scripts.evaluator.judge_audit import (
    compare_judges,
    evaluate_calibration,
    main,
    sample_calibration_turns,
)


def _sample_turns(n: int = 18) -> list[dict[str, object]]:
    tones = ("formal", "informal", "teencode")
    heuristics = ("candidate", "baseline", "tie")
    turns = []
    for i in range(n):
        turns.append(
            {
                "index": i + 1,
                "id": f"gc-{i + 1:04d}",
                "context": f"UserA: Context {i}",
                "question": f"Question {i}?",
                "tone": tones[i % 3],
                "candidate_reply": f"Candidate reply {i}",
                "baseline_reply": f"Baseline reply {i}",
                "heuristic": heuristics[(i // 3) % 3],
            }
        )
    return turns


def test_cohens_kappa_and_debiased_verdict() -> None:
    assert debiased_verdict("order_sensitive") == "tie"
    assert debiased_verdict("candidate") == "candidate"
    assert debiased_verdict("invalid") == "invalid"

    assert cohens_kappa([], []) is None
    assert cohens_kappa(["tie", "tie"], ["tie", "tie"]) is None  # degenerate single-class p_e == 1
    with pytest.raises(ValueError, match="lengths must match"):
        cohens_kappa(["tie"], ["tie", "tie"])
    assert cohens_kappa(["candidate", "baseline", "tie"], ["candidate", "baseline", "tie"]) == 1.0
    kappa = cohens_kappa(
        ["candidate", "candidate", "baseline", "tie", "baseline", "tie"],
        ["candidate", "tie", "baseline", "tie", "baseline", "candidate"],
    )
    assert kappa is not None and 0.0 < kappa < 1.0


def test_judge_pairs_records_debiased_metrics_and_excludes_order_sensitive_from_wins() -> None:
    turns = _sample_turns(4)
    # Turn 1: consistent candidate (A then B)
    # Turn 2: order_sensitive (A then A -> candidate then baseline) -> debiased to tie!
    # Turn 3: consistent baseline (B then A)
    # Turn 4: invalid
    responses = iter(["A", "B", "A", "A", "B", "A", "GARBAGE", "A"])

    with (
        patch(
            "scripts.evaluator.judge.ollama_model_metadata",
            return_value={"ollama_manifest_digest": "sha256:judge14b"},
        ),
        patch("scripts.evaluator.judge.run_ollama_chat", side_effect=lambda *a, **kw: next(responses)),
    ):
        report = judge_pairs(turns, "qwen2.5:14b", 42)  # type: ignore[arg-type]

    assert report["judged_turns"] == 3  # invalid excluded
    assert report["order_sensitive_count"] == 1
    assert report["order_sensitive_rate"] == round(1 / 3, 4)
    # 1 candidate win, 1 baseline win, 1 order_sensitive (debiased tie) -> (1 + 0.5*1)/3 = 0.5
    assert report["debiased_win_rate"] == 0.5
    assert report["turns"][1]["outcome"] == "order_sensitive"
    assert report["turns"][1]["debiased_outcome"] == "tie"
    # Ensure verdict JSON never leaks context/replies
    for row in report["turns"]:
        assert "context" not in row
        assert "candidate_reply" not in row
        assert "baseline_reply" not in row


def test_compare_judges_and_stratified_blind_calibration_e2e(tmp_path: Path) -> None:
    turns = _sample_turns(18)
    pairwise_path = tmp_path / "pairwise.json"
    pairwise_path.write_text(json.dumps({"pairwise_details": turns}), encoding="utf-8")

    # 1) Sample blind calibration set stratified across (tone, heuristic)
    blind_path = tmp_path / "blind.jsonl"
    key_path = tmp_path / "key.json"
    assert (
        main(
            [
                "sample-calibration",
                "--input",
                str(pairwise_path),
                "--count",
                "9",
                "--seed",
                "42",
                "--output-blind",
                str(blind_path),
                "--output-key",
                str(key_path),
            ]
        )
        == 0
    )

    blind_rows = [json.loads(ln) for ln in blind_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    key_rows = json.loads(key_path.read_text(encoding="utf-8"))
    assert len(blind_rows) == 9
    assert len(key_rows) == 9
    # Every (tone, heuristic) stratum covered equally (3 tones x 3 heuristics = 9)
    assert len({(r["tone"], r["heuristic"]) for r in key_rows}) == 9
    # Blind sheet must not expose heuristic or model identity
    for row in blind_rows:
        assert "heuristic" not in row
        assert "candidate_reply" not in row
        assert "reply_A" in row and "reply_B" in row

    # 2) Fill blind human verdicts using A/B/TIE
    key_by_idx = {r["index"]: r for r in key_rows}
    for row in blind_rows:
        info = key_by_idx[row["index"]]
        # Human agrees with heuristic on all 9 turns
        target = info["heuristic"]
        if target == "tie":
            row["human_verdict"] = "TIE"
        elif target == "candidate":
            row["human_verdict"] = "A" if info["a_is_candidate"] else "B"
        else:
            row["human_verdict"] = "B" if info["a_is_candidate"] else "A"
    blind_path.write_text("\n".join(json.dumps(r) for r in blind_rows) + "\n", encoding="utf-8")

    # 3) Create two judge verdict JSONs and compare + calibrate
    judge_a = {
        "model": "qwen2.5:7b",
        "turns": [
            {
                "index": r["index"],
                "heuristic": r["heuristic"],
                "outcome": "order_sensitive" if r["heuristic"] == "tie" else r["heuristic"],
            }
            for r in key_rows
        ],
    }
    judge_b = {
        "model": "qwen2.5:14b",
        "turns": [
            {"index": r["index"], "heuristic": r["heuristic"], "outcome": r["heuristic"]}
            for r in key_rows
        ],
    }
    ja_path = tmp_path / "judge_7b.json"
    jb_path = tmp_path / "judge_14b.json"
    ja_path.write_text(json.dumps(judge_a), encoding="utf-8")
    jb_path.write_text(json.dumps(judge_b), encoding="utf-8")

    cmp_out = tmp_path / "compare.json"
    assert main(["compare", "--judge-a", str(ja_path), "--judge-b", str(jb_path), "--output", str(cmp_out)]) == 0
    cmp_data = json.loads(cmp_out.read_text(encoding="utf-8"))
    assert cmp_data["shared_judged_turns"] == 9
    assert cmp_data["inter_judge_debiased_agreement"] == 1.0
    assert cmp_data["inter_judge_debiased_kappa"] == 1.0

    cal_out = tmp_path / "calibrate.json"
    assert (
        main(
            [
                "calibrate",
                "--labels",
                str(blind_path),
                "--key",
                str(key_path),
                "--judge",
                f"qwen7b={ja_path}",
                "--judge",
                f"qwen14b={jb_path}",
                "--output",
                str(cal_out),
            ]
        )
        == 0
    )
    cal_data = json.loads(cal_out.read_text(encoding="utf-8"))
    assert cal_data["human_labeled_turns"] == 9
    assert cal_data["raters"]["heuristic"]["accuracy"] == 1.0
    assert cal_data["raters"]["qwen7b"]["raw_accuracy"] == round(6 / 9, 4)
    assert cal_data["raters"]["qwen7b"]["debiased_accuracy"] == 1.0
    assert cal_data["raters"]["qwen7b"]["debiased_cohens_kappa"] == 1.0
    assert cal_data["raters"]["qwen14b"]["raw_cohens_kappa"] == 1.0
    assert "by_stratum" in cal_data["raters"]["qwen14b"]


def test_rejudge_auto_blocks_self_preference_and_validation_guards(tmp_path: Path) -> None:
    turns = _sample_turns(3)
    eval_path = tmp_path / "eval_pairwise.json"
    eval_path.write_text(
        json.dumps(
            {
                "inference": {"ollama_manifest_digest": "sha256:same-model"},
                "pairwise_details": turns,
            }
        ),
        encoding="utf-8",
    )
    out_path = tmp_path / "verdicts.json"
    with patch(
        "scripts.evaluator.judge.ollama_model_metadata",
        return_value={"ollama_manifest_digest": "sha256:same-model"},
    ):
        rc = main(["rejudge", "--input", str(eval_path), "--model", "vn-groupchat-mvp", "--output", str(out_path)])
    assert rc == 1
    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert "same Ollama model manifest" in written["error"]

    # Legacy judge JSON without per-turn heuristic still compares cleanly (debiased_agreement_rate=None).
    legacy = {"model": "qwen2.5:7b", "turns": [{"index": 1, "outcome": "tie"}, {"index": 2, "outcome": "candidate"}]}
    modern = {"model": "qwen2.5:14b", "turns": [{"index": 1, "id": "gc-0001", "outcome": "tie"}, {"index": 2, "id": "gc-0002", "outcome": "candidate"}]}
    cmp_res = compare_judges(legacy, modern)
    assert cmp_res["judge_a"]["debiased_agreement_rate"] is None
    assert cmp_res["inter_judge_debiased_agreement"] == 1.0

    # Turn ID mismatch raises ValueError.
    mismatched = {"model": "qwen2.5:14b", "turns": [{"index": 1, "id": "gc-9999", "outcome": "tie"}]}
    with pytest.raises(ValueError, match="Turn ID mismatch"):
        compare_judges(modern, mismatched)

    # Blind A/B without --key fails cleanly (exit 1).
    blind_only = tmp_path / "blind_only.jsonl"
    blind_only.write_text(json.dumps({"index": 1, "human_verdict": "A"}) + "\n", encoding="utf-8")
    assert main(["calibrate", "--labels", str(blind_only)]) == 1

    # Duplicate index in human labels fails cleanly (exit 1).
    dup_labels = tmp_path / "dup.jsonl"
    dup_labels.write_text(
        json.dumps({"index": 1, "human_verdict": "tie"}) + "\n"
        + json.dumps({"index": 1, "human_verdict": "candidate"}) + "\n",
        encoding="utf-8",
    )
    assert main(["calibrate", "--labels", str(dup_labels)]) == 1
