from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.trainer.preference import (
    build_preference_pairs,
    format_prompt,
    main,
    token_f1,
    train_preference,
)


def _replies(n: int = 6) -> list[dict[str, object]]:
    return [
        {
            "id": f"gc-{i:04d}",
            "context": f"An: ngữ cảnh số {i}",
            "question": f"Câu hỏi số {i}?",
            "tone": "informal",
            "reference": f"Mình chốt phương án số {i} nhé cả nhà",
            "candidate_reply": "Để mình xem lại rồi báo sau",
        }
        for i in range(n)
    ]


def test_token_f1_basics() -> None:
    assert token_f1("a b c", "a b c") == 1.0
    assert token_f1("", "a") == 0.0
    assert 0.0 < token_f1("a b", "a c") < 1.0


def test_build_pairs_excludes_test_overlap_identical_margin_and_judge_contradictions() -> None:
    replies = _replies(6)
    replies[1]["candidate_reply"] = replies[1]["reference"]  # identical -> dropped
    replies[2]["candidate_reply"] = replies[2]["reference"] + " ok"  # tiny margin -> dropped
    test_rows = [{"id": "gc-0003", "context": "x", "question": "y"}]  # id overlap
    test_rows.append({"id": "other", "context": replies[4]["context"], "question": replies[4]["question"]})
    judge = {"gc-0005": "candidate"}  # judge prefers incumbent -> contradiction

    pairs, stats = build_preference_pairs(
        replies, exclude_records=test_rows, judge_turns=judge, min_margin=0.3
    )
    assert [p["id"] for p in pairs] == ["gc-0000"]
    assert stats == {
        "input": 6,
        "dropped_test_overlap": 2,
        "dropped_identical": 1,
        "dropped_small_margin": 1,
        "dropped_judge_contradiction": 1,
        "kept": 1,
    }
    prompt = format_prompt(pairs[0])
    assert prompt[0]["role"] == "system" and prompt[1]["role"] == "user"
    assert "Ngữ cảnh" in prompt[1]["content"]


def test_cli_build_enforces_min_pairs_and_train_requires_pairs_and_gpu(tmp_path: Path) -> None:
    replies_path = tmp_path / "replies.jsonl"
    replies_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in _replies(4)), encoding="utf-8")
    out = tmp_path / "pairs.jsonl"
    stats_out = tmp_path / "stats.json"
    argv = ["build", "--replies", str(replies_path), "--output", str(out), "--stats-output", str(stats_out)]
    assert main(argv) == 1  # 4 < default 200
    assert json.loads(stats_out.read_text(encoding="utf-8"))["kept"] == 4
    assert main([*argv, "--min-pairs", "4"]) == 0
    assert len(out.read_text(encoding="utf-8").splitlines()) == 4

    with pytest.raises(ValueError, match="at least 200 preference pairs"):
        train_preference(pairs_path=str(out), previous_checkpoint="ckpt", output_dir=str(tmp_path / "o"))
    with pytest.raises(ValueError, match="algo must be one of"):
        train_preference(pairs_path=str(out), previous_checkpoint="ckpt", output_dir=str(tmp_path / "o"), algo="ppo")
    # With enough pairs allowed, a host without GPU packages fails with an actionable error.
    try:
        import unsloth  # noqa: F401
    except Exception:
        with pytest.raises(RuntimeError, match="optional GPU packages"):
            train_preference(
                pairs_path=str(out), previous_checkpoint="ckpt", output_dir=str(tmp_path / "o"), min_pairs=1
            )
