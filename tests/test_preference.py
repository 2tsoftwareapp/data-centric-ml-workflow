from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.trainer.preference import (
    _load_judge_turns,
    _resolve_sft_lineage,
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
    test_rows = [
        {"id": "gc-0003", "context": "x", "question": "y"},
        {"id": "other", "context": "  AN: NGỮ   CẢNH SỐ 4 ", "question": "câu hỏi số 4?"},
        {"id": "blank", "context": "", "question": ""},
    ]
    judge = {"gc-0000": "baseline", "gc-0005": "candidate"}  # judge prefers incumbent on gc-0005 -> contradiction

    pairs, stats = build_preference_pairs(
        replies, exclude_records=test_rows, judge_turns=judge, min_margin=0.3
    )
    assert [p["id"] for p in pairs] == ["gc-0000"]
    assert stats["input"] == 6
    assert stats["dropped_test_overlap"] == 2
    assert stats["dropped_identical"] == 1
    assert stats["dropped_small_margin"] == 1
    assert stats["dropped_judge_contradiction"] == 1
    assert stats["kept"] == 1
    assert stats["f1_gap_summary"]["min"] == pairs[0]["f1_gap"]

    # Passing a judge file with zero ID overlap (e.g. frozen-test verdicts) must fail closed.
    with pytest.raises(ValueError, match="None of the reply IDs matched --judge"):
        build_preference_pairs(replies, judge_turns={"frozen-test-999": "baseline"})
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


def test_judge_loader_cli_exclude_judge_and_sft_lineage(tmp_path: Path) -> None:
    replies_path = tmp_path / "replies.jsonl"
    replies_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in _replies(4)), encoding="utf-8")
    exclude_path = tmp_path / "test.jsonl"
    exclude_path.write_text(json.dumps({"id": "gc-0000", "context": "x", "question": "y"}) + "\n", encoding="utf-8")
    judge_path = tmp_path / "judge.json"
    judge_path.write_text(
        json.dumps(
            {
                "turns": [
                    {"id": "gc-0001", "outcome": "candidate"},
                    {"id": "gc-0002", "outcome": "invalid"},
                    {"id": "gc-0003", "outcome": "order_sensitive", "debiased_outcome": "tie"},
                    {"id": "gc-0099", "outcome": None},
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded = _load_judge_turns(judge_path)
    assert loaded == {"gc-0001": "candidate", "gc-0002": "invalid", "gc-0003": "tie"}

    out = tmp_path / "nested" / "pairs.jsonl"
    stats_out = tmp_path / "nested_stats" / "stats.json"
    rc = main([
        "build", "--replies", str(replies_path), "--exclude", str(exclude_path),
        "--judge", str(judge_path), "--min-pairs", "1",
        "--output", str(out), "--stats-output", str(stats_out),
    ])
    assert rc == 0
    st = json.loads(stats_out.read_text(encoding="utf-8"))
    assert st["dropped_test_overlap"] == 1
    assert st["dropped_judge_contradiction"] == 1
    assert st["dropped_judge_unreliable"] == 1
    assert st["kept"] == 1

    # SFT lineage resolution inherits base_model and dataset_version and rejects mismatches.
    sft_dir = tmp_path / "sft_ckpt"
    sft_dir.mkdir()
    (sft_dir / "checkpoint_meta.json").write_text(
        json.dumps({"base_model": "Qwen/Qwen2.5-3B-Instruct", "dataset_version": "1.3.0"}),
        encoding="utf-8",
    )
    assert _resolve_sft_lineage(str(sft_dir)) == ("Qwen/Qwen2.5-3B-Instruct", "1.3.0")
    with pytest.raises(ValueError, match="Conflicting base_model"):
        _resolve_sft_lineage(str(sft_dir), base_model="Qwen/Qwen2.5-1.5B-Instruct")


def test_import_preference_trainer_falls_back_to_trl_experimental_orpo(monkeypatch) -> None:
    import sys
    import types
    from scripts.trainer.preference import _import_preference_trainer

    fake_trl = types.ModuleType("trl")
    fake_trl.DPOConfig = object()  # type: ignore[attr-defined]
    fake_trl.DPOTrainer = object()  # type: ignore[attr-defined]
    fake_trl.ORPOConfig = object()  # type: ignore[attr-defined]
    fake_trl.ORPOTrainer = type("ORPOTrainer", (), {"__module__": "trl"})  # type: ignore[attr-defined]
    fake_exp = types.ModuleType("trl.experimental")
    fake_exp_orpo = types.ModuleType("trl.experimental.orpo")
    fake_exp_orpo.ORPOConfig = object()  # type: ignore[attr-defined]
    fake_exp_orpo.ORPOTrainer = type(
        "ORPOTrainer", (), {"__module__": "trl.experimental.orpo"}
    )  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "trl", fake_trl)
    monkeypatch.setitem(sys.modules, "trl.experimental", fake_exp)
    monkeypatch.setitem(sys.modules, "trl.experimental.orpo", fake_exp_orpo)

    dpo_cfg, dpo_tr = _import_preference_trainer("dpo")
    assert dpo_cfg is fake_trl.DPOConfig and dpo_tr is fake_trl.DPOTrainer

    orpo_cfg, orpo_tr = _import_preference_trainer("orpo")
    assert orpo_cfg is fake_trl.ORPOConfig and orpo_tr.__module__ == "trl"

    del fake_trl.ORPOConfig  # type: ignore[attr-defined]
    del fake_trl.ORPOTrainer  # type: ignore[attr-defined]
    orpo_cfg, orpo_tr = _import_preference_trainer("orpo")
    assert orpo_cfg is fake_exp_orpo.ORPOConfig and orpo_tr.__module__ == "trl.experimental.orpo"
