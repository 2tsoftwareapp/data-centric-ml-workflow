from __future__ import annotations

import json

import pytest

from scripts.evaluator import EvalConfig, evaluate_checkpoint
from scripts.evaluator.cli import build_parser
from scripts.evaluator.judge import judge_pairs
from scripts.scorer.engine import score_samples
from scripts.scorer.models import DEFAULT_DIMENSION_FLOORS, Sample


@pytest.mark.parametrize(("verdicts", "expected", "match_rate"), [
    (("A", "A"), "order_sensitive", 0.0),
    (("**A**", "Answer: B."), "candidate", 1.0),
    (("TIE", "TIE"), "tie", 0.0),
    (("TIE\n\nExplanation: Neither reply answers.", "TIE\n\nCả hai đều thiếu."), "tie", 0.0),
    (("A\n\nReason: clearer.", "B\n\nLý do: ngắn gọn."), "candidate", 1.0),
    (("I pick A", "B"), "invalid", None),
])
def test_pairwise_audit_uses_the_same_replies_in_both_orders(
    tmp_path, monkeypatch, verdicts, expected, match_rate
):
    test_path = tmp_path / "test.jsonl"
    record = {
        "id": "test-1",
        "context": "Lễ tân: Phòng B còn trống sau 14 giờ.",
        "question": "Phòng B lúc 14 giờ đã được giữ chưa ạ?",
        "reply": "Dạ phòng B lúc 14 giờ còn trống. Mình cần hỏi lễ tân để giữ phòng ạ.",
        "tone": "formal",
    }
    test_path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    candidate, baseline = record["reply"], "Mình đặt phòng B rồi."
    calls = []
    outputs = iter(verdicts)

    class Predictor:
        def __init__(self, reply):
            self.reply = reply

        def predict(self, context, question, tone):
            return self.reply

    monkeypatch.setattr("scripts.evaluator.engine.load_eval_model", lambda config: Predictor(candidate))
    monkeypatch.setattr("scripts.evaluator.engine.load_checkpoint_model", lambda path: Predictor(baseline))
    monkeypatch.setattr(
        "scripts.evaluator.judge.ollama_model_metadata",
        lambda model, timeout_sec: {"ollama_manifest_digest": "judge-digest", "ollama_version": "0.40.21"},
    )

    def fake_ollama(messages, model, **options):
        assert model == "judge:latest"
        assert options["temperature"] == 0.0
        prompt = json.loads(messages[1]["content"])
        assert prompt["tone"] == "formal"
        calls.append((prompt["A"], prompt["B"]))
        return next(outputs)

    monkeypatch.setattr("scripts.evaluator.judge.run_ollama_chat", fake_ollama)
    report = evaluate_checkpoint(EvalConfig(
        checkpoint_dir=str(tmp_path / "candidate"),
        baseline_checkpoint_dir=str(tmp_path / "baseline"),
        test_path=str(test_path),
        allow_unverified_test=True,
        judge="judge:latest",
    )).to_dict()

    assert calls == [(candidate, baseline), (baseline, candidate)]
    assert report["bridge"]["candidate_win_rate"] == 1.0
    assert report["promotion"]["decision"] == "KEEP"
    assert report["pairwise_details"][0]["id"] == "test-1"
    assert report["pairwise_details"][0]["candidate_reply"] == candidate
    assert report["pairwise_details"][0]["baseline_reply"] == baseline
    assert report["judge"]["agreement_rate"] == match_rate
    assert report["judge"]["agreement_by_heuristic"]["candidate"][expected] == 1

    details = evaluate_checkpoint(EvalConfig(
        checkpoint_dir=str(tmp_path / "candidate"),
        baseline_checkpoint_dir=str(tmp_path / "baseline"),
        test_path=str(test_path),
        pairwise_details=True,
    )).to_dict()
    assert details["pairwise_details"] == report["pairwise_details"]
    assert "judge" not in details


def test_judge_skips_identical_replies_and_reports_transport_errors(monkeypatch):
    turn = {
        "index": 1,
        "id": "turn-1",
        "context": "Còn chờ xác nhận.",
        "question": "Xong chưa?",
        "tone": "informal",
        "candidate_reply": "Chưa thấy xác nhận.",
        "baseline_reply": "Chưa thấy xác nhận.",
        "heuristic": "tie",
    }
    monkeypatch.setattr(
        "scripts.evaluator.judge.ollama_model_metadata",
        lambda model, timeout_sec: {"ollama_manifest_digest": "judge-digest"},
    )

    def unavailable(*args, **kwargs):
        raise RuntimeError("server unavailable")

    monkeypatch.setattr("scripts.evaluator.judge.run_ollama_chat", unavailable)
    assert judge_pairs([turn], "judge", 42)["agreement_rate"] == 1.0
    different = {**turn, "index": 2, "baseline_reply": "Xong rồi."}
    report = judge_pairs([turn, different], "judge", 42)
    assert report["error"] == "Judge stopped at turn 2: server unavailable"
    assert report["judged_turns"] == 1
    assert report["agreement_rate"] == 1.0
    assert report["agreement_by_heuristic"]["tie"]["not_judged"] == 1
    same_model = judge_pairs([turn], "judge", 42, candidate_manifest_digest="judge-digest")
    assert "same Ollama model manifest" in same_model["error"]
    assert same_model["judged_turns"] == 0
    assert same_model["agreement_rate"] is None

    # Invalid verdicts are also excluded from the agreement_rate denominator.
    invalid_outputs = iter(["I pick A", "B"])
    monkeypatch.setattr("scripts.evaluator.judge.run_ollama_chat", lambda *a, **kw: next(invalid_outputs))
    mixed = judge_pairs([turn, different], "judge", 42)
    assert mixed["judged_turns"] == 1
    assert mixed["agreement_rate"] == 1.0
    assert mixed["agreement_by_heuristic"]["tie"]["invalid"] == 1


def test_pairwise_flags_and_config_validation():
    cli = build_parser().parse_args([
        "--checkpoint", "candidate", "--test", "frozen.jsonl", "--output", "eval.json",
        "--baseline-checkpoint", "baseline", "--pairwise-details", "--judge", "judge:latest",
    ])
    assert cli.pairwise_details is True
    assert cli.judge == "judge:latest"
    with pytest.raises(ValueError, match="require a baseline checkpoint"):
        EvalConfig(checkpoint_dir="candidate", test_path="frozen.jsonl", judge="judge")
    with pytest.raises(ValueError, match="separate Ollama models"):
        EvalConfig(
            checkpoint_dir="candidate", test_path="frozen.jsonl",
            baseline_checkpoint_dir="baseline", infer_backend="ollama",
            model_name="same", judge="same:latest",
        )


@pytest.mark.parametrize("reply", [
    "Mua soda chanh muối ở đường Phan Đình Phùng bên quận 1.",
    "Mình đã đặt soda chanh muối cho buổi tân gia rồi.",
])
def test_overlap_guardrail_does_not_measure_grounding(reply):
    # A lexical relevance score and a grounding judgment measure different properties.
    sample = Sample(
        raw={},
        context="Cả nhóm sắp ghé tiệm lấy bánh kem mang qua nhà mới.",
        question="Mua thêm soda chanh muối cho buổi tân gia được không?",
        reply=reply,
        tone="informal",
    )
    scored, _ = score_samples([sample])
    assert scored[0].dimensions["relevance"] >= DEFAULT_DIMENSION_FLOORS["relevance"]
