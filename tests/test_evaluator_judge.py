from __future__ import annotations

import json

import pytest

from scripts.evaluator import EvalConfig, evaluate_checkpoint
from scripts.scorer.engine import score_samples
from scripts.scorer.models import DEFAULT_DIMENSION_FLOORS, Sample


def test_pairwise_audit_uses_the_same_replies_in_both_orders(tmp_path, monkeypatch):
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
        return "A"  # A position-biased judge disagrees when the replies swap.

    monkeypatch.setattr("scripts.evaluator.judge._run_ollama", fake_ollama)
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
    assert report["judge"]["agreement_rate"] == 0.0
    assert report["judge"]["agreement_by_heuristic"]["candidate"]["order_sensitive"] == 1

    monkeypatch.setattr("scripts.evaluator.judge._run_ollama", lambda *args, **kwargs: "I pick A")
    with pytest.raises(RuntimeError, match="invalid verdict for turn 1"):
        evaluate_checkpoint(EvalConfig(
            checkpoint_dir=str(tmp_path / "candidate"),
            baseline_checkpoint_dir=str(tmp_path / "baseline"),
            test_path=str(test_path),
            judge="judge:latest",
        ))


@pytest.mark.parametrize("reply", [
    "Mua soda chanh muối ở đường Phan Đình Phùng bên quận 1.",
    "Mình đã đặt soda chanh muối cho buổi tân gia rồi.",
])
def test_overlap_guardrail_does_not_measure_grounding(reply):
    sample = Sample(
        raw={},
        context="Cả nhóm sắp ghé tiệm lấy bánh kem mang qua nhà mới.",
        question="Mua thêm soda chanh muối cho buổi tân gia được không?",
        reply=reply,
        tone="informal",
    )
    scored, _ = score_samples([sample])
    assert scored[0].dimensions["relevance"] >= DEFAULT_DIMENSION_FLOORS["relevance"]
