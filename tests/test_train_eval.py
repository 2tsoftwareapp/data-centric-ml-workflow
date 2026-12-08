from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import pytest

from scripts.evaluator import (
    BridgeComparison,
    EvalConfig,
    EvalMetrics,
    PromotionDecision,
    decide_promotion,
    evaluate_checkpoint,
    load_checkpoint_model,
)
from scripts.trainer import (
    DEFAULT_SYSTEM_PROMPT,
    TONE_INSTRUCTIONS,
    BaselineModel,
    TrainConfig,
    TrainMetadata,
    build_system_prompt,
    format_chat_sample,
    train_model,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _sample_train_records() -> list[dict]:
    return [
        {
            "id": "s-1",
            "context": "Lan: Trưa nay nhóm mình đi ăn cơm niêu cá kho ở quán đầu ngõ lúc 12h15 nhé.",
            "question": "Mọi người chốt ăn cơm niêu cá kho ở quán đầu ngõ lúc 12h15 không?",
            "reply": "Mình chốt cơm niêu cá kho ở quán đầu ngõ lúc 12h15 nhé, để mình xuống giữ bàn trước.",
            "tone": "informal",
            "topic": "lunch_food",
        },
        {
            "id": "s-2",
            "context": "Minh: Em xin gửi lịch họp chốt backlog lúc 10h00 tại phòng họp lớn tầng 3 ạ.",
            "question": "Anh chị xác nhận tham gia họp chốt backlog lúc 10h00 tại phòng họp lớn tầng 3 nhé ạ?",
            "reply": "Dạ em xác nhận tham gia họp chốt backlog lúc 10h00 tại phòng họp lớn tầng 3 và mang sẵn báo cáo ạ.",
            "tone": "formal",
            "topic": "sprint_meeting",
        },
        {
            "id": "s-3",
            "context": "Tú: Tối nay 19h00 ra sân cầu lông khu C đánh cầu cho khỏe cả team ơi.",
            "question": "Chốt team cầu lông ở sân cầu lông khu C lúc 19h00 tối nay đc ko mng?",
            "reply": "Cho mik 1 suất cầu lông ở sân cầu lông khu C lúc 19h00 tối nay nha, mik mang thêm cầu luôn.",
            "tone": "teencode",
            "topic": "team_sports",
        },
        {
            "id": "s-4",
            "context": "Thảo: Bên QA kiểm tra xong bản vá cổng thanh toán trên staging rồi nhé.",
            "question": "Chiều nay 14h30 mình deploy bản vá cổng thanh toán lên staging luôn nhé?",
            "reply": "Đồng ý deploy bản vá cổng thanh toán lên staging lúc 14h30, mình sẽ trực theo dõi log ngay sau đó.",
            "tone": "informal",
            "topic": "deploy_bugfix",
        },
        {
            "id": "s-5",
            "context": "Vy: Tuần này sinh nhật bạn Nam, nhóm góp quỹ mua bàn phím cơ tặng nhé.",
            "question": "Em xin phép chốt quà bàn phím cơ cho bạn Nam với ngân sách 800 nghìn nhé ạ?",
            "reply": "Dạ phương án tặng bàn phím cơ 800 nghìn cho bạn Nam rất hợp lý ạ, em chuyển khoản góp quỹ ngay.",
            "tone": "formal",
            "topic": "birthday_gift",
        },
    ]


def _sample_test_records() -> list[dict]:
    return [
        {
            "id": "t-1",
            "context": "Huy: Trưa nay trời mát, ra quán đầu ngõ ăn cơm niêu cá kho tầm 12h30 không?",
            "question": "Cả nhóm đi ăn cơm niêu cá kho ở quán đầu ngõ lúc 12h30 luôn nhé?",
            "reply": "Mình đi ăn cơm niêu cá kho ở quán đầu ngõ lúc 12h30 nha, để mình đặt bàn trước.",
            "tone": "informal",
            "topic": "lunch_food",
        },
        {
            "id": "t-2",
            "context": "Đức: Nhóm mình cần họp chốt backlog ở phòng họp lớn tầng 3 lúc 10h30 sáng nay.",
            "question": "Anh chị vào phòng họp lớn tầng 3 họp chốt backlog lúc 10h30 kịp không ạ?",
            "reply": "Dạ em vào phòng họp lớn tầng 3 họp chốt backlog đúng 10h30 ạ.",
            "tone": "formal",
            "topic": "sprint_meeting",
        },
        {
            "id": "t-3",
            "context": "Khoa: Tan làm ra sân cầu lông khu C đánh cầu lúc 19h30 cho vui mng.",
            "question": "Tối nay 19h30 ra sân cầu lông khu C đánh cầu đc ko cả nhà?",
            "reply": "Mik chốt kèo cầu lông sân cầu lông khu C lúc 19h30 nha mng.",
            "tone": "teencode",
            "topic": "team_sports",
        },
    ]


class TestConfigsAndFormatting:
    def test_train_config_validation(self) -> None:
        with pytest.raises(ValueError, match="backend"):
            TrainConfig(data_dir="d", output_dir="o", backend="invalid")
        with pytest.raises(ValueError, match="epochs"):
            TrainConfig(data_dir="d", output_dir="o", epochs=0)
        with pytest.raises(ValueError, match="replay_ratio"):
            TrainConfig(data_dir="d", output_dir="o", replay_ratio=-0.1)
        with pytest.raises(ValueError, match="replay_ratio"):
            TrainConfig(data_dir="d", output_dir="o", replay_ratio=float("inf"))
        assert TrainConfig(data_dir="d", output_dir="o", replay_ratio=2.0).replay_ratio == 2.0
        with pytest.raises(ValueError, match="learning_rate"):
            TrainConfig(data_dir="d", output_dir="o", learning_rate=0.0)
        with pytest.raises(ValueError, match="lora_r"):
            TrainConfig(data_dir="d", output_dir="o", lora_r=0)
        with pytest.raises(ValueError, match="max_seq_length"):
            TrainConfig(data_dir="d", output_dir="o", max_seq_length=32)

    def test_eval_config_validation(self) -> None:
        with pytest.raises(ValueError, match="max_p95_latency_ms"):
            EvalConfig(checkpoint_dir="c", test_path="t", max_p95_latency_ms=0.0)
        with pytest.raises(ValueError, match="min_win_rate"):
            EvalConfig(checkpoint_dir="c", test_path="t", min_win_rate=1.2)
        with pytest.raises(ValueError, match="max_dup_rate"):
            EvalConfig(checkpoint_dir="c", test_path="t", max_dup_rate=-0.1)

    def test_format_chat_sample(self) -> None:
        sample = _sample_train_records()[1]
        formatted = format_chat_sample(sample)
        assert "messages" in formatted
        roles = [msg["role"] for msg in formatted["messages"]]
        assert roles == ["system", "user", "assistant"]
        assert formatted["messages"][0]["content"] == build_system_prompt("formal")
        assert DEFAULT_SYSTEM_PROMPT in build_system_prompt(None)
        assert TONE_INSTRUCTIONS["formal"] in build_system_prompt("formal")
        assert "Ngữ cảnh:" in formatted["messages"][1]["content"]
        assert "Câu hỏi:" in formatted["messages"][1]["content"]
        assert formatted["messages"][2]["content"] == sample["reply"]


class TestTrainer:
    def test_baseline_train_save_load_predict(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "v1"
        ckpt_dir = tmp_path / "ckpt_v1"
        _write_jsonl(data_dir / "train.jsonl", _sample_train_records())
        _write_jsonl(data_dir / "val.jsonl", _sample_test_records())
        (data_dir / "manifest.json").write_text(
            json.dumps({"version": "1.0.0"}), encoding="utf-8"
        )

        meta = train_model(
            TrainConfig(data_dir=str(data_dir), output_dir=str(ckpt_dir), backend="baseline")
        )
        assert isinstance(meta, TrainMetadata)
        assert meta.backend == "baseline"
        assert meta.dataset_version == "1.0.0"
        assert meta.train_samples == 5
        assert meta.val_samples == 3
        assert meta.replay_samples == 0
        assert isinstance(meta.code_version, str) and len(meta.code_version) >= 7
        assert meta.to_dict()["code_version"] == meta.code_version
        assert (ckpt_dir / "model.json").exists()
        assert (ckpt_dir / "checkpoint_meta.json").exists()

        loaded = BaselineModel.load(ckpt_dir)
        reply = loaded.predict(
            context="Trưa nay ăn cơm niêu cá kho ở quán đầu ngõ nhé.",
            question="Mình đi ăn cơm niêu cá kho lúc 12h30 không?",
            tone="informal",
        )
        assert reply.strip()
        assert "cơm niêu cá kho" in reply.lower()
        assert "12h30" in reply

        # Determinism check
        reply2 = loaded.predict(
            context="Trưa nay ăn cơm niêu cá kho ở quán đầu ngõ nhé.",
            question="Mình đi ăn cơm niêu cá kho lúc 12h30 không?",
            tone="informal",
        )
        assert reply == reply2

    def test_continue_training_merges_replay_examples(self, tmp_path: Path) -> None:
        v1_dir = tmp_path / "v1"
        v2_dir = tmp_path / "v2"
        ckpt_v1 = tmp_path / "ckpt_v1"
        ckpt_v2 = tmp_path / "ckpt_v2"

        v1_records = _sample_train_records()
        _write_jsonl(v1_dir / "train.jsonl", v1_records)
        train_model(TrainConfig(data_dir=str(v1_dir), output_dir=str(ckpt_v1)))

        v2_records = [
            {
                "id": "v2-1",
                "context": "Lan: Cuối tuần này đi Đà Lạt bằng xe khách giường nằm nhé.",
                "question": "Mọi người thấy đi Đà Lạt tối thứ Sáu bằng xe khách ổn không?",
                "reply": "Mình thấy đi Đà Lạt bằng xe khách tối thứ Sáu quá hợp lý, sáng tới nơi đi ăn sáng luôn.",
                "tone": "informal",
                "topic": "weekend_travel",
            },
            {
                "id": "v2-2",
                "context": "Minh: Nhóm đặt trà sữa chiều nay lúc 15h00 nhé.",
                "question": "Ai uống trà sữa chiều nay lúc 15h00 báo mình gom đơn nha?",
                "reply": "Cho mình một ly trà sữa ít đường đá riêng lúc 15h00 nha, cảm ơn bạn.",
                "tone": "informal",
                "topic": "coffee_break",
            },
        ]
        _write_jsonl(v2_dir / "train.jsonl", v2_records)

        meta_v2 = train_model(
            TrainConfig(
                data_dir=str(v2_dir),
                output_dir=str(ckpt_v2),
                previous_checkpoint=str(ckpt_v1),
                replay_ratio=0.5,
                seed=42,
            )
        )
        assert meta_v2.train_samples == 2
        assert meta_v2.replay_samples == 1
        assert meta_v2.total_effective_samples == 3
        assert meta_v2.previous_checkpoint == str(ckpt_v1)

        loaded_v2 = BaselineModel.load(ckpt_v2)
        assert len(loaded_v2.entries) == 3
        assert sum(1 for e in loaded_v2.entries if e.get("is_replay")) == 1

    def test_replay_excludes_val_and_test_overlap(self, tmp_path: Path) -> None:
        v1_dir = tmp_path / "v1"
        v2_dir = tmp_path / "v2"
        ckpt_v1 = tmp_path / "ckpt_v1"
        ckpt_v2 = tmp_path / "ckpt_v2"

        v1_records = _sample_train_records()[:3]  # s-1, s-2, s-3
        _write_jsonl(v1_dir / "train.jsonl", v1_records)
        train_model(TrainConfig(data_dir=str(v1_dir), output_dir=str(ckpt_v1)))

        # v2 has new train record; s-1 overlaps val by id, s-2 overlaps test by normalized reply.
        # Only s-3 is safe to replay.
        v2_train = [_sample_train_records()[3]]
        v2_val = [
            {
                "id": "s-1",
                "context": "Different context",
                "question": "Different question",
                "reply": "Different reply for val overlap by id.",
                "tone": "informal",
            }
        ]
        v2_test = [
            {
                "id": "new-test-id",
                "context": "Different context",
                "question": "Different question",
                "reply": "  " + v1_records[1]["reply"].upper() + "  ",
                "tone": "formal",
            }
        ]
        _write_jsonl(v2_dir / "train.jsonl", v2_train)
        _write_jsonl(v2_dir / "val.jsonl", v2_val)
        _write_jsonl(v2_dir / "test.jsonl", v2_test)

        meta_v2 = train_model(
            TrainConfig(
                data_dir=str(v2_dir),
                output_dir=str(ckpt_v2),
                previous_checkpoint=str(ckpt_v1),
                replay_ratio=1.0,
                seed=42,
            )
        )
        assert meta_v2.replay_samples == 1
        loaded_v2 = BaselineModel.load(ckpt_v2)
        replay_entries = [e for e in loaded_v2.entries if e.get("is_replay")]
        assert len(replay_entries) == 1
        assert replay_entries[0]["id"] == "s-3"

    def test_unsloth_continue_training_rejects_baseline_checkpoint(self, tmp_path: Path) -> None:
        v1_dir = tmp_path / "v1"
        ckpt_v1 = tmp_path / "ckpt_v1"
        ckpt_v2 = tmp_path / "ckpt_v2"
        _write_jsonl(v1_dir / "train.jsonl", _sample_train_records())
        train_model(TrainConfig(data_dir=str(v1_dir), output_dir=str(ckpt_v1), backend="baseline"))

        with pytest.raises(ValueError, match="baseline"):
            train_model(
                TrainConfig(
                    data_dir=str(v1_dir),
                    output_dir=str(ckpt_v2),
                    backend="unsloth",
                    previous_checkpoint=str(ckpt_v1),
                    min_val_samples=0,
                )
            )

    def test_unsloth_backend_raises_clear_error_when_missing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        data_dir = tmp_path / "v1"
        ckpt_dir = tmp_path / "ckpt_unsloth"
        _write_jsonl(data_dir / "train.jsonl", _sample_train_records())

        monkeypatch.setattr("importlib.util.find_spec", lambda name: None)

        with pytest.raises(RuntimeError) as exc_info:
            train_model(
                TrainConfig(
                    data_dir=str(data_dir),
                    output_dir=str(ckpt_dir),
                    backend="unsloth",
                    min_val_samples=0,
                )
            )
        msg = str(exc_info.value)
        assert "unsloth" in msg.lower()
        assert "pip install" in msg.lower()


class TestEvaluator:
    def test_evaluate_checkpoint_keep_and_real_latency(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "v1"
        ckpt_dir = tmp_path / "ckpt_v1"
        test_path = tmp_path / "test.jsonl"
        _write_jsonl(data_dir / "train.jsonl", _sample_train_records())
        _write_jsonl(test_path, _sample_test_records())

        train_model(TrainConfig(data_dir=str(data_dir), output_dir=str(ckpt_dir)))

        report = evaluate_checkpoint(
            EvalConfig(
                checkpoint_dir=str(ckpt_dir),
                test_path=str(test_path),
                allow_unverified_test=True,
            )
        )
        assert report.metrics.num_samples == 3
        assert report.metrics.latency_p50_ms > 0.0
        assert report.metrics.latency_p95_ms >= report.metrics.latency_p50_ms
        assert report.metrics.mean_quality_score >= 0.65
        assert report.metrics.empty_rate == 0.0
        assert report.metrics.off_topic_rate == 0.0
        assert report.metrics.dup_rate == 0.0
        assert report.bridge is None
        assert report.promotion.decision == "KEEP"

    def test_bridge_evaluation_keep_when_candidate_wins(self, tmp_path: Path) -> None:
        weak_dir = tmp_path / "weak_data"
        strong_dir = tmp_path / "strong_data"
        weak_ckpt = tmp_path / "weak_ckpt"
        strong_ckpt = tmp_path / "strong_ckpt"
        test_path = tmp_path / "test.jsonl"

        weak_records = [
            {
                "id": "w-1",
                "context": "Thời tiết hôm nay có mưa nhẹ vào buổi tối.",
                "question": "Tối nay có mưa không mọi người?",
                "reply": "Dự báo thời tiết báo tối nay có thể mưa nhẹ nên nhớ mang áo mưa.",
                "tone": "informal",
            },
        ]
        _write_jsonl(weak_dir / "train.jsonl", weak_records)
        _write_jsonl(strong_dir / "train.jsonl", _sample_train_records())
        _write_jsonl(test_path, _sample_test_records())

        train_model(TrainConfig(data_dir=str(weak_dir), output_dir=str(weak_ckpt)))
        train_model(TrainConfig(data_dir=str(strong_dir), output_dir=str(strong_ckpt)))

        report = evaluate_checkpoint(
            EvalConfig(
                checkpoint_dir=str(strong_ckpt),
                test_path=str(test_path),
                baseline_checkpoint_dir=str(weak_ckpt),
                min_win_rate=0.55,
                allow_unverified_test=True,
            )
        )
        assert report.bridge is not None
        assert report.bridge.candidate_win_rate >= 0.55
        assert report.bridge.quality_delta > 0.0
        assert report.promotion.decision == "KEEP"

    def test_bridge_evaluation_discard_on_win_rate_and_latency_gates(
        self, tmp_path: Path
    ) -> None:
        data_dir = tmp_path / "v1"
        ckpt_dir = tmp_path / "ckpt_v1"
        test_path = tmp_path / "test.jsonl"
        _write_jsonl(data_dir / "train.jsonl", _sample_train_records())
        _write_jsonl(test_path, _sample_test_records())

        train_model(TrainConfig(data_dir=str(data_dir), output_dir=str(ckpt_dir)))

        # Identical candidate vs baseline -> 100% ties -> 0.50 win rate < 0.55 -> DISCARD
        tie_report = evaluate_checkpoint(
            EvalConfig(
                checkpoint_dir=str(ckpt_dir),
                test_path=str(test_path),
                baseline_checkpoint_dir=str(ckpt_dir),
                min_win_rate=0.55,
            )
        )
        assert tie_report.bridge is not None
        assert tie_report.bridge.candidate_win_rate == 0.5
        assert tie_report.bridge.baseline_win_rate == 0.5
        assert tie_report.bridge.tie_rate == 1.0
        assert tie_report.promotion.decision == "DISCARD"
        assert any("candidate_win_rate" in reason for reason in tie_report.promotion.reasons)

        # Bridge run must still enforce min_quality_score floor even when win rate >= min_win_rate
        low_quality_metrics = EvalMetrics(
            num_samples=10,
            mean_quality_score=0.50,
            mean_token_f1=0.40,
            dimension_means={"relevance": 0.5, "completeness": 0.5, "uniqueness": 0.5, "style": 0.5},
            empty_rate=0.0,
            off_topic_rate=0.0,
            dup_rate=0.0,
            latency_p50_ms=10.0,
            latency_p95_ms=20.0,
        )
        winning_bridge = BridgeComparison(
            baseline_checkpoint_dir="old",
            baseline_metrics=low_quality_metrics,
            candidate_wins=9,
            baseline_wins=0,
            ties=1,
            candidate_win_rate=0.95,
            baseline_win_rate=0.05,
            tie_rate=0.1,
            quality_delta=0.10,
            token_f1_delta=0.10,
        )
        floor_decision = decide_promotion(
            low_quality_metrics,
            EvalConfig(
                checkpoint_dir="new",
                test_path="test.jsonl",
                baseline_checkpoint_dir="old",
                min_quality_score=0.65,
                min_win_rate=0.55,
            ),
            bridge=winning_bridge,
        )
        assert floor_decision.decision == "DISCARD"
        assert any("mean_quality_score" in reason for reason in floor_decision.reasons)

        # Synthetic latency gate failure via decide_promotion
        slow_metrics = EvalMetrics(
            num_samples=10,
            mean_quality_score=0.90,
            mean_token_f1=0.60,
            dimension_means={"relevance": 0.9, "completeness": 1.0, "uniqueness": 0.9, "style": 1.0},
            empty_rate=0.0,
            off_topic_rate=0.0,
            dup_rate=0.0,
            latency_p50_ms=800.0,
            latency_p95_ms=1600.0,
        )
        bridge = BridgeComparison(
            baseline_checkpoint_dir="old",
            baseline_metrics=slow_metrics,
            candidate_wins=8,
            baseline_wins=1,
            ties=1,
            candidate_win_rate=0.8,
            baseline_win_rate=0.1,
            tie_rate=0.1,
            quality_delta=0.05,
            token_f1_delta=0.05,
        )
        decision = decide_promotion(
            slow_metrics,
            EvalConfig(
                checkpoint_dir="new",
                test_path="test.jsonl",
                baseline_checkpoint_dir="old",
                max_p95_latency_ms=1500.0,
                min_win_rate=0.55,
            ),
            bridge=bridge,
        )
        assert isinstance(decision, PromotionDecision)
        assert decision.decision == "DISCARD"
        assert any("latency_p95_ms" in reason for reason in decision.reasons)

    def test_unsloth_checkpoint_eval_raises_clear_error_when_missing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ckpt_dir = tmp_path / "ckpt_unsloth"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "checkpoint_meta.json").write_text(
            json.dumps({"backend": "unsloth"}), encoding="utf-8"
        )
        monkeypatch.setattr("importlib.util.find_spec", lambda name: None)

        with pytest.raises(RuntimeError) as exc_info:
            load_checkpoint_model(ckpt_dir)
        msg = str(exc_info.value).lower()
        assert "unsloth" in msg
        assert "pip install" in msg

    def test_frozen_test_verified_against_manifest(self, tmp_path: Path) -> None:
        import hashlib

        data_dir = tmp_path / "v1"
        ckpt_dir = tmp_path / "ckpt_v1"
        test_path = data_dir / "test.jsonl"
        _write_jsonl(data_dir / "train.jsonl", _sample_train_records())
        _write_jsonl(test_path, _sample_test_records())
        expected_sha = hashlib.sha256(test_path.read_bytes()).hexdigest()
        (data_dir / "manifest.json").write_text(
            json.dumps({"version": "1.0.0", "split_sha256": {"test": expected_sha}}),
            encoding="utf-8",
        )

        train_model(TrainConfig(data_dir=str(data_dir), output_dir=str(ckpt_dir)))
        report = evaluate_checkpoint(
            EvalConfig(
                checkpoint_dir=str(ckpt_dir),
                test_path=str(test_path),
            )
        )
        assert report.test_sha256 == expected_sha
        assert report.frozen_test_verified is True
        assert report.promotion.decision == "KEEP"


class TestCLIEndToEnd:
    def test_trainer_and_evaluator_cli_on_mvp_v1(self, tmp_path: Path) -> None:
        from scripts.generator.cli import main as generator_main
        from scripts.versioner.cli import main as versioner_main

        raw_path = tmp_path / "raw.jsonl"
        assert generator_main(
            ["--count", "120", "--seed", "42", "--output", str(raw_path), "--report", str(tmp_path / "gen.json")]
        ) == 0
        v1_dir = tmp_path / "versions" / "v1.0.0"
        assert versioner_main(
            ["--input", str(raw_path), "--output-dir", str(v1_dir), "--version", "1.0.0", "--seed", "42"]
        ) == 0
        ckpt_dir = tmp_path / "mvp_ckpt_v1"
        report_path = tmp_path / "eval_report.json"

        train_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.trainer",
                "--data-dir",
                str(v1_dir),
                "--output-dir",
                str(ckpt_dir),
                "--backend",
                "baseline",
                "--seed",
                "42",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert train_proc.returncode == 0, train_proc.stderr
        train_meta = json.loads(train_proc.stdout)
        assert train_meta["dataset_version"] == "1.0.0"
        assert train_meta["train_samples"] > 0
        assert train_meta["code_version"]
        assert (ckpt_dir / "model.json").exists()
        assert (ckpt_dir / "checkpoint_meta.json").exists()

        eval_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.evaluator",
                "--checkpoint",
                str(ckpt_dir),
                "--test",
                str(v1_dir / "test.jsonl"),
                "--output",
                str(report_path),
                "--max-p95-latency-ms",
                "1500",
                "--min-win-rate",
                "0.55",
                "--no-fail-on-discard",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert eval_proc.returncode == 0, eval_proc.stderr
        assert report_path.exists()
        eval_report = json.loads(report_path.read_text(encoding="utf-8"))
        assert eval_report["metrics"]["num_samples"] > 0
        assert eval_report["frozen_test_verified"] is True
        assert eval_report["test_sha256"]
        assert eval_report["metrics"]["latency_p95_ms"] < 1500.0
        assert eval_report["metrics"]["mean_quality_score"] >= 0.65
        assert eval_report["promotion"]["decision"] in {"KEEP", "DISCARD"}

    def test_evaluator_cli_keep_and_discard_exit_codes(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "v1"
        ckpt_dir = tmp_path / "ckpt_v1"
        test_path = data_dir / "test.jsonl"
        keep_report = tmp_path / "keep.json"
        discard_report = tmp_path / "discard.json"

        _write_jsonl(data_dir / "train.jsonl", _sample_train_records())
        _write_jsonl(test_path, _sample_test_records())
        train_model(TrainConfig(data_dir=str(data_dir), output_dir=str(ckpt_dir)))

        keep_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.evaluator",
                "--checkpoint",
                str(ckpt_dir),
                "--test",
                str(test_path),
                "--output",
                str(keep_report),
                "--allow-unverified-test",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert keep_proc.returncode == 0, keep_proc.stderr
        assert json.loads(keep_report.read_text(encoding="utf-8"))["promotion"]["decision"] == "KEEP"

        discard_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.evaluator",
                "--checkpoint",
                str(ckpt_dir),
                "--baseline-checkpoint",
                str(ckpt_dir),
                "--test",
                str(test_path),
                "--output",
                str(discard_report),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert discard_proc.returncode == 2, discard_proc.stderr
        discard_data = json.loads(discard_report.read_text(encoding="utf-8"))
        assert discard_data["promotion"]["decision"] == "DISCARD"
        assert discard_data["bridge"]["candidate_win_rate"] == 0.5

    def test_frozen_test_verified_false_and_none_discard_unless_allowed(
        self, tmp_path: Path
    ) -> None:
        data_dir = tmp_path / "v1"
        ckpt_dir = tmp_path / "ckpt_v1"
        test_path = data_dir / "test.jsonl"
        _write_jsonl(data_dir / "train.jsonl", _sample_train_records())
        _write_jsonl(test_path, _sample_test_records())
        train_model(TrainConfig(data_dir=str(data_dir), output_dir=str(ckpt_dir)))

        # Missing manifest -> frozen_test_verified is None -> DISCARD by default.
        unverified = evaluate_checkpoint(
            EvalConfig(checkpoint_dir=str(ckpt_dir), test_path=str(test_path))
        )
        assert unverified.frozen_test_verified is None
        assert unverified.promotion.decision == "DISCARD"
        assert any("frozen_test_verified is None" in r for r in unverified.promotion.reasons)

        allowed = evaluate_checkpoint(
            EvalConfig(
                checkpoint_dir=str(ckpt_dir),
                test_path=str(test_path),
                allow_unverified_test=True,
            )
        )
        assert allowed.frozen_test_verified is None
        assert allowed.frozen_test_source is None
        assert allowed.promotion.decision == "KEEP"

        # Mismatched manifest SHA-256 -> frozen_test_verified is False -> DISCARD even with allow_unverified_test=True.
        (data_dir / "manifest.json").write_text(
            json.dumps({"version": "1.0.0", "split_sha256": {"test": "0" * 64}}),
            encoding="utf-8",
        )
        mismatched = evaluate_checkpoint(
            EvalConfig(
                checkpoint_dir=str(ckpt_dir),
                test_path=str(test_path),
                allow_unverified_test=True,
            )
        )
        assert mismatched.frozen_test_verified is False
        assert mismatched.promotion.decision == "DISCARD"
        assert any("frozen_test_verified is False" in r for r in mismatched.promotion.reasons)


def test_collect_hardware_info_and_train_metadata_records_hardware(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import types
    from scripts.trainer.backends import _collect_hardware_info

    # Default local/CPU path always returns platform, python_version, and boolean cuda_available.
    hw_default = _collect_hardware_info()
    assert isinstance(hw_default["platform"], str) and hw_default["platform"]
    assert isinstance(hw_default["python_version"], str) and hw_default["python_version"]
    assert isinstance(hw_default["cuda_available"], bool)

    # Mock CUDA GPU telemetry.
    fake_props = types.SimpleNamespace(name="NVIDIA L4", total_memory=24 * (1024**3))
    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        current_device=lambda: 0,
        device_count=lambda: 1,
        get_device_properties=lambda _idx: fake_props,
        max_memory_allocated=lambda _idx: 6 * (1024**3),
    )
    fake_torch = types.SimpleNamespace(cuda=fake_cuda)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr("importlib.util.find_spec", lambda name: object() if name == "torch" else None)

    hw_cpu_only = _collect_hardware_info(include_gpu=False)
    assert hw_cpu_only["cuda_available"] is False
    assert "gpu_name" not in hw_cpu_only

    hw_gpu = _collect_hardware_info(include_gpu=True)
    assert hw_gpu["cuda_available"] is True
    assert hw_gpu["gpu_name"] == "NVIDIA L4"
    assert hw_gpu["gpu_count"] == 1
    assert hw_gpu["vram_gb"] == 24.0
    assert hw_gpu["peak_vram_gb"] == 6.0

    # End-to-end baseline train_model records hardware in TrainMetadata and checkpoint_meta.json.
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_jsonl(
        data_dir / "train.jsonl",
        [
            {
                "id": "hw-1",
                "context": "Nhóm bàn ăn trưa.",
                "question": "Trưa ăn gì?",
                "reply": "Ăn cơm tấm ở quán đầu ngõ nhé.",
                "tone": "informal",
            }
        ],
    )
    out_dir = tmp_path / "baseline_ckpt"
    meta = train_model(TrainConfig(data_dir=str(data_dir), output_dir=str(out_dir), backend="baseline"))
    assert meta.hardware is not None
    assert meta.hardware["cuda_available"] is False
    saved_meta = json.loads((out_dir / "checkpoint_meta.json").read_text(encoding="utf-8"))
    assert saved_meta["hardware"] == meta.hardware
    assert set(saved_meta["packages"]) == {"trl", "unsloth", "transformers", "peft", "torch"}
    assert saved_meta["trainer_import_source"] is None


def test_collect_package_versions_returns_versions_and_nulls(monkeypatch: pytest.MonkeyPatch) -> None:
    from importlib.metadata import PackageNotFoundError

    from scripts.trainer.backends import _collect_package_versions

    def version(package: str) -> str:
        if package in {"unsloth", "peft"}:
            raise PackageNotFoundError(package)
        return f"{package}-version"

    monkeypatch.setattr("importlib.metadata.version", version)
    assert _collect_package_versions() == {
        "trl": "trl-version",
        "unsloth": None,
        "transformers": "transformers-version",
        "peft": None,
        "torch": "torch-version",
    }


def test_save_merged_dir_validation_and_requirements_train(tmp_path: Path) -> None:
    import re

    with pytest.raises(ValueError, match="only supported with backend='unsloth'"):
        TrainConfig(
            data_dir="data",
            output_dir="out",
            backend="baseline",
            save_merged_dir="out-merged",
        )

    with pytest.raises(ValueError, match="save_merged_dir"):
        TrainConfig(
            data_dir="data",
            output_dir="out",
            backend="unsloth",
            save_merged_dir="   ",
        )

    out_dir = tmp_path / "lora_out"
    with pytest.raises(ValueError, match="non-overlapping"):
        TrainConfig(
            data_dir="data",
            output_dir=str(out_dir),
            backend="unsloth",
            save_merged_dir=str(out_dir),
        )
    with pytest.raises(ValueError, match="non-overlapping"):
        TrainConfig(
            data_dir="data",
            output_dir=str(out_dir),
            backend="unsloth",
            save_merged_dir=str(out_dir / "nested_merged"),
        )

    cfg = TrainConfig(
        data_dir="data",
        output_dir=str(out_dir),
        backend="unsloth",
        save_merged_dir=str(tmp_path / "merged_out"),
    )
    assert cfg.save_merged_dir == str(tmp_path / "merged_out")

    req_path = Path(__file__).resolve().parents[1] / "requirements-train.txt"
    assert req_path.is_file()
    declared: set[str] = set()
    for raw_line in req_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        match = re.match(r"^([A-Za-z0-9_.-]+)", line)
        assert match is not None, f"Unparseable requirement line: {raw_line!r}"
        declared.add(match.group(1).lower())
    assert declared == {
        "torch",
        "transformers",
        "datasets",
        "peft",
        "trl",
        "accelerate",
        "bitsandbytes",
        "unsloth",
    }


@pytest.mark.parametrize(
    ("bf16_supported", "expected_fp16", "expected_bf16"),
    [
        (False, True, False),  # Turing / Tesla T4
        (True, False, True),   # Ampere+ (L4 / A100)
    ],
)
def test_train_unsloth_selects_precision_and_imports_unsloth_first(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bf16_supported: bool,
    expected_fp16: bool,
    expected_bf16: bool,
) -> None:
    import sys
    import types

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_jsonl(data_dir / "train.jsonl", _sample_train_records())
    out_dir = tmp_path / "unsloth_out"

    captured_sft_kwargs: dict[str, object] = {}

    class FakeModel:
        def save_pretrained(self, path: str) -> None:
            Path(path).mkdir(parents=True, exist_ok=True)
            (Path(path) / "adapter_config.json").write_text("{}", encoding="utf-8")

    class FakeTokenizer:
        def apply_chat_template(
            self, messages: list[dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = False
        ) -> str:
            return " ".join(m["content"] for m in messages)

        def save_pretrained(self, path: str) -> None:
            Path(path).mkdir(parents=True, exist_ok=True)
            (Path(path) / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    class FakeFastLanguageModel:
        @staticmethod
        def from_pretrained(**_kwargs: object) -> tuple[FakeModel, FakeTokenizer]:
            return FakeModel(), FakeTokenizer()

        @staticmethod
        def get_peft_model(model: FakeModel, **_kwargs: object) -> FakeModel:
            return model

    class FakeDataset:
        @staticmethod
        def from_list(rows: list[dict[str, str]]) -> list[dict[str, str]]:
            return rows

    class FakeSFTConfig:
        def __init__(self, **kwargs: object) -> None:
            captured_sft_kwargs.update(kwargs)

    class FakeSFTTrainer:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def train(self) -> None:
            pass

    fake_unsloth = types.SimpleNamespace(
        FastLanguageModel=FakeFastLanguageModel,
        is_bfloat16_supported=lambda: bf16_supported,
    )
    fake_datasets = types.SimpleNamespace(Dataset=FakeDataset)
    fake_trl = types.SimpleNamespace(SFTConfig=FakeSFTConfig, SFTTrainer=FakeSFTTrainer)
    fake_peft = types.SimpleNamespace()

    monkeypatch.setitem(sys.modules, "unsloth", fake_unsloth)
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    monkeypatch.setitem(sys.modules, "trl", fake_trl)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setattr("importlib.util.find_spec", lambda name: object() if name in {"unsloth", "trl", "peft", "datasets"} else None)

    train_model(
        TrainConfig(
            data_dir=str(data_dir),
            output_dir=str(out_dir),
            backend="unsloth",
            epochs=1,
            min_val_samples=0,
        )
    )

    assert captured_sft_kwargs["fp16"] is expected_fp16
    assert captured_sft_kwargs["bf16"] is expected_bf16
    assert captured_sft_kwargs["max_length"] == 512
    assert "eval_strategy" not in captured_sft_kwargs

    # Static check: unsloth must be imported before datasets/trl inside _train_unsloth.
    backends_src = (
        Path(__file__).resolve().parents[1] / "scripts" / "trainer" / "backends.py"
    ).read_text(encoding="utf-8")
    unsloth_pos = backends_src.index("from unsloth import FastLanguageModel")
    trl_pos = backends_src.index("from trl import SFTConfig")
    assert unsloth_pos < trl_pos


def test_code_version_marks_dirty_tracked_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from scripts.trainer import backends

    outputs = {"rev-parse": "abc1234", "status": ""}

    def fake_run(cmd: list[str], **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(returncode=0, stdout=outputs[cmd[1]] + "\n")

    monkeypatch.setattr(backends.subprocess, "run", fake_run)
    assert backends._get_code_version() == "abc1234"
    outputs["status"] = " M scripts/deployer/infer.py"
    assert backends._get_code_version() == "abc1234-dirty"



def test_evaluate_checkpoint_via_ollama_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.deployer.models import InferenceResult
    from scripts.evaluator.engine import evaluate_checkpoint

    records = [
        {
            "id": "t1",
            "context": "Nam: Trưa nay ăn gì?",
            "question": "Cơm tấm được không?",
            "reply": "Đi cơm tấm góc phố lúc 12h nhé.",
            "tone": "informal",
        },
        {
            "id": "t2",
            "context": "Lan: Họp lúc 3h.",
            "question": "Mình vào phòng nào?",
            "reply": "Vào phòng họp lớn tầng 2 nhé.",
            "tone": "formal",
        },
    ]
    test_path = tmp_path / "versions" / "v9" / "test.jsonl"
    _write_jsonl(test_path, records)
    (tmp_path / "versions" / "v9" / "manifest.json").write_text(
        json.dumps({"split_sha256": {"test": __import__("hashlib").sha256(test_path.read_bytes()).hexdigest()}}),
        encoding="utf-8",
    )
    captured: list[object] = []

    def fake_inference(context: str, question: str, config: object, tone: str | None = None):
        captured.append((context, question, getattr(config, "backend", None), getattr(config, "seed", None), tone))
        reply = "Đi cơm tấm góc phố lúc 12h nhé." if "Cơm tấm" in question else "Vào phòng họp lớn tầng 2 nhé."
        return InferenceResult(reply=reply, latency_ms=10.0, backend="ollama", truncated=False)

    expected_sha = hashlib.sha256(b"stub").hexdigest()

    def fake_open(request, timeout):
        if request.full_url.endswith("/api/version"):
            return BytesIO(b'{"version":"0.20.0"}')
        if request.full_url.endswith("/api/show"):
            assert request.get_method() == "POST"
            assert json.loads(request.data) == {"model": "vn-groupchat-mvp"}
            return BytesIO(json.dumps({
                "modelfile": f"FROM /models/blobs/sha256-{expected_sha}\nTEMPLATE ..."
            }).encode())
        assert request.full_url.endswith("/api/tags")
        return BytesIO(b'{"models":[{"name":"vn-groupchat-mvp:latest","digest":"ollama-manifest"}]}')

    monkeypatch.setattr("scripts.deployer.infer._http_open", fake_open)
    monkeypatch.setattr("scripts.deployer.infer.run_inference", fake_inference)
    ckpt = tmp_path / "deploy" / "model.gguf"
    ckpt.parent.mkdir()
    ckpt.write_text("stub", encoding="utf-8")
    config = EvalConfig(
        checkpoint_dir=str(ckpt),
        test_path=str(test_path),
        infer_backend="ollama",
        model_name="vn-groupchat-mvp",
        seed=42,
    )
    report = evaluate_checkpoint(config)
    # A self-consistent sibling manifest is not enough; provenance is unknown.
    assert report.frozen_test_verified is None
    assert report.frozen_test_source is None
    assert report.infer_backend == "ollama"
    assert report.seed == 42
    assert report.metrics.num_samples == 2
    assert report.metrics.empty_rate == 0.0
    assert report.to_dict()["inference"] == {
        "backend": "ollama",
        "model_name": "vn-groupchat-mvp",
        "seed": 42,
        "temperature": 0.4,
        "num_predict": 128,
        "ollama_version": "0.20.0",
        "ollama_manifest_digest": "ollama-manifest",
        "ollama_blob_sha256": expected_sha,
        "gguf_sha256": expected_sha,
        "gguf_matches_ollama_blob": True,
        "gguf_md5": hashlib.md5(b"stub", usedforsecurity=False).hexdigest(),
    }
    assert len(captured) == 3  # 1 warm-up + 2 measured
    assert captured[0][2] == "ollama" and captured[0][3] == 42
    assert captured[1][4] == "informal"


    ckpt.write_bytes(b"wrong artifact")
    with pytest.raises(ValueError, match="uses blob .* but .* has SHA-256"):
        evaluate_checkpoint(config)
    assert len(captured) == 3

    ckpt.unlink()
    with pytest.warns(RuntimeWarning, match="Could not verify the local GGUF"):
        unverified = evaluate_checkpoint(config).to_dict()["inference"]
    assert unverified["gguf_md5"] is None
    assert unverified["gguf_matches_ollama_blob"] is None


def _make_versions_fixture(tmp_path: Path) -> tuple[Path, Path, str, Path, str]:
    import hashlib

    versions_root = tmp_path / "versions"
    v10_dir = versions_root / "v1.0.0"
    v11_dir = versions_root / "v1.1.0"
    v10_dir.mkdir(parents=True)
    v11_dir.mkdir(parents=True)
    v10_test = v10_dir / "test.jsonl"
    v11_test = v11_dir / "test.jsonl"
    v10_test.write_text('{"id":"t1","context":"a","question":"b","reply":"c","tone":"formal"}\n', encoding="utf-8")
    v11_test.write_text('{"id":"t2","context":"x","question":"y","reply":"z","tone":"informal"}\n', encoding="utf-8")
    v10_sha = hashlib.sha256(v10_test.read_bytes()).hexdigest()
    v11_sha = hashlib.sha256(v11_test.read_bytes()).hexdigest()
    (v10_dir / "manifest.json").write_text(json.dumps({"split_sha256": {"test": v10_sha}}), encoding="utf-8")
    (v11_dir / "manifest.json").write_text(json.dumps({"split_sha256": {"test": v11_sha}}), encoding="utf-8")
    return versions_root, v10_test, v10_sha, v11_test, v11_sha


def test_gguf_eval_verifies_against_canonical_frozen_test_sha(tmp_path: Path) -> None:
    """A GGUF eval is verified against that version's committed manifest SHA, not a sibling file."""
    import hashlib

    from scripts.evaluator.engine import _canonical_frozen_test_source, _verify_frozen_test

    versions_root, _, _, real_test, real_sha = _make_versions_fixture(tmp_path)
    source = _canonical_frozen_test_source(real_sha, dataset_version="1.1.0", versions_root=versions_root)
    assert source is not None and source.endswith("v1.1.0/manifest.json")

    gguf = tmp_path / "model.gguf"
    gguf.write_text("stub", encoding="utf-8")
    verified, reported = _verify_frozen_test(
        gguf,
        real_sha,
        test_path=real_test,
        infer_backend="ollama",
        dataset_version="1.1.0",
        versions_root=versions_root,
    )
    assert verified is True
    assert reported == source

    # Copying test.jsonl + a matching local manifest elsewhere must not pass.
    cloned = tmp_path / "copied"
    cloned.mkdir()
    (cloned / "test.jsonl").write_bytes(real_test.read_bytes() + b"\n")
    (cloned / "manifest.json").write_text(
        json.dumps({"split_sha256": {"test": hashlib.sha256((cloned / "test.jsonl").read_bytes()).hexdigest()}}),
        encoding="utf-8",
    )
    copied_sha = hashlib.sha256((cloned / "test.jsonl").read_bytes()).hexdigest()
    verified, reported = _verify_frozen_test(
        gguf, copied_sha, test_path=cloned / "test.jsonl", infer_backend="ollama", versions_root=versions_root
    )
    assert verified is None
    assert reported is None

    # Checkpoint backend without meta still returns None (no sibling fallback).
    ckpt = tmp_path / "bare_ckpt"
    ckpt.mkdir()
    verified, reported = _verify_frozen_test(
        ckpt, copied_sha, test_path=cloned / "test.jsonl", infer_backend="checkpoint", versions_root=versions_root
    )
    assert verified is None
    assert reported is None


def test_gguf_eval_rejects_frozen_test_sha_from_another_version(tmp_path: Path) -> None:
    """A v1.1.0 model must not verify against the committed v1.0.0 test SHA (leakage)."""
    from scripts.evaluator.engine import _canonical_frozen_test_source, _verify_frozen_test

    versions_root, v10_test, v10_sha, v11_test, v11_sha = _make_versions_fixture(tmp_path)
    assert v10_sha != v11_sha

    assert _canonical_frozen_test_source(v10_sha, dataset_version="1.1.0", versions_root=versions_root) is None
    v11_source = _canonical_frozen_test_source(v11_sha, dataset_version="1.1.0", versions_root=versions_root)
    assert v11_source is not None and v11_source.endswith("v1.1.0/manifest.json")

    gguf = tmp_path / "deploy" / "model.gguf"
    gguf.parent.mkdir()
    gguf.write_text("stub", encoding="utf-8")
    (gguf.parent / "deploy_manifest.json").write_text(
        json.dumps({"evaluated_adapter_meta": {"dataset_version": "1.1.0"}}),
        encoding="utf-8",
    )

    verified, reported = _verify_frozen_test(
        gguf, v10_sha, test_path=v10_test, infer_backend="ollama", versions_root=versions_root
    )
    assert verified is False
    assert reported is None

    verified, reported = _verify_frozen_test(
        gguf, v11_sha, test_path=v11_test, infer_backend="ollama", versions_root=versions_root
    )
    assert verified is True
    assert reported == v11_source

    bare = tmp_path / "bare.gguf"
    bare.write_text("stub", encoding="utf-8")
    verified, reported = _verify_frozen_test(
        bare, v11_sha, test_path=v11_test, infer_backend="ollama", versions_root=versions_root
    )
    assert verified is None
    assert reported is None


def test_ollama_backend_respects_dataset_version_when_checkpoint_has_meta(tmp_path: Path) -> None:
    """Served backends must not fall through to checkpoint_meta.data_dir."""
    import pytest

    from scripts.evaluator.engine import _verify_frozen_test

    versions_root, v10_test, v10_sha, v11_test, v11_sha = _make_versions_fixture(tmp_path)

    ckpt = tmp_path / "merged"
    ckpt.mkdir()
    (ckpt / "checkpoint_meta.json").write_text(
        json.dumps({"dataset_version": "1.1.0", "data_dir": str(versions_root / "v1.0.0")}),
        encoding="utf-8",
    )

    verified, reported = _verify_frozen_test(
        ckpt, v11_sha, test_path=v11_test, infer_backend="ollama", versions_root=versions_root
    )
    assert verified is True
    assert reported is not None and reported.endswith("v1.1.0/manifest.json")

    verified, reported = _verify_frozen_test(
        ckpt, v10_sha, test_path=v10_test, infer_backend="ollama", versions_root=versions_root
    )
    assert verified is False
    assert reported is None

    verified, reported = _verify_frozen_test(
        ckpt,
        v11_sha,
        test_path=v11_test,
        infer_backend="ollama",
        dataset_version="1.1.0",
        versions_root=versions_root,
    )
    assert verified is True

    with pytest.raises(ValueError, match="Conflicting dataset versions"):
        _verify_frozen_test(
            ckpt,
            v11_sha,
            test_path=v11_test,
            infer_backend="ollama",
            dataset_version="1.0.0",
            versions_root=versions_root,
        )


def test_inference_seed_is_shared() -> None:
    from scripts.common.params import DEFAULT_INFERENCE_SEED as common_seed
    from scripts.deployer.models import DEFAULT_INFERENCE_SEED as deploy_seed
    from scripts.evaluator.models import DEFAULT_INFERENCE_SEED as eval_seed

    assert deploy_seed is common_seed
    assert eval_seed is common_seed
    assert common_seed == 42


def test_trainer_metadata_includes_lora_alpha_loss_history_and_meta_output(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from scripts.trainer.backends import _extract_trainer_metrics
    from scripts.trainer.cli import build_parser as build_train_parser

    # Verify CLI accepts --lora-alpha and --meta-output.
    parsed = build_train_parser().parse_args([
        "--data-dir", str(tmp_path / "data"),
        "--output-dir", str(tmp_path / "ckpt"),
        "--lora-r", "16",
        "--lora-alpha", "32",
        "--meta-output", str(tmp_path / "eval/run-train-meta.json"),
    ])
    assert parsed.lora_alpha == 32
    assert parsed.meta_output == str(tmp_path / "eval/run-train-meta.json")

    # Verify TrainConfig validation and effective_lora_alpha default.
    default_cfg = TrainConfig(data_dir=str(tmp_path), output_dir=str(tmp_path / "out"), lora_r=16)
    assert default_cfg.effective_lora_alpha == 16
    custom_cfg = TrainConfig(
        data_dir=str(tmp_path), output_dir=str(tmp_path / "out"), lora_r=16, lora_alpha=32
    )
    assert custom_cfg.effective_lora_alpha == 32
    with pytest.raises(ValueError, match="lora_alpha"):
        TrainConfig(data_dir=str(tmp_path), output_dir=str(tmp_path / "out"), lora_alpha=0)

    # Verify _extract_trainer_metrics parses HF/TRL log_history accurately and filters NaN/inf.
    train_res = SimpleNamespace(training_loss=0.6589123)
    log_hist = [
        {"loss": float("nan"), "epoch": 0.5, "step": 3},
        {"loss": 1.21, "epoch": 1.0, "step": 6},
        {"eval_loss": 1.15, "epoch": 1.0, "step": 6},
        {"loss": 0.84, "epoch": 2.0, "step": 12},
        {"eval_loss": float("inf"), "epoch": 2.0, "step": 12},
        {"eval_loss": 0.92, "epoch": 2.0, "step": 12},
        {"train_runtime": 30.98, "train_loss": 0.6589, "non_serializable": object()},
    ]
    extracted = _extract_trainer_metrics(train_res, log_hist)
    assert extracted["train_loss"] == pytest.approx(0.6589123)
    assert len(extracted["train_loss_history"]) == 2
    assert isinstance(extracted["train_loss_history"][0]["step"], int)
    assert extracted["val_loss"] == pytest.approx(0.92)
    assert len(extracted["val_loss_history"]) == 2

    # Verify _write_trainer_log handles non-JSON-native objects via default=str.
    from scripts.trainer.backends import _read_adapter_lora_config, _write_trainer_log

    log_file = _write_trainer_log(tmp_path, log_hist)
    assert log_file is not None and log_file.is_file()
    assert len(log_file.read_text(encoding="utf-8").splitlines()) == len(log_hist)

    # Verify _read_adapter_lora_config reads actual r and lora_alpha on continue-training.
    adapter_dir = tmp_path / "prev_adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(json.dumps({"r": 8, "lora_alpha": 16}), encoding="utf-8")
    assert _read_adapter_lora_config(adapter_dir) == (8, 16)

    # End-to-end baseline train_model with meta_output writes required keys cleanly.
    data_dir = tmp_path / "v_demo"
    data_dir.mkdir()
    sample = {
        "id": "s-1",
        "context": "Lan: Tối nay đi ăn bún chả không?",
        "question": "Mọi người đi lúc mấy giờ?",
        "reply": "Tầm 19h đi luôn nha mọi người.",
        "tone": "informal",
    }
    (data_dir / "train.jsonl").write_text(json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8")
    (data_dir / "val.jsonl").write_text("", encoding="utf-8")
    (data_dir / "test.jsonl").write_text("", encoding="utf-8")

    out_dir = tmp_path / "ckpt"
    meta_out = tmp_path / "eval/discard-train-meta.json"
    meta = train_model(
        TrainConfig(
            data_dir=str(data_dir),
            output_dir=str(out_dir),
            backend="baseline",
            lora_r=16,
            lora_alpha=32,
            meta_output=str(meta_out),
        )
    )
    assert meta_out.is_file()
    saved = json.loads(meta_out.read_text(encoding="utf-8"))
    ckpt_saved = json.loads((out_dir / "checkpoint_meta.json").read_text(encoding="utf-8"))
    assert saved == ckpt_saved
    for key in (
        "lora_r",
        "lora_alpha",
        "replay_ratio",
        "replay_samples",
        "train_samples",
        "seed",
        "code_version",
        "training_time_sec",
        "train_loss",
        "train_loss_history",
        "val_loss",
        "val_loss_history",
        "hardware",
    ):
        assert key in saved, f"Missing key {key!r}"
    assert saved["lora_alpha"] == 32
    assert meta.to_dict()["lora_alpha"] == 32


def test_bootstrap_bridge_ci_reproducible_and_by_tone_recorded(tmp_path: Path, monkeypatch) -> None:
    from scripts.evaluator.engine import bootstrap_bridge_ci

    # 215-turn deterministic bootstrap check matching historical v1.1.0 counts (152W/48L/15T).
    win_scores = [1.0] * 152 + [0.0] * 48 + [0.5] * 15
    q_diffs = [0.04] * 152 + [-0.01] * 48 + [0.0] * 15
    f_diffs = [0.10] * 152 + [-0.03] * 48 + [0.0] * 15
    ci_a = bootstrap_bridge_ci(win_scores, q_diffs, f_diffs, n_resamples=1000, seed=42)
    ci_b = bootstrap_bridge_ci(win_scores, q_diffs, f_diffs, n_resamples=1000, seed=42)
    assert ci_a == ci_b
    lo, hi = ci_a["win_rate_ci95"]
    point = sum(win_scores) / len(win_scores)
    assert 0.0 <= lo < point < hi <= 1.0
    assert lo > 0.65

    # Verify evaluate_checkpoint populates bootstrap CIs and by_tone on bridge runs.
    test_path = tmp_path / "test.jsonl"
    records = [
        {
            "id": f"t-{i}",
            "context": "Lan: Tối nay nhóm đi ăn bún chả nhé.",
            "question": "Mấy giờ tập trung được?",
            "reply": "Tầm 19h tập trung ở quán bún chả nha mọi người.",
            "tone": ("formal", "informal", "teencode")[i % 3],
        }
        for i in range(6)
    ]
    test_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )

    class _Pred:
        def __init__(self, reply: str) -> None:
            self.reply = reply

        def predict(self, context: str, question: str, tone: str | None) -> str:
            return self.reply

    monkeypatch.setattr(
        "scripts.evaluator.engine.load_eval_model",
        lambda cfg: _Pred("Tầm 19h tập trung ở quán bún chả nha mọi người."),
    )
    monkeypatch.setattr(
        "scripts.evaluator.engine.load_checkpoint_model",
        lambda path: _Pred("Mình đi sau."),
    )
    report = evaluate_checkpoint(
        EvalConfig(
            checkpoint_dir=str(tmp_path / "cand"),
            baseline_checkpoint_dir=str(tmp_path / "base"),
            test_path=str(test_path),
            allow_unverified_test=True,
        )
    ).to_dict()
    bridge = report["bridge"]
    assert bridge["bootstrap_resamples"] == 1000
    assert bridge["bootstrap_seed"] == 42
    assert len(bridge["win_rate_ci95"]) == 2
    assert len(bridge["quality_delta_ci95"]) == 2
    assert len(bridge["token_f1_delta_ci95"]) == 2
    by_tone = bridge["by_tone"]
    assert set(by_tone.keys()) == {"formal", "informal", "teencode"}
    assert sum(b["count"] for b in by_tone.values()) == 6
    assert sum(b["candidate_wins"] for b in by_tone.values()) == bridge["candidate_wins"]


def test_val_split_policy_non_overlapping_and_small_val_warning(tmp_path: Path) -> None:
    from scripts.trainer.cli import build_parser as build_train_parser

    val_path = tmp_path / "val.jsonl"
    parsed = build_train_parser().parse_args([
        "--data-dir", str(tmp_path / "d"),
        "--output-dir", str(tmp_path / "o"),
        "--val", str(val_path),
        "--min-val-samples", "50",
        "--strict-val",
    ])
    assert parsed.val_path == str(val_path)
    assert parsed.min_val_samples == 50
    assert parsed.strict_val is True

    # Small val triggers RuntimeWarning when --val is passed, and ValueError with strict_val=True.
    data_dir = tmp_path / "v_small"
    data_dir.mkdir()
    sample = {
        "id": "s-1",
        "context": "Lan: Tối nay đi ăn bún chả không?",
        "question": "Mọi người đi lúc mấy giờ?",
        "reply": "Tầm 19h đi luôn nha mọi người.",
        "tone": "informal",
    }
    (data_dir / "train.jsonl").write_text(json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8")
    tiny_val = tmp_path / "tiny_val.jsonl"
    tiny_val.write_text(
        json.dumps(
            {
                "id": "v-1",
                "context": "Minh: Cuối tuần đi cà phê không?",
                "question": "Quán nào ngon?",
                "reply": "Ra quán quen gần công ty nhé.",
                "tone": "informal",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.warns(RuntimeWarning, match="below min_val_samples=50"):
        meta = train_model(
            TrainConfig(
                data_dir=str(data_dir),
                output_dir=str(tmp_path / "ckpt_warn"),
                backend="baseline",
                val_path=str(tiny_val),
                min_val_samples=50,
            )
        )
    assert meta.val_samples == 1
    assert meta.val_path == str(tiny_val)
    assert meta.val_sha256 is not None and len(meta.val_sha256) == 64

    # Overlapping ID or prompt between val and train raises ValueError.
    leaking_val = tmp_path / "leaking_val.jsonl"
    leaking_val.write_text(json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="shares 1 ID"):
        train_model(
            TrainConfig(
                data_dir=str(data_dir),
                output_dir=str(tmp_path / "ckpt_leak"),
                backend="baseline",
                val_path=str(leaking_val),
                min_val_samples=0,
            )
        )

    with pytest.raises(ValueError, match="below min_val_samples=50"):
        train_model(
            TrainConfig(
                data_dir=str(data_dir),
                output_dir=str(tmp_path / "ckpt_fail"),
                backend="baseline",
                val_path=str(tiny_val),
                min_val_samples=50,
                strict_val=True,
            )
        )


def test_unsloth_records_val_loss_history_and_epoch_eval_strategy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_jsonl(data_dir / "train.jsonl", _sample_train_records())
    val_file = tmp_path / "external_val.jsonl"
    _write_jsonl(
        val_file,
        [
            {
                "id": "ext-val-1",
                "context": "Hùng: Thứ Sáu họp nhóm nhé.",
                "question": "Họp ở phòng nào?",
                "reply": "Họp ở phòng 302 lúc 10h sáng nhé.",
                "tone": "informal",
            }
        ],
    )

    captured_sft: dict[str, Any] = {}
    captured_trainer: dict[str, Any] = {}

    class _Tok:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            return "chat"

        def save_pretrained(self, out_dir):
            (Path(out_dir) / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    class _Model:
        def save_pretrained(self, out_dir):
            (Path(out_dir) / "adapter_config.json").write_text("{}", encoding="utf-8")

    class _FLM:
        @staticmethod
        def from_pretrained(**kwargs):
            return _Model(), _Tok()

        @staticmethod
        def get_peft_model(model, **kwargs):
            return model

    class _DS:
        @staticmethod
        def from_list(items):
            return items

    class _SFTConfig:
        def __init__(self, **kwargs):
            captured_sft.update(kwargs)

    class _SFTTrainer:
        def __init__(self, **kwargs):
            captured_trainer.update(kwargs)
            self.state = types.SimpleNamespace(
                log_history=[
                    {"epoch": 1.0, "step": 2, "eval_loss": 1.1234},
                    {"epoch": 2.0, "step": 4, "eval_loss": 0.9876},
                ]
            )

        def train(self):
            return None

    monkeypatch.setitem(sys.modules, "unsloth", types.SimpleNamespace(FastLanguageModel=_FLM, is_bfloat16_supported=lambda: False))
    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(Dataset=_DS))
    monkeypatch.setitem(sys.modules, "trl", types.SimpleNamespace(SFTConfig=_SFTConfig, SFTTrainer=_SFTTrainer))
    monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace())
    monkeypatch.setattr("importlib.util.find_spec", lambda name: object() if name in {"unsloth", "trl", "peft", "datasets"} else None)

    out_dir = tmp_path / "ckpt_u"
    meta = train_model(
        TrainConfig(
            data_dir=str(data_dir),
            output_dir=str(out_dir),
            backend="unsloth",
            val_path=str(val_file),
            min_val_samples=0,
            epochs=2,
        )
    )
    assert captured_sft["eval_strategy"] == "epoch"
    assert "eval_dataset" in captured_trainer
    saved = json.loads((out_dir / "checkpoint_meta.json").read_text(encoding="utf-8"))
    assert saved["val_path"] == str(val_file)
    assert len(saved["val_sha256"]) == 64
    assert saved["val_loss"] == pytest.approx(0.9876)
    assert len(saved["val_loss_history"]) == 2
    assert saved["trainer_import_source"] == _SFTTrainer.__module__
    assert set(saved["packages"]) == {"trl", "unsloth", "transformers", "peft", "torch"}
    assert meta.val_loss == pytest.approx(0.9876)


def test_early_stopping_patience_validation_cli_and_best_epoch(tmp_path: Path) -> None:
    from scripts.kaggle_train import build_parser as build_kaggle_parser
    from scripts.kaggle_train import build_trainer_command, resolve_config
    from scripts.trainer.backends import _best_epoch_from_val_history, _best_val_loss_and_epoch
    from scripts.trainer.cli import build_parser as build_train_parser

    parsed = build_train_parser().parse_args([
        "--data-dir", str(tmp_path / "d"),
        "--output-dir", str(tmp_path / "o"),
        "--backend", "unsloth",
        "--lora-r", "16",
        "--lora-alpha", "32",
        "--early-stopping-patience", "2",
    ])
    assert parsed.lora_r == 16
    assert parsed.lora_alpha == 32
    assert parsed.early_stopping_patience == 2

    # Invalid patience or non-unsloth backend rejected up front.
    with pytest.raises(ValueError, match="early_stopping_patience"):
        TrainConfig(data_dir=str(tmp_path / "d"), output_dir=str(tmp_path / "o"), backend="unsloth", early_stopping_patience=0)
    with pytest.raises(ValueError, match="only supported with backend='unsloth'"):
        TrainConfig(data_dir=str(tmp_path / "d"), output_dir=str(tmp_path / "o"), backend="baseline", early_stopping_patience=1)

    assert _best_epoch_from_val_history([]) is None
    assert _best_val_loss_and_epoch([
        {"eval_loss": 2.1, "epoch": 1.0, "step": 10},
        {"eval_loss": 1.85, "epoch": 2.0, "step": 20},
        {"eval_loss": 1.92, "epoch": 3.0, "step": 30},
    ]) == (1.85, 2.0)

    # Early stopping fails closed when validation split is missing or < 200 (even if min_val_samples=0).
    data_dir = tmp_path / "v_tiny"
    data_dir.mkdir()
    sample = {
        "id": "s-1",
        "context": "Lan: Trưa nay ăn bún chả không?",
        "question": "Mấy giờ đi?",
        "reply": "12h đi nha mọi người.",
        "tone": "informal",
    }
    (data_dir / "train.jsonl").write_text(json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty validation split"):
        train_model(
            TrainConfig(
                data_dir=str(data_dir),
                output_dir=str(tmp_path / "out_empty"),
                backend="unsloth",
                early_stopping_patience=1,
            )
        )

    (data_dir / "val.jsonl").write_text(
        json.dumps({**sample, "id": "v-1", "question": "Quán nào ngon?"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="at least 200 validation samples"):
        train_model(
            TrainConfig(
                data_dir=str(data_dir),
                output_dir=str(tmp_path / "out_tiny"),
                backend="unsloth",
                min_val_samples=0,
                early_stopping_patience=1,
            )
        )

    # TrainMetadata.to_dict omits early stopping fields when unset and emits them when set.
    meta_plain = TrainMetadata(
        backend="unsloth", base_model="Qwen", data_dir="d", output_dir="o",
        dataset_version="1.0.0", train_samples=10, val_samples=200, replay_samples=0,
        total_effective_samples=10, epochs=3, learning_rate=2e-4, lora_r=16,
        max_seq_length=512, replay_ratio=0.1, previous_checkpoint=None, seed=42,
        training_time_sec=1.0, created_at="2026-01-01T00:00:00Z", artifact_files=(),
    ).to_dict()
    assert "early_stopping_patience" not in meta_plain
    assert "best_epoch" not in meta_plain
    assert "final_val_loss" not in meta_plain

    meta_es = TrainMetadata(
        backend="unsloth", base_model="Qwen", data_dir="d", output_dir="o",
        dataset_version="1.0.0", train_samples=10, val_samples=200, replay_samples=0,
        total_effective_samples=10, epochs=4, learning_rate=2e-4, lora_r=16,
        max_seq_length=512, replay_ratio=0.1, previous_checkpoint=None, seed=42,
        training_time_sec=1.0, created_at="2026-01-01T00:00:00Z", artifact_files=(),
        val_loss=1.85, early_stopping_patience=1, best_epoch=2.0, final_val_loss=1.92,
    ).to_dict()
    assert meta_es["early_stopping_patience"] == 1
    assert meta_es["best_epoch"] == 2.0
    assert meta_es["val_loss"] == 1.85
    assert meta_es["final_val_loss"] == 1.92

    # kaggle_train forwards --early-stopping-patience from CLI.
    k_args = build_kaggle_parser().parse_args([
        "run", "--run-id", "v1.3.0-es", "--early-stopping-patience", "2",
    ])
    k_cfg = resolve_config(k_args)
    assert k_cfg.early_stopping_patience == 2
    t_cmd = build_trainer_command(k_cfg, python_exe="python3")
    assert "--early-stopping-patience" in t_cmd and "2" in t_cmd


@pytest.mark.parametrize(
    ("train_n", "buffer_n", "ratio", "expected_count"),
    [
        (21, 100, 0.0, 0),
        (3, 100, 0.1, 1),    # floor max(1, round(0.3)) when ratio > 0
        (21, 100, 0.25, 5),
        (21, 100, 0.5, 10),
        (21, 100, 1.0, 21),
        (21, 100, 2.0, 42),
        (21, 30, 2.0, 30),   # capped by buffer size
        (40, 50, 2.0, 50),   # capped by buffer size
    ],
)
def test_select_replay_records_grid_and_buffer_cap(
    train_n: int, buffer_n: int, ratio: float, expected_count: int
) -> None:
    from scripts.trainer.backends import _select_replay_records

    train_records = [{"id": f"new-{i}", "reply": f"New reply {i}"} for i in range(train_n)]
    replay_records = [{"id": f"old-{i}", "reply": f"Old reply {i}"} for i in range(buffer_n)]
    selected = _select_replay_records(
        train_records=train_records,
        replay_records=replay_records,
        replay_ratio=ratio,
        seed=42,
    )
    assert len(selected) == expected_count
    assert len({r["id"] for r in selected}) == expected_count
    # Same seed yields deterministic selection.
    selected_again = _select_replay_records(
        train_records=train_records,
        replay_records=replay_records,
        replay_ratio=ratio,
        seed=42,
    )
    assert [r["id"] for r in selected_again] == [r["id"] for r in selected]


def test_select_replay_records_caps_after_dedup_overlap() -> None:
    from scripts.trainer.backends import _select_replay_records

    train_records = [{"id": f"t-{i}", "reply": f"Reply {i}"} for i in range(10)]
    # 5 overlap by ID, 3 overlap by reply, leaving only 7 valid candidates < round(10 * 2.0) = 20.
    replay_records = (
        [{"id": f"t-{i}", "reply": f"Other {i}"} for i in range(5)]
        + [{"id": f"dup-reply-{i}", "reply": f"Reply {i}"} for i in range(3)]
        + [{"id": f"uniq-{i}", "reply": f"Unique old {i}"} for i in range(7)]
    )
    selected = _select_replay_records(
        train_records=train_records,
        replay_records=replay_records,
        replay_ratio=2.0,
        seed=42,
    )
    assert len(selected) == 7
    assert {r["id"] for r in selected} == {f"uniq-{i}" for i in range(7)}


@pytest.mark.parametrize(
    ("extra", "filename"),
    [("train", "requirements-train.txt"), ("train-trl115", "requirements-train-trl115.txt")],
)
def test_training_extras_match_requirements_files(extra: str, filename: str) -> None:
    import re

    root = Path(__file__).resolve().parents[1]
    # tomllib needs Python 3.11, so read the extra's string list directly.
    block = re.search(rf"^{extra} = \[\n(.*?)^\]", (root / "pyproject.toml").read_text(encoding="utf-8"), re.M | re.S)
    assert block is not None
    lines = (root / filename).read_text(encoding="utf-8").splitlines()
    assert re.findall(r'"([^"]+)"', block[1]) == [ln for ln in lines if ln and not ln.startswith("#")]


def test_baseline_checkpoint_does_not_record_an_llm_base_model(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    for split in ("train", "val"):
        row = {"id": split, "context": split, "question": split, "reply": f"reply {split}", "tone": "informal"}
        (data / f"{split}.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    from scripts.trainer.cli import main

    assert main(["--data-dir", str(data), "--output-dir", str(tmp_path / "out"), "--backend", "baseline"]) == 0
    meta = json.loads((tmp_path / "out" / "checkpoint_meta.json").read_text(encoding="utf-8"))
    assert meta["base_model"] == "tfidf-char-word"
