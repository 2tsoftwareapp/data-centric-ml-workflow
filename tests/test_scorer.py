from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.scorer import (
    DIMENSION_SCORERS,
    QualityReport,
    Sample,
    ScoredSample,
    ScorerConfig,
    score_samples,
)


def test_high_quality_vietnamese_groupchat_sample_passes() -> None:
    sample = Sample.from_dict(
        {
            "context": "Nhóm bạn thân đang bàn kế hoạch tụ tập cuối tuần ở Sài Gòn.",
            "question": "Tối thứ 7 này cả nhóm đi ăn lẩu ở quận 1 lúc 7h nhé?",
            "reply": "Ok luôn, 7h tối thứ 7 mình ra quán lẩu quận 1 đúng giờ nha!",
            "tone": "casual",
        }
    )

    scored, report = score_samples([sample])

    assert len(scored) == 1
    result = scored[0]
    assert isinstance(result, ScoredSample)
    assert isinstance(report, QualityReport)
    assert result.kept is True
    assert result.reject_reasons == ()
    assert result.composite_score >= 0.85
    assert result.dimensions["relevance"] >= 0.75
    assert result.dimensions["completeness"] == 1.0
    assert result.dimensions["uniqueness"] == 1.0
    assert result.dimensions["style"] == 1.0
    assert report.total == 1
    assert report.kept == 1
    assert report.rejected == 0
    assert report.reject_rate == 0.0


def test_off_topic_and_filler_replies_fail_relevance_and_are_rejected() -> None:
    off_topic = Sample.from_dict(
        {
            "context": "Nhóm đang hỏi lịch họp sprint thứ 2.",
            "question": "Sáng thứ 2 họp sprint lúc mấy giờ vậy mọi người?",
            "reply": "Hôm qua trời mưa to làm kẹt xe suốt đoạn cầu vượt.",
        }
    )
    filler = Sample.from_dict(
        {
            "context": "Nhóm đang chọn địa điểm đi Đà Lạt.",
            "question": "Mọi người thích ở homestay trung tâm hay ngoại ô?",
            "reply": "ừ",
        }
    )

    scored, report = score_samples([off_topic, filler])

    assert scored[0].kept is False
    assert scored[0].dimensions["relevance"] < 0.4
    assert any("relevance" in reason for reason in scored[0].reject_reasons)

    assert scored[1].kept is False
    assert scored[1].dimensions["relevance"] < 0.4
    assert any("relevance" in reason for reason in scored[1].reject_reasons)
    assert report.rejected == 2


def test_empty_and_truncated_replies_fail_completeness() -> None:
    empty_reply = Sample.from_dict(
        {
            "context": "Hỏi deadline nộp báo cáo.",
            "question": "Khi nào phải nộp báo cáo tuần này?",
            "reply": "",
        }
    )
    truncated_reply = Sample.from_dict(
        {
            "context": "Hỏi deadline nộp báo cáo.",
            "question": "Khi nào phải nộp báo cáo tuần này?",
            "reply": "Deadline nộp báo cáo tuần này là chiều thứ 6 nhưng mà...",
        }
    )

    scored, _ = score_samples([empty_reply, truncated_reply])

    assert scored[0].kept is False
    assert scored[0].dimensions["completeness"] == 0.0
    assert any("completeness" in reason for reason in scored[0].reject_reasons)

    assert scored[1].kept is False
    assert scored[1].dimensions["completeness"] < 0.5
    assert any("completeness" in reason for reason in scored[1].reject_reasons)


def test_exact_duplicate_keeps_first_and_rejects_second_with_uniqueness_reason() -> None:
    first = Sample.from_dict(
        {
            "context": "Nhóm bàn chuyện đi cà phê.",
            "question": "Chiều nay có ai đi uống cà phê gần công ty không?",
            "reply": "Có mình nha, 3h chiều nay ra quán cà phê góc đường gần công ty.",
        }
    )
    duplicate = Sample.from_dict(
        {
            "context": "Nhóm bàn chuyện đi cà phê.",
            "question": "Chiều nay có ai đi uống cà phê gần công ty không?",
            "reply": "Có mình nha, 3h chiều nay ra quán cà phê góc đường gần công ty.",
        }
    )

    scored, report = score_samples([first, duplicate])

    assert scored[0].kept is True
    assert scored[0].dimensions["uniqueness"] == 1.0
    assert scored[0].reject_reasons == ()

    assert scored[1].kept is False
    assert scored[1].dimensions["uniqueness"] == 0.0
    assert any("uniqueness" in reason for reason in scored[1].reject_reasons)
    assert any("duplicate" in reason for reason in scored[1].reject_reasons)
    assert report.kept == 1
    assert report.rejected == 1


def test_noisy_spam_style_reply_is_penalized_on_style() -> None:
    noisy = Sample.from_dict(
        {
            "context": "Nhóm chia sẻ thông tin sự kiện.",
            "question": "Tối nay sự kiện bắt đầu lúc mấy giờ?",
            "reply": "SỰ KIỆN BẮT ĐẦU LÚC 8H TỐI NAY!!!! XEM NGAY https://spam.example.com",
        }
    )

    scored, _ = score_samples([noisy])

    assert scored[0].dimensions["style"] < 0.3
    assert scored[0].kept is False
    assert any("style" in reason for reason in scored[0].reject_reasons)


def test_custom_threshold_and_weights_change_keep_reject_behavior() -> None:
    sample = Sample.from_dict(
        {
            "input": "Tối nay đi xem phim hành động ở rạp quận 7 không?",
            "output": "Mình bận họp dự án suốt buổi tối nên hẹn dịp khác nhé.",
        }
    )

    permissive_cfg = ScorerConfig(
        weights={"relevance": 0.2, "completeness": 0.4, "uniqueness": 0.2, "style": 0.2},
        threshold=0.75,
        dimension_floors={},
    )
    strict_cfg = ScorerConfig(
        weights={"relevance": 0.85, "completeness": 0.05, "uniqueness": 0.05, "style": 0.05},
        threshold=0.80,
        dimension_floors={},
    )

    permissive_scored, _ = score_samples([sample], permissive_cfg)
    strict_scored, _ = score_samples([sample], strict_cfg)

    assert permissive_scored[0].kept is True
    assert strict_scored[0].kept is False
    assert permissive_scored[0].composite_score > strict_scored[0].composite_score


def test_invalid_config_and_sample_raise_value_error() -> None:
    with pytest.raises(ValueError, match="threshold"):
        ScorerConfig(threshold=1.5)

    with pytest.raises(ValueError, match="Unknown dimension"):
        ScorerConfig(weights={"relevance": 0.5, "nonexistent": 0.5})

    with pytest.raises(ValueError, match="positive"):
        ScorerConfig(weights={"relevance": 0.0})

    with pytest.raises(ValueError, match="dict"):
        Sample.from_dict(["not", "a", "dict"])  # type: ignore[arg-type]


def test_cli_end_to_end_filters_and_writes_report(tmp_path: Path) -> None:
    input_path = tmp_path / "input.jsonl"
    filtered_path = tmp_path / "filtered.jsonl"
    scored_path = tmp_path / "all_scored.jsonl"
    report_path = tmp_path / "report.json"

    records = [
        {
            "id": "good-1",
            "context": "Nhóm hẹn đi ăn trưa.",
            "question": "Trưa nay đi ăn cơm tấm gần văn phòng không?",
            "reply": "Đi luôn, 12h trưa nay xuống sảnh đi ăn cơm tấm gần văn phòng nha.",
        },
        {
            "id": "dup-2",
            "context": "Nhóm hẹn đi ăn trưa.",
            "question": "Trưa nay đi ăn cơm tấm gần văn phòng không?",
            "reply": "Đi luôn, 12h trưa nay xuống sảnh đi ăn cơm tấm gần văn phòng nha.",
        },
        {
            "id": "filler-3",
            "context": "Nhóm hẹn đi ăn trưa.",
            "question": "Trưa nay đi ăn cơm tấm gần văn phòng không?",
            "reply": "ok",
        },
    ]
    input_path.write_text(
        "\n".join(json.dumps(rec, ensure_ascii=False) for rec in records) + "\n",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.scorer",
            "--input",
            str(input_path),
            "--output",
            str(filtered_path),
            "--scored-output",
            str(scored_path),
            "--report",
            str(report_path),
            "--threshold",
            "0.65",
            "--weights",
            "relevance=0.35,completeness=0.25,uniqueness=0.20,style=0.20",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr

    filtered_lines = [
        json.loads(line) for line in filtered_path.read_text(encoding="utf-8").splitlines()
    ]
    scored_lines = [
        json.loads(line) for line in scored_path.read_text(encoding="utf-8").splitlines()
    ]
    report_data = json.loads(report_path.read_text(encoding="utf-8"))

    assert [row["id"] for row in filtered_lines] == ["good-1"]
    assert filtered_lines[0]["kept"] is True
    assert filtered_lines[0]["reject_reasons"] == []
    assert set(filtered_lines[0]["dimension_scores"]) == set(DIMENSION_SCORERS)

    assert [row["id"] for row in scored_lines] == ["good-1", "dup-2", "filler-3"]
    assert [row["kept"] for row in scored_lines] == [True, False, False]

    assert report_data["total"] == 3
    assert report_data["kept"] == 1
    assert report_data["rejected"] == 2
    assert report_data["threshold"] == 0.65
    assert set(report_data["dimension_means"]) == set(DIMENSION_SCORERS)
    assert report_data["reject_reason_counts"]


def test_cli_exits_nonzero_on_malformed_jsonl(tmp_path: Path) -> None:
    bad_input = tmp_path / "bad.jsonl"
    bad_input.write_text('{"question": "ok"}\nnot-json\n', encoding="utf-8")
    out_path = tmp_path / "out.jsonl"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.scorer",
            "--input",
            str(bad_input),
            "--output",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode != 0
    assert ":2:" in proc.stderr


def test_committed_mvp_scored_dataset_matches_report() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    cleaned_path = repo_root / "examples/vn-groupchat-mvp/processed/cleaned_vn_groupchat.jsonl"
    scored_path = repo_root / "examples/vn-groupchat-mvp/scored/scored_vn_groupchat.jsonl"
    report_path = repo_root / "examples/vn-groupchat-mvp/scored/quality_report.json"

    cleaned_records = [
        json.loads(line)
        for line in cleaned_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    committed_records = [
        json.loads(line)
        for line in scored_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    committed_report = json.loads(report_path.read_text(encoding="utf-8"))

    live_scored, live_report = score_samples(
        [Sample.from_dict(rec) for rec in cleaned_records],
        ScorerConfig(threshold=0.85),
    )
    live_kept = [item.to_record() for item in live_scored if item.kept]

    assert committed_report == live_report.to_dict()
    assert committed_records == live_kept
    assert committed_report["total"] == len(cleaned_records)
    assert committed_report["total"] >= 1500
    # Larger 20-topic corpora have higher cross-sample shingle density, yielding ~65-75% keep rate at 0.85.
    assert 0.60 <= (committed_report["kept"] / committed_report["total"]) <= 0.90
    assert all(rec["kept"] is True and rec["quality_score"] >= 0.85 for rec in committed_records)
