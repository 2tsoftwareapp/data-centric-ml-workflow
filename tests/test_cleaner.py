from __future__ import annotations

import json
import subprocess
import sys
import unicodedata
from pathlib import Path

import pytest

from scripts.cleaner import (
    ALLOWED_TONES,
    CleanerConfig,
    ProcessingReport,
    clean_records,
    mask_pii,
    normalize_text,
)


def test_nfd_vietnamese_text_is_converted_to_nfc_and_counted() -> None:
    nfc_text = "Ăn cơm tấm ở quận 3."
    nfd_text = unicodedata.normalize("NFD", nfc_text)
    assert nfd_text != nfc_text

    cleaned_str, changed = normalize_text(f"  {nfd_text}\u200b\x00  ")
    assert cleaned_str == nfc_text
    assert changed is True

    records = [
        {
            "id": "rec-1",
            "context": "Nhóm bạn bàn chuyện ăn trưa.",
            "question": "Trưa nay đi ăn gì vậy?",
            "reply": nfd_text,
            "tone": "informal",
        },
        {
            "id": "rec-2",
            "context": "Nhóm bạn hẹn cà phê.",
            "question": "Chiều nay uống cà phê ở đâu?",
            "reply": "Ra quán quen đầu hẻm lúc 3h chiều nha.",
            "tone": "informal",
        },
    ]

    cleaned, report = clean_records(records)

    assert len(cleaned) == 2
    assert isinstance(report, ProcessingReport)
    assert cleaned[0]["reply"] == nfc_text
    assert unicodedata.is_normalized("NFC", cleaned[0]["reply"])
    assert report.nfc_normalized_count == 1
    assert report.total_input == 2
    assert report.kept == 2
    assert report.dropped == 0
    assert report.drop_rate == 0.0


def test_pii_masking_replaces_email_phone_and_cccd_preserving_chat_numbers() -> None:
    raw = (
        "Gửi mail về minh@example.com hoặc gọi 0912 345 678 / +84 987-654-321 / "
        "(+84) 98.765.4321, CCCD 079203001234 và STK 0123456789012. "
        "Chuyển khoản 150000000 cho đơn 202612061, hẹn 10h30 ở quận 3, trễ 30 phút nha."
    )

    masked, counts = mask_pii(raw)

    assert masked == (
        "Gửi mail về [EMAIL] hoặc gọi [PHONE] / [PHONE] / "
        "[PHONE], CCCD [ID] và STK [ID]. "
        "Chuyển khoản 150000000 cho đơn 202612061, hẹn 10h30 ở quận 3, trễ 30 phút nha."
    )
    assert counts == {"email": 1, "phone": 3, "id_number": 2}

    id_variants, id_counts = mask_pii(
        "căn cước 001203004567, CCCD số 0792 0300 1234, số CCCD: 0792.0300.1234, "
        "CCCD 001203004567 2 lần nha, CMND 12345678 9 người, thẻ 100000000 đồng, STK 0912345678"
    )
    assert id_variants == (
        "căn cước [ID], CCCD số [ID], số CCCD [ID], "
        "CCCD [ID] 2 lần nha, CMND 12345678 9 người, thẻ 100000000 đồng, STK [ID]"
    )
    assert id_counts == {"id_number": 5}

    records = [
        {
            "id": "pii-1",
            "context": "Liên hệ đặt bàn qua minh@example.com lúc 10h30 ở quận 3.",
            "question": "Số điện thoại, CCCD và STK của bạn là gì?",
            "reply": (
                "Số mình là 0912 345 678 hoặc +84 987-654-321, CCCD 079203001234, "
                "STK 0123456789012, cọc 150000000 mã 202612061, 30 phút nữa tới."
            ),
        }
    ]
    cleaned, report = clean_records(records)

    assert len(cleaned) == 1
    assert cleaned[0]["context"] == "Liên hệ đặt bàn qua [EMAIL] lúc 10h30 ở quận 3."
    assert cleaned[0]["reply"] == (
        "Số mình là [PHONE] hoặc [PHONE], CCCD [ID], "
        "STK [ID], cọc 150000000 mã 202612061, 30 phút nữa tới."
    )
    assert report.pii_masked_counts == {"email": 1, "phone": 2, "id_number": 2}


def test_exact_duplicate_keeps_first_and_drops_second() -> None:
    records = [
        {
            "id": "dup-1",
            "context": "Nhóm hẹn đi ăn tối.",
            "question": "Tối nay ăn lẩu ở đâu?",
            "reply": "Tối nay 7h ra quán lẩu quận 1 nha!",
        },
        {
            "id": "dup-2",
            "context": "Nhóm hẹn đi ăn tối.",
            "question": "Mấy giờ ăn lẩu vậy?",
            "reply": "tối nay 7h ra quán lẩu quận 1 nha",
        },
    ]

    cleaned, report = clean_records(records)

    assert [r["id"] for r in cleaned] == ["dup-1"]
    assert report.exact_duplicates_removed == 1
    assert report.near_duplicates_removed == 0
    assert report.dropped_reasons == {"exact_duplicate": 1}


def test_near_duplicate_dropped_and_distinct_replies_kept() -> None:
    records = [
        {
            "id": "near-1",
            "context": "Nhóm hẹn đi ăn tối cuối tuần.",
            "question": "Tối thứ 7 cả nhóm đi ăn lẩu quận 1 nhé?",
            "reply": "Ok luôn tối thứ 7 mình ra quán lẩu quận 1 đúng giờ nha",
        },
        {
            "id": "near-2",
            "context": "Nhóm hẹn đi ăn tối cuối tuần.",
            "question": "Bạn có đi ăn lẩu thứ 7 không?",
            "reply": "Ok luôn tối thứ 7 mình ra quán lẩu quận 1 đúng giờ nhé bạn",
        },
        {
            "id": "distinct-1",
            "context": "Nhóm bàn lịch họp dự án sáng thứ 2.",
            "question": "Sáng thứ 2 mấy giờ họp sprint?",
            "reply": "9h30 sáng thứ 2 họp phòng họp tầng 4 để chốt backlog.",
        },
    ]

    cleaned, report = clean_records(records, CleanerConfig(near_dedup_threshold=0.50))

    assert [r["id"] for r in cleaned] == ["near-1", "distinct-1"]
    assert report.exact_duplicates_removed == 0
    assert report.near_duplicates_removed == 1
    assert report.dropped_reasons == {"near_duplicate": 1}


def test_schema_enforcement_drops_missing_fields_and_invalid_tone_without_inventing() -> None:
    records: list[object] = [
        "not-a-dict",
        {
            "id": "missing-reply",
            "context": "Nhóm hỏi giờ họp.",
            "question": "Mấy giờ họp vậy?",
        },
        {
            "id": "empty-question",
            "context": "Nhóm hỏi giờ họp.",
            "question": "   ",
            "reply": "9h sáng mai nha.",
        },
        {
            "id": "missing-context",
            "question": "Mấy giờ họp vậy?",
            "reply": "9h sáng mai nha.",
        },
        {
            "id": "bad-tone",
            "context": "Nhóm hỏi giờ họp.",
            "question": "Mấy giờ họp vậy?",
            "reply": "9h sáng mai họp phòng A nhé.",
            "tone": "sarcastic",
        },
        {
            "id": "alias-valid",
            "source": "chat-export",
            "context": "Nhóm bạn đặt vé xem phim.",
            "input": "Suất 8h tối còn ghế đẹp không?",
            "output": "Còn hàng ghế giữa, mình đặt 4 vé luôn nha.",
        },
        {
            "id": "tone-normalized",
            "context": "Nhóm đồng nghiệp hỏi tài liệu.",
            "question": "Anh gửi giúp em file thiết kế với ạ.",
            "reply": "Anh vừa gửi file thiết kế lên thư mục chung rồi nhé.",
            "tone": "  Formal ",
        },
    ]

    cleaned, report = clean_records(records)  # type: ignore[arg-type]

    assert [r["id"] for r in cleaned] == ["alias-valid", "tone-normalized"]
    assert cleaned[0] == {
        "id": "alias-valid",
        "source": "chat-export",
        "context": "Nhóm bạn đặt vé xem phim.",
        "question": "Suất 8h tối còn ghế đẹp không?",
        "reply": "Còn hàng ghế giữa, mình đặt 4 vé luôn nha.",
    }
    assert "tone" not in cleaned[0]
    assert cleaned[1]["tone"] == "formal"
    assert report.total_input == 7
    assert report.kept == 2
    assert report.dropped == 5
    assert report.dropped_reasons == {
        "invalid_record_type": 1,
        "missing_required_field": 3,
        "invalid_tone": 1,
    }


def test_reply_length_bounds_and_mixed_case_allowed_tones_normalization() -> None:
    cfg = CleanerConfig(allowed_tones={"Formal", " informal "})
    assert cfg.allowed_tones == frozenset({"formal", "informal"})

    records = [
        {
            "id": "too-short",
            "context": "Nhóm hỏi xác nhận.",
            "question": "Đi không?",
            "reply": "Ok!",
            "tone": "informal",
        },
        {
            "id": "too-long",
            "context": "Nhóm hỏi tóm tắt cuộc họp.",
            "question": "Họp hôm nay có gì mới không?",
            "reply": "a" * 301,
            "tone": "formal",
        },
        {
            "id": "boundary-ok",
            "context": "Nhóm hỏi xác nhận đi ăn.",
            "question": "Tối nay đi không?",
            "reply": "Okie",
            "tone": "  Formal ",
        },
        {
            "id": "disallowed-tone",
            "context": "Nhóm bạn nói chuyện.",
            "question": "Đi chơi không?",
            "reply": "Đi luôn nha bạn ơi.",
            "tone": "teencode",
        },
    ]

    cleaned, report = clean_records(records, cfg)

    assert [r["id"] for r in cleaned] == ["boundary-ok"]
    assert cleaned[0]["tone"] == "formal"
    assert report.dropped_reasons == {
        "reply_too_short": 1,
        "reply_too_long": 1,
        "invalid_tone": 1,
    }


def test_invalid_cleaner_config_raises_value_error() -> None:
    assert ALLOWED_TONES == frozenset({"informal", "formal", "teencode"})

    with pytest.raises(ValueError, match="near_dedup_threshold"):
        CleanerConfig(near_dedup_threshold=0.0)

    with pytest.raises(ValueError, match="near_dedup_threshold"):
        CleanerConfig(near_dedup_threshold=1.5)

    with pytest.raises(ValueError, match="near_dedup_threshold"):
        CleanerConfig(near_dedup_threshold=float("nan"))

    with pytest.raises(ValueError, match="near_dedup_threshold"):
        CleanerConfig(near_dedup_threshold=10**400)

    with pytest.raises(ValueError, match="min_reply_chars"):
        CleanerConfig(min_reply_chars=0)

    with pytest.raises(ValueError, match="min_reply_chars"):
        CleanerConfig(min_reply_chars=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="max_reply_chars"):
        CleanerConfig(min_reply_chars=10, max_reply_chars=5)

    with pytest.raises(ValueError, match="max_reply_chars"):
        CleanerConfig(max_reply_chars=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="allowed_tones"):
        CleanerConfig(allowed_tones=frozenset())


def test_cli_end_to_end_and_malformed_jsonl_failure(tmp_path: Path) -> None:
    nfd_reply = unicodedata.normalize("NFD", "Ăn cơm tấm ở quận 3 lúc 10h30, gọi 0912 345 678 nha.")
    raw_path = tmp_path / "raw.jsonl"
    out_path = tmp_path / "out" / "cleaned.jsonl"
    report_path = tmp_path / "out" / "report.json"

    raw_records = [
        {
            "id": "cli-1",
            "context": "Nhóm bàn ăn trưa.",
            "question": "Trưa nay ăn gì?",
            "reply": nfd_reply,
            "tone": "informal",
        },
        {
            "id": "cli-2",
            "context": "Nhóm bàn ăn trưa.",
            "question": "Trưa nay ăn ở đâu?",
            "reply": "Ăn cơm tấm ở quận 3 lúc 10h30, gọi 0912 345 678 nha.",
            "tone": "informal",
        },
    ]
    raw_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in raw_records) + "\n",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.cleaner",
            "--input",
            str(raw_path),
            "--output",
            str(out_path),
            "--report",
            str(report_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    cleaned_lines = [
        json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line
    ]
    assert len(cleaned_lines) == 1
    assert cleaned_lines[0]["id"] == "cli-1"
    assert cleaned_lines[0]["reply"] == "Ăn cơm tấm ở quận 3 lúc 10h30, gọi [PHONE] nha."

    report_data = json.loads(report_path.read_text(encoding="utf-8"))
    assert report_data == {
        "total_input": 2,
        "kept": 1,
        "dropped": 1,
        "drop_rate": 0.5,
        "dropped_reasons": {"exact_duplicate": 1},
        "pii_masked_counts": {"phone": 2},
        "nfc_normalized_count": 1,
        "exact_duplicates_removed": 1,
        "near_duplicates_removed": 0,
    }

    bad_path = tmp_path / "bad.jsonl"
    bad_path.write_text('{"id": "ok"}\n{not valid json\n', encoding="utf-8")

    bad_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.cleaner",
            "--input",
            str(bad_path),
            "--output",
            str(tmp_path / "bad_out.jsonl"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert bad_proc.returncode != 0
    assert ":2:" in bad_proc.stderr


def test_emoji_only_replies_do_not_collide_as_exact_duplicates() -> None:
    records = [
        {"id": "e1", "context": "Nhóm tán gẫu.", "question": "Đi không?", "reply": "👍👍👍👍"},
        {"id": "e2", "context": "Nhóm tán gẫu.", "question": "Ổn chứ?", "reply": "🎉🎉🎉🎉"},
    ]
    cleaned, report = clean_records(records)
    assert len(cleaned) == 2
    assert report.exact_duplicates_removed == 0


def test_cli_handles_deeply_nested_json_without_traceback(tmp_path: Path) -> None:
    deep_path = tmp_path / "deep.jsonl"
    deep_path.write_text("[" * 5000 + "]" * 5000 + "\n", encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.cleaner",
            "--input",
            str(deep_path),
            "--output",
            str(tmp_path / "deep_out.jsonl"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "Error:" in proc.stderr
    assert "Traceback" not in proc.stderr


def test_dedup_skeleton_drops_slot_swapped_template_clones() -> None:
    from scripts.cleaner.steps import reply_skeleton

    r1 = "Tối lúc 19h00 ghé quán ở Quận 1 nha mọi người."
    r2 = "Tối lúc 20h30 ghé quán ở Bình Thạnh nha mọi người."
    r3 = "Mình sẽ báo lại lịch sau khi hỏi lễ tân nhé."
    assert reply_skeleton(r1) == reply_skeleton(r2)
    assert reply_skeleton(r1) != reply_skeleton(r3)

    # Negative cases: lowercase Vietnamese words with diacritics and sentence-initial words must NOT be masked.
    assert reply_skeleton("Chiều nay ổn không anh em") != reply_skeleton("Chiều nay đẹp không anh em")
    assert reply_skeleton("Mình đi ăn trưa nhé") == "mình đi ăn trưa nhé"
    assert reply_skeleton("Ok. Mình chốt vậy nhé") != reply_skeleton("Ok. Bạn chốt vậy nhé")
    assert "<slot>" in reply_skeleton("Nhóm ôn IELTS ở TP.HCM tối nay nha")

    records = [
        {"id": "t1", "context": "Nhóm hẹn ăn tối.", "question": "Mấy giờ?", "reply": r1, "tone": "informal"},
        {"id": "t2", "context": "Nhóm hẹn ăn tối.", "question": "Ở đâu?", "reply": r2, "tone": "informal"},
        {"id": "t3", "context": "Nhóm hỏi lịch.", "question": "Khi nào?", "reply": r3, "tone": "informal"},
    ]
    # Default (dedup_skeleton=False) keeps both if shingle similarity <= threshold (0.85).
    kept_default, rep_default = clean_records(records, CleanerConfig(near_dedup_threshold=0.85))
    assert len(kept_default) == 3
    assert rep_default.template_duplicates_removed == 0

    # With dedup_skeleton=True, the slot-swapped clone is dropped as template_duplicate.
    kept_strict, rep_strict = clean_records(
        records, CleanerConfig(near_dedup_threshold=0.85, dedup_skeleton=True)
    )
    assert [r["id"] for r in kept_strict] == ["t1", "t3"]
    assert rep_strict.template_duplicates_removed == 1
    assert rep_strict.dropped_reasons == {"template_duplicate": 1}
    assert rep_strict.to_dict()["template_duplicates_removed"] == 1
