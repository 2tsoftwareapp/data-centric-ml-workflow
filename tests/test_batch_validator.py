from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.batch_validator import is_refusal, jaccard, main, validate_batch


def _row(i: int, tone: str | None, reply: str = "Mình chốt 19h nhé cả nhà") -> dict[str, object]:
    return {
        "id": f"new-{i:04d}",
        "context": f"chủ đề riêng biệt số {i} alpha{i} beta{i} gamma{i}",
        "question": f"hỏi riêng {i} delta{i}?",
        "reply": reply,
        "tone": tone,
    }


def test_is_refusal_and_jaccard() -> None:
    # True positives (refusal / deferral / non-committal)
    assert is_refusal("Để mình xem lại rồi báo sau nhé")
    assert is_refusal("Mình chưa thể xác nhận lịch họp hôm nay được.")
    assert is_refusal("Mình không biết nữa, để mình hỏi lại anh Minh.")
    assert is_refusal("Xin lỗi, mình chưa rõ thông tin đó.")
    # True negatives (direct answers containing substrings like 'chưa biết' / 'báo sau')
    assert not is_refusal("Mình chốt 19h nhé")
    assert not is_refusal("Ai chưa biết đường thì nhắn mình nhé, 19h tập trung ở cổng")
    assert not is_refusal("Mình báo sau 5 phút là xong nha, 19h chốt")

    # Unaccented and teencode deferrals
    for reply in (
        "De minh xem lai roi bao sau nhe",
        "Minh chua the xac nhan lich hop hom nay duoc.",
        "Xin loi, minh chua ro thong tin do.",
        "Để mik xem lại rồi báo sau nhé",
        "Mình hok chắc lắm nha",
        "Để t xem lại đã",
        "Khum rõ nữa, để e hỏi lại",
        "Mình chưa bít nữa",
        # Mixed accented / unaccented typing
        "Để minh xem lại nhé",
        "Minh chua chac nhé",
        "Xin lỗi, minh chua ro thong tin do",
        "Đc, minh se kiem tra",
    ):
        assert is_refusal(reply), reply
    # Unaccented / teencode direct answers
    for reply in (
        "Minh chot 19h nhe",
        "Ai chua biet duong thi nhan minh nhe, 19h tap trung o cong",
        "Để tối kiểm tra xong là gửi luôn, 20h có nha",
        "Ê, 50k một người, mk chốt rồi",
        "k cần mang gì đâu, t lo hết",
        "Anh Minh chưa rõ đường nên mình đón ở cổng 19h nhé",
        "Anh Minh chua ro duong nen minh don o cong 19h nhe",
        "Chị Minh sẽ kiểm tra lại rồi báo",
    ):
        assert not is_refusal(reply), reply

    assert jaccard(frozenset({"a", "b"}), frozenset({"b", "c"})) == pytest.approx(1 / 3)
    assert jaccard(frozenset(), frozenset({"a"})) == 0.0


def test_validate_batch_passes_and_fails_each_gate() -> None:
    tones = ("formal", "informal", "teencode")
    batch = [_row(i, tones[i % 3]) for i in range(30)]
    test = [{"id": "t-1", "context": "hoàn toàn khác xyz", "question": "qq?", "reply": "r", "tone": "formal"}]
    source = [{"id": "s-1", "context": "nguồn train khác hẳn uvw", "question": "ss?", "reply": "r", "tone": "formal"}]

    ok = validate_batch(batch, test, source_prompts=source, min_turns=30)
    assert ok["passed"] and all(v is True for v in ok["gates"].values())

    # Empty batch fails cleanly
    empty = validate_batch([], test, source_prompts=source, min_turns=1)
    assert not empty["passed"] and not empty["gates"]["tone_balance"]

    # Missing 1 of 3 required tones MUST fail tone_balance even if the 2 present tones are 50/50
    two_tones = [_row(i, "formal" if i % 2 == 0 else "informal") for i in range(30)]
    res_two = validate_batch(two_tones, test, source_prompts=source, min_turns=30)
    assert not res_two["gates"]["tone_balance"]
    assert res_two["tone_share"]["teencode"] == 0.0

    # Missing/None tone fails tone_balance and reports unexpected_tones
    none_tone = [*batch[:-1], _row(99, None)]
    res_none = validate_batch(none_tone, test, source_prompts=source, min_turns=30)
    assert not res_none["gates"]["tone_balance"]
    assert "<missing>" in res_none["unexpected_tones"]

    # Too few turns
    assert not validate_batch(batch, test, source_prompts=source, min_turns=31)["gates"]["min_turns"]

    # Refusal rate > 25%
    deferring = [_row(i, tones[i % 3], "Để mình xem lại rồi báo sau") for i in range(30)]
    assert not validate_batch(deferring, test, source_prompts=source, min_turns=30)["gates"]["refusal_rate"]

    # Intra-batch duplicate id fails
    dup_batch = [*batch, {**batch[0], "question": "câu hỏi khác hẳn zzz?"}]
    assert not validate_batch(dup_batch, test, source_prompts=source, min_turns=1)["gates"]["no_intra_batch_duplicates"]

    # Exact test ID overlap fails
    leaky = [*batch, {**_row(99, "formal"), "id": "t-1"}]
    rep = validate_batch(leaky, test, source_prompts=source, min_turns=1)
    assert rep["test_overlap_ids"] == ["t-1"] and not rep["gates"]["no_test_overlap"]

    # Non-identical near-duplicate prompt with Jaccard > 0.14 fails jaccard_vs_test (and jaccard_vs_source)
    near_test = [
        {
            "id": "t-near",
            "context": "chủ đề riêng biệt số 0 alpha0 beta0 extra1",
            "question": "hỏi khác hẳn?",
            "reply": "r",
            "tone": "formal",
        }
    ]
    near_res = validate_batch(batch, near_test, source_prompts=near_test, min_turns=30, max_jaccard=0.14)
    assert near_res["gates"]["no_test_overlap"] is True
    assert near_res["max_jaccard_vs_test"] > 0.14
    assert not near_res["gates"]["jaccard_vs_test"]
    assert not near_res["gates"]["jaccard_vs_source"]


def test_cli_exit_codes_and_source_prompts_requirement(tmp_path: Path) -> None:
    tones = ("formal", "informal", "teencode")
    batch = tmp_path / "batch.jsonl"
    batch.write_text("".join(json.dumps(_row(i, tones[i % 3]), ensure_ascii=False) + "\n" for i in range(9)), encoding="utf-8")
    test = tmp_path / "test.jsonl"
    test.write_text(json.dumps({"id": "t", "context": "khác hẳn", "question": "q?", "reply": "r", "tone": "formal"}) + "\n", encoding="utf-8")
    src = tmp_path / "train.jsonl"
    src.write_text(json.dumps({"id": "s", "context": "nguồn khác biệt", "question": "sq?", "reply": "r", "tone": "formal"}) + "\n", encoding="utf-8")
    out = tmp_path / "nested" / "report.json"

    # Missing --source-prompts without --allow-missing-source fails with exit 1
    assert main(["--batch", str(batch), "--frozen-test", str(test), "--min-turns", "9"]) == 1

    # Explicit --allow-missing-source marks jaccard_vs_source as 'skipped'
    assert main(["--batch", str(batch), "--frozen-test", str(test), "--allow-missing-source", "--min-turns", "9", "--output", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["gates"]["jaccard_vs_source"] == "skipped"

    # With --source-prompts passes and verifies both Jaccard gates
    assert main(["--batch", str(batch), "--frozen-test", str(test), "--source-prompts", str(src), "--min-turns", "9", "--output", str(out)]) == 0
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["passed"] is True and rep["gates"]["jaccard_vs_source"] is True

    # Default floor 250 exits 2
    assert main(["--batch", str(batch), "--frozen-test", str(test), "--source-prompts", str(src)]) == 2
    assert main(["--batch", str(tmp_path / "missing.jsonl"), "--frozen-test", str(test), "--source-prompts", str(src)]) == 1


def test_cli_checks_every_source_prompts_file(tmp_path) -> None:
    import json

    from scripts.batch_validator import main

    def write(name: str, text: str) -> str:
        path = tmp_path / name
        path.write_text(json.dumps({"id": name, "context": text, "question": text, "reply": "ok", "tone": "informal"}) + "\n")
        return str(path)

    batch, test = write("batch", "an lau toi nay"), write("test", "hop luc chin gio")
    old, older = write("old", "di xem phim khong"), write("older", "an lau toi nay")
    report = tmp_path / "report.json"
    main(["--batch", batch, "--frozen-test", test, "--source-prompts", older, "--source-prompts", old,
          "--output", str(report)])
    assert json.loads(report.read_text())["gates"]["jaccard_vs_source"] is False
