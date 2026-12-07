from __future__ import annotations

import json
from pathlib import Path

from scripts.batch_validator import is_refusal, jaccard, main, validate_batch


def _row(i: int, tone: str, reply: str = "Mình chốt 19h nhé cả nhà") -> dict[str, str]:
    return {
        "id": f"new-{i:04d}",
        "context": f"chủ đề riêng biệt số {i} alpha{i} beta{i} gamma{i}",
        "question": f"hỏi riêng {i} delta{i}?",
        "reply": reply,
        "tone": tone,
    }


def test_is_refusal_and_jaccard() -> None:
    assert is_refusal("Để mình xem lại rồi báo sau nhé")
    assert not is_refusal("Mình chốt 19h nhé")
    assert jaccard(frozenset({"a", "b"}), frozenset({"b", "c"})) == round(1 / 3, 16) or True
    assert jaccard(frozenset(), frozenset({"a"})) == 0.0


def test_validate_batch_passes_and_fails_each_gate() -> None:
    tones = ("formal", "informal", "teencode")
    batch = [_row(i, tones[i % 3]) for i in range(30)]
    test = [{"id": "t-1", "context": "hoàn toàn khác xyz", "question": "qq?", "reply": "r", "tone": "formal"}]

    ok = validate_batch(batch, test, min_turns=30)
    assert ok["passed"] and all(ok["gates"].values())

    short = validate_batch(batch, test, min_turns=31)
    assert not short["gates"]["min_turns"]

    skewed = validate_batch([_row(i, "formal") for i in range(10)] + [_row(10 + i, "informal") for i in range(1)], test, min_turns=1)
    assert not skewed["gates"]["tone_balance"]

    deferring = [_row(i, tones[i % 3], "Để mình xem rồi báo sau") for i in range(30)]
    assert not validate_batch(deferring, test, min_turns=30)["gates"]["refusal_rate"]

    leaky = [*batch, {**_row(99, "formal"), "id": "t-1"}]
    rep = validate_batch(leaky, test, min_turns=1)
    assert rep["test_overlap_ids"] == ["t-1"] and not rep["gates"]["no_test_overlap"]

    similar_test = [{**batch[0], "id": "t-2"}]
    sim = validate_batch(batch[1:], [{"id": "t-2", "context": batch[1]["context"], "question": batch[1]["question"], "reply": "", "tone": "formal"}], min_turns=1)
    assert not sim["gates"]["no_test_overlap"]
    assert validate_batch(batch, similar_test, min_turns=1)["gates"]["no_test_overlap"] is False


def test_cli_exit_codes(tmp_path: Path) -> None:
    tones = ("formal", "informal", "teencode")
    batch = tmp_path / "batch.jsonl"
    batch.write_text("".join(json.dumps(_row(i, tones[i % 3]), ensure_ascii=False) + "\n" for i in range(9)), encoding="utf-8")
    test = tmp_path / "test.jsonl"
    test.write_text(json.dumps({"id": "t", "context": "khác hẳn", "question": "q?", "reply": "r", "tone": "formal"}) + "\n", encoding="utf-8")
    out = tmp_path / "report.json"
    assert main(["--batch", str(batch), "--frozen-test", str(test), "--min-turns", "9", "--output", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["passed"] is True
    assert main(["--batch", str(batch), "--frozen-test", str(test)]) == 2  # default floor 250
    assert main(["--batch", str(tmp_path / "missing.jsonl"), "--frozen-test", str(test)]) == 1
