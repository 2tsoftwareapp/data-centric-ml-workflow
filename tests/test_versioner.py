from __future__ import annotations

import hashlib
import json
import math
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from scripts.versioner import (
    SplitConfig,
    SplitResult,
    VersionManifest,
    append_changelog,
    compute_records_sha256,
    split_dataset,
)
from scripts.versioner.cli import main as cli_main
from scripts.versioner.io import load_jsonl, write_jsonl


def _make_records(per_tone: int = 20, start_index: int = 1) -> list[dict[str, Any]]:
    tones = ("formal", "informal", "teencode")
    records: list[dict[str, Any]] = []
    idx = start_index
    for tone in tones:
        for i in range(per_tone):
            records.append(
                {
                    "id": f"gc-{idx:04d}",
                    "context": f"A: Context turn for {tone} #{i}",
                    "question": f"Question {idx} for {tone}?",
                    "reply": f"Unique reply number {idx} in {tone} tone.",
                    "tone": tone,
                    "quality_score": 0.9,
                }
            )
            idx += 1
    return records


class TestSplitConfigValidation:
    def test_valid_defaults(self) -> None:
        cfg = SplitConfig(version="1.0.0")
        assert cfg.version == "1.0.0"
        assert cfg.train_ratio == 0.70
        assert cfg.val_ratio == 0.15
        assert cfg.test_ratio == 0.15
        assert cfg.seed == 42
        assert cfg.stratify_by == "tone"

    @pytest.mark.parametrize(
        "bad_version",
        ["v1.0.0", "1.0", "1", "1.0.0-alpha", "1.0.0.0", "abc", "", "1.2.x"],
    )
    def test_rejects_invalid_semver(self, bad_version: str) -> None:
        with pytest.raises(ValueError, match="SemVer"):
            SplitConfig(version=bad_version)

    @pytest.mark.parametrize(
        "ratios",
        [
            (0.80, 0.15, 0.15),  # sums to 1.10
            (0.50, 0.20, 0.20),  # sums to 0.90
            (0.0, 0.50, 0.50),  # zero ratio
            (-0.10, 0.60, 0.50),  # negative ratio
            (math.nan, 0.50, 0.50),  # NaN
            (math.inf, 0.50, 0.50),  # inf
        ],
    )
    def test_rejects_invalid_ratios(self, ratios: tuple[float, float, float]) -> None:
        with pytest.raises(ValueError):
            SplitConfig(
                version="1.0.0",
                train_ratio=ratios[0],
                val_ratio=ratios[1],
                test_ratio=ratios[2],
            )

    def test_rejects_bool_ratios_and_seed(self) -> None:
        with pytest.raises(ValueError):
            SplitConfig(version="1.0.0", train_ratio=True, val_ratio=0.0, test_ratio=0.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="seed"):
            SplitConfig(version="1.0.0", seed=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="seed"):
            SplitConfig(version="1.0.0", seed="42")  # type: ignore[arg-type]

    def test_rejects_empty_stratify_by(self) -> None:
        with pytest.raises(ValueError, match="stratify_by"):
            SplitConfig(version="1.0.0", stratify_by="   ")


class TestStratifiedSplitting:
    def test_preserves_tone_proportions_and_totals(self) -> None:
        records = _make_records(per_tone=20)  # 60 total: 20 per tone
        cfg = SplitConfig(version="1.0.0", train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42)
        result = split_dataset(records, cfg)

        assert isinstance(result, SplitResult)
        assert result.frozen_test_preserved is False
        assert len(result.train) == 42  # 14 * 3
        assert len(result.val) == 9  # 3 * 3
        assert len(result.test) == 9  # 3 * 3

        for split_items, expected_per_tone in ((result.train, 14), (result.val, 3), (result.test, 3)):
            counts = Counter(r["tone"] for r in split_items)
            assert counts == {
                "formal": expected_per_tone,
                "informal": expected_per_tone,
                "teencode": expected_per_tone,
            }

    def test_deterministic_for_same_seed_and_varies_with_seed(self) -> None:
        records = _make_records(per_tone=20)
        res_a = split_dataset(records, SplitConfig(version="1.0.0", seed=42))
        res_b = split_dataset(records, SplitConfig(version="1.0.0", seed=42))
        res_c = split_dataset(records, SplitConfig(version="1.0.0", seed=99))

        assert res_a.train == res_b.train
        assert res_a.val == res_b.val
        assert res_a.test == res_b.test
        assert compute_records_sha256(res_a.test) == compute_records_sha256(res_b.test)
        assert [r["id"] for r in res_a.test] != [r["id"] for r in res_c.test]

    def test_zero_id_and_reply_leakage(self) -> None:
        records = _make_records(per_tone=30)
        result = split_dataset(records, SplitConfig(version="1.0.0", seed=7))

        train_ids = {r["id"] for r in result.train}
        val_ids = {r["id"] for r in result.val}
        test_ids = {r["id"] for r in result.test}
        assert train_ids.isdisjoint(val_ids)
        assert train_ids.isdisjoint(test_ids)
        assert val_ids.isdisjoint(test_ids)

        train_replies = {r["reply"].strip().lower() for r in result.train}
        val_replies = {r["reply"].strip().lower() for r in result.val}
        test_replies = {r["reply"].strip().lower() for r in result.test}
        assert train_replies.isdisjoint(val_replies)
        assert train_replies.isdisjoint(test_replies)
        assert val_replies.isdisjoint(test_replies)

    def test_raises_on_id_leakage_across_splits(self) -> None:
        records = _make_records(per_tone=10)
        # Force duplicate IDs across multiple samples so at least two land in different splits.
        for rec in records:
            rec["id"] = "dup-id"
        with pytest.raises(ValueError, match="ID leakage"):
            split_dataset(records, SplitConfig(version="1.0.0", seed=42))

    def test_raises_on_normalized_reply_leakage_across_splits(self) -> None:
        records = _make_records(per_tone=10)
        for i, rec in enumerate(records):
            rec["reply"] = "  Same   Reply  " if i % 2 == 0 else "same reply"
        with pytest.raises(ValueError, match="Reply leakage"):
            split_dataset(records, SplitConfig(version="1.0.0", seed=42))

    def test_raises_on_empty_records(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            split_dataset([], SplitConfig(version="1.0.0"))


class TestFrozenTestPreservation:
    def test_frozen_test_sha256_preserved_and_overlaps_excluded(self) -> None:
        v1_records = _make_records(per_tone=20, start_index=1)
        v1_result = split_dataset(v1_records, SplitConfig(version="1.0.0", seed=42))
        v1_test_sha = compute_records_sha256(v1_result.test)

        # Build v1.1.0 dataset: all v1 records + 30 new records + 1 record with different ID
        # but same normalized reply as a frozen test sample.
        new_records = _make_records(per_tone=10, start_index=1001)
        reply_clone = dict(v1_result.test[0])
        reply_clone["id"] = "gc-9999"
        reply_clone["reply"] = f"   {v1_result.test[0]['reply'].upper()}   "

        v2_input = v1_records + new_records + [reply_clone]
        v2_result = split_dataset(
            v2_input,
            SplitConfig(version="1.1.0", seed=42),
            frozen_test_records=v1_result.test,
        )

        assert v2_result.frozen_test_preserved is True
        assert v2_result.test == v1_result.test
        assert compute_records_sha256(v2_result.test) == v1_test_sha

        # Frozen test IDs and normalized replies must not appear in train or val.
        frozen_ids = {r["id"] for r in v1_result.test}
        frozen_replies = {r["reply"].strip().lower() for r in v1_result.test}
        non_test = v2_result.train + v2_result.val

        assert all(r["id"] not in frozen_ids for r in non_test)
        assert all(r["id"] != "gc-9999" for r in non_test)
        assert all(r["reply"].strip().lower() not in frozen_replies for r in non_test)

        # Remaining pool = 60 - 9 (v1 non-test) + 30 (new) = 81; reply_clone excluded.
        assert len(non_test) == 81
        # Ratio train : val = 0.70 : 0.15 -> ~82.35% train, ~17.65% val.
        assert abs(len(v2_result.train) / len(non_test) - (0.70 / 0.85)) < 0.03


class TestChangelogAndImmutability:
    def _sample_manifest(self, version: str = "1.0.0") -> VersionManifest:
        return VersionManifest(
            version=version,
            source_path="scored.jsonl",
            source_sha256="a" * 64,
            seed=42,
            stratify_by="tone",
            frozen_test_preserved=False,
            counts={"train": 42, "val": 9, "test": 9, "total": 60},
            split_sha256={"train": "1" * 64, "val": "2" * 64, "test": "3" * 64},
            tone_distribution={
                "train": {"formal": 14, "informal": 14, "teencode": 14},
                "val": {"formal": 3, "informal": 3, "teencode": 3},
                "test": {"formal": 3, "informal": 3, "teencode": 3},
            },
            note="Initial release",
        )

    def test_append_changelog_and_reject_duplicate(self, tmp_path: Path) -> None:
        changelog = tmp_path / "CHANGELOG.md"
        append_changelog(changelog, self._sample_manifest("1.0.0"))
        append_changelog(changelog, self._sample_manifest("1.1.0"))

        text = changelog.read_text(encoding="utf-8")
        assert "## v1.0.0" in text
        assert "## v1.1.0" in text
        assert "Initial release" in text

        with pytest.raises(ValueError, match="already exists"):
            append_changelog(changelog, self._sample_manifest("1.0.0"))

    def test_cli_refuses_to_overwrite_existing_version_dir(self, tmp_path: Path) -> None:
        src = tmp_path / "scored.jsonl"
        write_jsonl(src, _make_records(per_tone=10))
        out_dir = tmp_path / "v1.0.0"

        rc1 = cli_main(
            ["--input", str(src), "--output-dir", str(out_dir), "--version", "1.0.0"]
        )
        assert rc1 == 0
        original_manifest = (out_dir / "manifest.json").read_text(encoding="utf-8")

        rc2 = cli_main(
            ["--input", str(src), "--output-dir", str(out_dir), "--version", "1.0.0"]
        )
        assert rc2 == 1
        assert (out_dir / "manifest.json").read_text(encoding="utf-8") == original_manifest

    def test_cli_refuses_duplicate_changelog_without_writing_outputs(
        self, tmp_path: Path
    ) -> None:
        src = tmp_path / "scored.jsonl"
        write_jsonl(src, _make_records(per_tone=10))
        changelog = tmp_path / "CHANGELOG.md"

        assert (
            cli_main(
                [
                    "--input",
                    str(src),
                    "--output-dir",
                    str(tmp_path / "v1.0.0"),
                    "--version",
                    "1.0.0",
                    "--changelog",
                    str(changelog),
                ]
            )
            == 0
        )

        dup_dir = tmp_path / "v1.0.0-dup"
        rc = cli_main(
            [
                "--input",
                str(src),
                "--output-dir",
                str(dup_dir),
                "--version",
                "1.0.0",
                "--changelog",
                str(changelog),
            ]
        )
        assert rc == 1
        assert not (dup_dir / "manifest.json").exists()


class TestCliEndToEnd:
    def test_cli_v1_and_v1_1_with_frozen_test(self, tmp_path: Path) -> None:
        v1_src = tmp_path / "scored_v1.jsonl"
        v1_records = _make_records(per_tone=20, start_index=1)
        write_jsonl(v1_src, v1_records)

        v1_dir = tmp_path / "splits" / "v1.0.0"
        changelog = tmp_path / "splits" / "CHANGELOG.md"

        rc1 = cli_main(
            [
                "--input",
                str(v1_src),
                "--output-dir",
                str(v1_dir),
                "--version",
                "1.0.0",
                "--changelog",
                str(changelog),
                "--note",
                "Baseline v1.0.0 split",
                "--seed",
                "42",
            ]
        )
        assert rc1 == 0

        for fname in ("train.jsonl", "val.jsonl", "test.jsonl", "manifest.json"):
            assert (v1_dir / fname).exists()

        v1_manifest = json.loads((v1_dir / "manifest.json").read_text(encoding="utf-8"))
        assert v1_manifest["version"] == "1.0.0"
        assert v1_manifest["frozen_test_preserved"] is False
        assert v1_manifest["counts"] == {"train": 42, "val": 9, "test": 9, "total": 60}
        assert v1_manifest["split_sha256"]["test"] == compute_records_sha256(
            load_jsonl(v1_dir / "test.jsonl")
        )

        # v1.1.0 with additional records and frozen test from v1.0.0.
        v2_src = tmp_path / "scored_v2.jsonl"
        write_jsonl(v2_src, v1_records + _make_records(per_tone=10, start_index=501))
        v2_dir = tmp_path / "splits" / "v1.1.0"

        rc2 = cli_main(
            [
                "--input",
                str(v2_src),
                "--output-dir",
                str(v2_dir),
                "--version",
                "1.1.0",
                "--frozen-test",
                str(v1_dir / "test.jsonl"),
                "--changelog",
                str(changelog),
                "--note",
                "Added 30 new samples while keeping v1.0.0 test frozen",
                "--seed",
                "42",
            ]
        )
        assert rc2 == 0

        v2_manifest = json.loads((v2_dir / "manifest.json").read_text(encoding="utf-8"))
        assert v2_manifest["version"] == "1.1.0"
        assert v2_manifest["frozen_test_preserved"] is True
        assert v2_manifest["split_sha256"]["test"] == v1_manifest["split_sha256"]["test"]
        assert v2_manifest["counts"]["test"] == 9
        assert v2_manifest["counts"]["total"] == 90

        changelog_text = changelog.read_text(encoding="utf-8")
        assert "## v1.0.0" in changelog_text
        assert "## v1.1.0" in changelog_text
        assert "Baseline v1.0.0 split" in changelog_text
        assert "Added 30 new samples while keeping v1.0.0 test frozen" in changelog_text

    def test_cli_manifest_sha256_matches_raw_file_bytes(self, tmp_path: Path) -> None:
        src = tmp_path / "scored.jsonl"
        records = _make_records(per_tone=10)
        # Write unsorted keys intentionally to verify source_sha256 hashes exact input bytes.
        with src.open("w", encoding="utf-8", newline="\n") as handle:
            for rec in records:
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

        out_dir = tmp_path / "v1.0.0"
        rc = cli_main(
            [
                "--input",
                str(src),
                "--output-dir",
                str(out_dir),
                "--version",
                "1.0.0",
                "--seed",
                "42",
            ]
        )
        assert rc == 0

        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        assert (
            hashlib.sha256(src.read_bytes()).hexdigest() == manifest["source_sha256"]
        )
        for name in ("train", "val", "test"):
            split_file = out_dir / f"{name}.jsonl"
            assert (
                hashlib.sha256(split_file.read_bytes()).hexdigest()
                == manifest["split_sha256"][name]
            )

        # Idempotent rerun succeeds when on-disk files and manifest match.
        assert (
            cli_main(
                [
                    "--input",
                    str(src),
                    "--output-dir",
                    str(out_dir),
                    "--version",
                    "1.0.0",
                    "--seed",
                    "42",
                    "--idempotent",
                ]
            )
            == 0
        )

        # Tampering with an on-disk split file makes --idempotent fail loudly.
        with (out_dir / "train.jsonl").open("a", encoding="utf-8") as fh:
            fh.write("{}\n")
        assert (
            cli_main(
                [
                    "--input",
                    str(src),
                    "--output-dir",
                    str(out_dir),
                    "--version",
                    "1.0.0",
                    "--seed",
                    "42",
                    "--idempotent",
                ]
            )
            == 1
        )

    def test_cli_run_dvc_missing_binary_reports_clear_error(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        src = tmp_path / "scored.jsonl"
        write_jsonl(src, _make_records(per_tone=10))
        out_dir = tmp_path / "v1.0.0"

        monkeypatch.setattr("scripts.versioner.cli.shutil.which", lambda _: None)
        rc = cli_main(
            [
                "--input",
                str(src),
                "--output-dir",
                str(out_dir),
                "--version",
                "1.0.0",
                "--run-dvc",
            ]
        )
        assert rc == 1
        captured = capsys.readouterr()
        assert "pip install dvc" in captured.err
        assert not (out_dir / "manifest.json").exists()
        assert not out_dir.exists()

    def test_cli_run_dvc_failure_cleans_up_written_files(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        src = tmp_path / "scored.jsonl"
        write_jsonl(src, _make_records(per_tone=10))
        out_dir = tmp_path / "v1.0.0"
        changelog = tmp_path / "CHANGELOG.md"

        monkeypatch.setattr("scripts.versioner.cli.shutil.which", lambda _: "/usr/bin/dvc")
        monkeypatch.setattr(
            "scripts.versioner.cli.subprocess.run",
            lambda *args, **kwargs: subprocess.CompletedProcess(
                args=args[0], returncode=1, stdout="", stderr="dvc add failed"
            ),
        )
        rc = cli_main(
            [
                "--input",
                str(src),
                "--output-dir",
                str(out_dir),
                "--version",
                "1.0.0",
                "--changelog",
                str(changelog),
                "--run-dvc",
            ]
        )
        assert rc == 1
        assert not (out_dir / "manifest.json").exists()
        assert not out_dir.exists()
        assert not changelog.exists()
