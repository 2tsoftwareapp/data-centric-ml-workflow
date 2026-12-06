from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.deployer import (
    InferenceConfig,
    InferenceResult,
    LatencyReport,
    PackageArtifact,
    PackageConfig,
    benchmark_latency,
    enforce_reply_constraints,
    package_model,
    run_inference,
)
from scripts.deployer.cli import main as deployer_main

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE_CHECKPOINT = (
    REPO_ROOT / "examples" / "vn-groupchat-mvp" / "models" / "v1.0.0-baseline"
)
TEST_DATASET = (
    REPO_ROOT / "examples" / "vn-groupchat-mvp" / "versions" / "v1.0.0" / "test.jsonl"
)


def _snapshot_dir_hashes(directory: Path) -> dict[str, str]:
    snapshot: dict[str, str] = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            rel = str(path.relative_to(directory))
            snapshot[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return snapshot


def _load_test_queries(limit: int = 20) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    with TEST_DATASET.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(json.loads(stripped))
            if len(records) >= limit:
                break
    return records


class TestConfigValidation:
    def test_package_config_valid_defaults(self, tmp_path: Path) -> None:
        cfg = PackageConfig(
            checkpoint_dir=str(BASELINE_CHECKPOINT),
            output_dir=str(tmp_path / "pkg"),
        )
        assert cfg.model_name == "vn-groupchat-mvp"
        assert cfg.quantization == "Q4_K_M"
        assert cfg.max_reply_chars == 300

    @pytest.mark.parametrize("quant", ["Q2_K", "INT4", "", "q4_k_m"])
    def test_package_config_rejects_invalid_quantization(
        self, tmp_path: Path, quant: str
    ) -> None:
        with pytest.raises(ValueError, match="quantization"):
            PackageConfig(
                checkpoint_dir=str(BASELINE_CHECKPOINT),
                output_dir=str(tmp_path / "pkg"),
                quantization=quant,
            )

    @pytest.mark.parametrize("max_chars", [0, -5, 19, True])
    def test_package_config_rejects_invalid_max_reply_chars(
        self, tmp_path: Path, max_chars: int
    ) -> None:
        with pytest.raises(ValueError, match="max_reply_chars"):
            PackageConfig(
                checkpoint_dir=str(BASELINE_CHECKPOINT),
                output_dir=str(tmp_path / "pkg"),
                max_reply_chars=max_chars,
            )

    @pytest.mark.parametrize("model_name", ["", "   "])
    def test_package_config_rejects_empty_model_name(
        self, tmp_path: Path, model_name: str
    ) -> None:
        with pytest.raises(ValueError, match="model_name"):
            PackageConfig(
                checkpoint_dir=str(BASELINE_CHECKPOINT),
                output_dir=str(tmp_path / "pkg"),
                model_name=model_name,
            )

    def test_inference_config_rejects_invalid_backend(self) -> None:
        with pytest.raises(ValueError, match="backend"):
            InferenceConfig(backend="vllm", checkpoint_dir=str(BASELINE_CHECKPOINT))

    def test_inference_config_requires_backend_specific_fields(self) -> None:
        with pytest.raises(ValueError, match="checkpoint_dir"):
            InferenceConfig(backend="local", checkpoint_dir=None)
        with pytest.raises(ValueError, match="model_name"):
            InferenceConfig(backend="ollama", model_name="")
        with pytest.raises(ValueError, match="gguf_path"):
            InferenceConfig(backend="llama-cli", gguf_path="   ")

    def test_inference_config_rejects_small_max_reply_chars(self) -> None:
        with pytest.raises(ValueError, match="max_reply_chars"):
            InferenceConfig(
                backend="local",
                checkpoint_dir=str(BASELINE_CHECKPOINT),
                max_reply_chars=10,
            )


class TestPackageModel:
    def test_package_model_writes_artifacts_without_modifying_checkpoint(
        self, tmp_path: Path
    ) -> None:
        ckpt_copy = tmp_path / "checkpoint"
        ckpt_copy.mkdir()
        for fname in ("checkpoint_meta.json", "model.json"):
            (ckpt_copy / fname).write_bytes((BASELINE_CHECKPOINT / fname).read_bytes())

        before_hashes = _snapshot_dir_hashes(ckpt_copy)
        out_dir = tmp_path / "deploy_pkg"

        config = PackageConfig(
            checkpoint_dir=str(ckpt_copy),
            output_dir=str(out_dir),
            model_name="vn-groupchat-mvp",
            quantization="Q4_K_M",
            max_reply_chars=280,
        )
        artifact = package_model(config)

        assert isinstance(artifact, PackageArtifact)
        assert _snapshot_dir_hashes(ckpt_copy) == before_hashes

        modelfile = Path(artifact.modelfile_path)
        script = Path(artifact.quantize_script_path)
        manifest = Path(artifact.manifest_path)

        assert modelfile.is_file()
        assert script.is_file()
        assert manifest.is_file()

        modelfile_text = modelfile.read_text(encoding="utf-8")
        assert "FROM ./vn-groupchat-mvp-Q4_K_M.gguf" in modelfile_text
        assert "SYSTEM" in modelfile_text
        assert "tiếng Việt" in modelfile_text
        assert "PARAMETER temperature 0.4" in modelfile_text
        assert "PARAMETER num_predict 128" in modelfile_text

        script_text = script.read_text(encoding="utf-8")
        assert "convert_hf_to_gguf.py" in script_text
        assert "llama-quantize" in script_text
        assert "ollama create" in script_text
        assert os.access(script, os.X_OK)

        manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
        assert manifest_data["model_name"] == "vn-groupchat-mvp"
        assert manifest_data["quantization"] == "Q4_K_M"
        assert manifest_data["source_checkpoint"] == str(ckpt_copy)
        assert manifest_data["source_checkpoint_meta"]["dataset_version"] == "1.0.0"
        assert manifest_data["generated_files"]["modelfile"] == str(modelfile)
        assert manifest_data["generated_files"]["quantize_script"] == str(script)
        assert manifest_data["generated_files"]["manifest"] == str(manifest)

    def test_package_model_missing_checkpoint_raises(self, tmp_path: Path) -> None:
        cfg = PackageConfig(
            checkpoint_dir=str(tmp_path / "missing"),
            output_dir=str(tmp_path / "out"),
        )
        with pytest.raises(FileNotFoundError):
            package_model(cfg)

    def test_package_model_refuses_in_place_output(self, tmp_path: Path) -> None:
        ckpt = tmp_path / "ckpt"
        ckpt.mkdir()
        cfg = PackageConfig(checkpoint_dir=str(ckpt), output_dir=str(ckpt))
        with pytest.raises(ValueError, match="distinct"):
            package_model(cfg)


class TestReplyConstraints:
    def test_normalizes_whitespace_without_truncation(self) -> None:
        raw = "  Chốt lịch   10h30\n\nnha cả nhà!\t "
        clean, truncated = enforce_reply_constraints(raw, max_chars=100)
        assert clean == "Chốt lịch 10h30 nha cả nhà!"
        assert truncated is False

    def test_truncates_cleanly_at_word_boundary(self) -> None:
        raw = "Mình đồng ý chốt lịch họp chiều nay lúc 15h30 tại phòng họp tầng 3 cùng cả nhóm nhé mọi người"
        clean, truncated = enforce_reply_constraints(raw, max_chars=40)
        assert truncated is True
        assert len(clean) <= 40
        assert clean == "Mình đồng ý chốt lịch họp chiều nay lúc"
        assert not clean.endswith(" ")

    def test_truncates_single_long_token(self) -> None:
        raw = "a" * 50
        clean, truncated = enforce_reply_constraints(raw, max_chars=20)
        assert truncated is True
        assert clean == "a" * 20


class TestInferenceAndBenchmark:
    def test_run_inference_local_baseline(self) -> None:
        cfg = InferenceConfig(
            backend="local",
            checkpoint_dir=str(BASELINE_CHECKPOINT),
            max_reply_chars=300,
        )
        result = run_inference(
            context="Linh: Trưa nay ăn bún bò Huế ở quán nhỏ phía sau sảnh không cả nhà?",
            question="Mọi người thấy trưa nay đi ăn lúc 12h20 ổn không?",
            config=cfg,
            tone="informal",
        )
        assert isinstance(result, InferenceResult)
        assert result.backend == "local"
        assert result.reply.strip() != ""
        assert result.latency_ms > 0.0
        assert len(result.reply) <= 300
        assert result.truncated is False

    def test_run_inference_local_enforces_truncation(self) -> None:
        cfg = InferenceConfig(
            backend="local",
            checkpoint_dir=str(BASELINE_CHECKPOINT),
            max_reply_chars=25,
        )
        result = run_inference(
            context="Đức: Chiều nay có buổi retrospective về giao diện giỏ hàng lúc 10h30.",
            question="Chốt lịch họp ở góc thảo luận mở lúc 10h30 nhé?",
            config=cfg,
        )
        assert len(result.reply) <= 25
        assert result.truncated is True

    def test_run_inference_ollama_missing_binary(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("scripts.deployer.infer.shutil.which", lambda _: None)
        cfg = InferenceConfig(backend="ollama", model_name="vn-groupchat-mvp")
        with pytest.raises(RuntimeError, match="ollama executable not found"):
            run_inference("ctx", "q?", cfg)

    def test_run_inference_llama_cli_mocked(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "scripts.deployer.infer.shutil.which", lambda name: f"/usr/local/bin/{name}"
        )
        monkeypatch.setattr(
            "scripts.deployer.infer.subprocess.run",
            lambda *args, **kwargs: SimpleNamespace(
                returncode=0,
                stdout="Ok chốt lịch 12h20 nha mọi người!\n",
                stderr="",
            ),
        )
        cfg = InferenceConfig(backend="llama-cli", gguf_path="/tmp/model.gguf")
        result = run_inference("Linh: Trưa nay ăn gì?", "12h20 ổn không?", cfg)
        assert result.backend == "llama-cli"
        assert result.reply == "Ok chốt lịch 12h20 nha mọi người!"
        assert result.truncated is False
        assert result.latency_ms >= 0.0

    def test_benchmark_latency_passes_gate(self) -> None:
        queries = _load_test_queries(limit=25)
        cfg = InferenceConfig(
            backend="local",
            checkpoint_dir=str(BASELINE_CHECKPOINT),
        )
        report = benchmark_latency(queries=queries, config=cfg, target_p95_ms=1500.0)
        assert isinstance(report, LatencyReport)
        assert report.backend == "local"
        assert report.num_queries == 25
        assert report.p50_ms > 0.0
        assert report.p50_ms <= report.p95_ms <= report.max_ms
        assert report.mean_ms > 0.0
        assert report.target_p95_ms == 1500.0
        assert report.passed_gate is True
        assert report.platform != ""

    def test_benchmark_latency_fails_tight_gate(self) -> None:
        queries = _load_test_queries(limit=5)
        cfg = InferenceConfig(
            backend="local",
            checkpoint_dir=str(BASELINE_CHECKPOINT),
        )
        report = benchmark_latency(queries=queries, config=cfg, target_p95_ms=1e-9)
        assert report.passed_gate is False


class TestCLI:
    def test_cli_package_demo_and_benchmark_e2e(self, tmp_path: Path) -> None:
        pkg_dir = tmp_path / "pkg_out"
        pkg_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.deployer",
                "package",
                "--checkpoint",
                str(BASELINE_CHECKPOINT),
                "--output-dir",
                str(pkg_dir),
                "--model-name",
                "vn-groupchat-mvp",
                "--quantization",
                "Q4_K_M",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert pkg_proc.returncode == 0, pkg_proc.stderr
        pkg_json = json.loads(pkg_proc.stdout)
        assert Path(pkg_json["modelfile_path"]).is_file()
        assert Path(pkg_json["quantize_script_path"]).is_file()
        assert Path(pkg_json["manifest_path"]).is_file()

        demo_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.deployer",
                "demo",
                "--backend",
                "local",
                "--checkpoint",
                str(BASELINE_CHECKPOINT),
                "--context",
                "Linh: Trưa nay ăn bún bò Huế không cả nhà?",
                "--question",
                "Đi lúc 12h20 ổn không mọi người?",
                "--tone",
                "informal",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert demo_proc.returncode == 0, demo_proc.stderr
        demo_json = json.loads(demo_proc.stdout)
        assert set(demo_json.keys()) == {"reply", "latency_ms", "backend", "truncated"}
        assert demo_json["backend"] == "local"
        assert demo_json["reply"] != ""
        assert demo_json["latency_ms"] > 0.0

        report_path = tmp_path / "latency_report.json"
        bench_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.deployer",
                "benchmark",
                "--backend",
                "local",
                "--checkpoint",
                str(BASELINE_CHECKPOINT),
                "--input",
                str(TEST_DATASET),
                "--output",
                str(report_path),
                "--limit",
                "20",
                "--target-p95-ms",
                "1500",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert bench_proc.returncode == 0, bench_proc.stderr
        assert report_path.is_file()
        report_json = json.loads(report_path.read_text(encoding="utf-8"))
        assert report_json["num_queries"] == 20
        assert report_json["passed_gate"] is True
        assert report_json["p95_ms"] < 1500.0

    def test_cli_returns_nonzero_on_error(self) -> None:
        rc = deployer_main(
            [
                "demo",
                "--backend",
                "local",
                "--context",
                "ctx",
                "--question",
                "q?",
            ]
        )
        assert rc == 1
