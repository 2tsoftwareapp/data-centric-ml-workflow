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
from scripts.trainer.backends import DEFAULT_SYSTEM_PROMPT, build_system_prompt

import atexit
import shutil
import tempfile

from scripts.generator.cli import main as generator_main
from scripts.trainer import TrainConfig, train_model
from scripts.versioner.cli import main as versioner_main

REPO_ROOT = Path(__file__).resolve().parents[1]


def _build_deployer_fixtures() -> tuple[Path, Path]:
    base = Path(tempfile.mkdtemp(prefix="dcmw_deployer_fixtures_"))
    atexit.register(shutil.rmtree, base, True)
    raw = base / "raw.jsonl"
    assert generator_main(
        ["--count", "200", "--seed", "42", "--output", str(raw), "--report", str(base / "gen_report.json")]
    ) == 0
    ver_dir = base / "versions" / "v1.0.0"
    assert versioner_main(
        ["--input", str(raw), "--output-dir", str(ver_dir), "--version", "1.0.0", "--seed", "42"]
    ) == 0
    ckpt_dir = base / "models" / "v1.0.0-baseline"
    train_model(
        TrainConfig(
            data_dir=str(ver_dir),
            output_dir=str(ckpt_dir),
            backend="baseline",
            seed=42,
        )
    )
    return ckpt_dir, ver_dir / "test.jsonl"


BASELINE_CHECKPOINT, TEST_DATASET = _build_deployer_fixtures()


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

    @pytest.mark.parametrize("timeout_sec", [0, -1.5, True, float("nan"), float("inf")])
    def test_inference_config_rejects_invalid_timeout_sec(self, timeout_sec: float) -> None:
        with pytest.raises(ValueError, match="timeout_sec"):
            InferenceConfig(
                backend="local",
                checkpoint_dir=str(BASELINE_CHECKPOINT),
                timeout_sec=timeout_sec,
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
            force=True,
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
        assert DEFAULT_SYSTEM_PROMPT in modelfile_text
        assert "PARAMETER temperature 0.4" in modelfile_text
        assert "PARAMETER num_predict 128" in modelfile_text
        # Explicit ChatML template: Ollama otherwise falls back to `{{ .Prompt }}`
        # and drops the (tone) system prompt.
        assert 'TEMPLATE """' in modelfile_text
        assert "<|im_start|>{{ .Role }}" in modelfile_text
        assert 'PARAMETER stop "<|im_end|>"' in modelfile_text
        assert f'SYSTEM """{DEFAULT_SYSTEM_PROMPT}"""' in modelfile_text

        script_text = script.read_text(encoding="utf-8")
        assert "convert_hf_to_gguf.py" in script_text
        assert "llama-quantize" in script_text
        assert "ollama create" in script_text
        assert 'QUANT_GGUF="${OUT_DIR}/${MODEL_NAME}-${QUANTIZATION}.gguf"' in script_text
        assert "save_pretrained_merged" in script_text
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

    def test_package_model_refuses_subdirectory_of_checkpoint(self, tmp_path: Path) -> None:
        ckpt = tmp_path / "ckpt"
        ckpt.mkdir()
        cfg = PackageConfig(checkpoint_dir=str(ckpt), output_dir=str(ckpt / "deploy"))
        with pytest.raises(ValueError, match="outside checkpoint_dir"):
            package_model(cfg)

    def test_quantize_script_passes_bash_syntax_with_quotes_and_spaces(
        self, tmp_path: Path
    ) -> None:
        ckpt = tmp_path / "ckpt 'quoted' \"dir\" space"
        ckpt.mkdir()
        (ckpt / "model.json").write_text("{}", encoding="utf-8")
        out_dir = tmp_path / "out 'pkg' space"

        artifact = package_model(
            PackageConfig(
                checkpoint_dir=str(ckpt),
                output_dir=str(out_dir),
                model_name="vn-groupchat-mvp",
                quantization="F16",
                force=True,
            )
        )
        syntax_check = subprocess.run(
            ["bash", "-n", artifact.quantize_script_path],
            capture_output=True,
            text=True,
            check=False,
        )
        assert syntax_check.returncode == 0, syntax_check.stderr

        # Preflight should reject TF-IDF baseline checkpoint before llama.cpp conversion.
        run_baseline = subprocess.run(
            ["bash", artifact.quantize_script_path],
            capture_output=True,
            text=True,
            check=False,
        )
        assert run_baseline.returncode == 1
        assert "TF-IDF baseline checkpoint" in run_baseline.stderr

        # Preflight should also reject unmerged LoRA adapter checkpoint.
        lora_ckpt = tmp_path / "lora_ckpt"
        lora_ckpt.mkdir()
        (lora_ckpt / "adapter_config.json").write_text("{}", encoding="utf-8")
        run_lora = subprocess.run(
            ["bash", artifact.quantize_script_path],
            env={**os.environ, "CHECKPOINT_DIR": str(lora_ckpt)},
            capture_output=True,
            text=True,
            check=False,
        )
        assert run_lora.returncode == 1
        assert "save_pretrained_merged" in run_lora.stderr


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

    def test_run_inference_ollama_unreachable_server(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import urllib.error

        def _refuse(*_args: object, **_kwargs: object) -> None:
            raise urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))

        monkeypatch.setattr("scripts.deployer.infer._http_open", _refuse)
        monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:1")
        cfg = InferenceConfig(backend="ollama", model_name="vn-groupchat-mvp")
        with pytest.raises(RuntimeError, match="ollama server not reachable at http://127.0.0.1:1/api/chat"):
            run_inference("ctx", "q?", cfg)

    def test_run_inference_llama_cli_mocked(self, monkeypatch: pytest.MonkeyPatch) -> None:
        captured: dict[str, object] = {}

        def _fake_run(cmd: list[str], **kwargs: object) -> SimpleNamespace:
            captured["cmd"] = cmd
            captured["kwargs"] = kwargs
            return SimpleNamespace(
                returncode=0,
                stdout="Ok chốt lịch 12h20 nha mọi người! [end of text]\n",
                stderr="",
            )

        monkeypatch.setattr(
            "scripts.deployer.infer.shutil.which", lambda name: f"/usr/local/bin/{name}"
        )
        monkeypatch.setattr("scripts.deployer.infer.subprocess.run", _fake_run)
        cfg = InferenceConfig(
            backend="llama-cli",
            gguf_path="/tmp/model.gguf",
            timeout_sec=12.5,
        )
        result = run_inference(
            "Linh: Trưa nay ăn gì?",
            "12h20 ổn không?",
            cfg,
            tone="informal",
        )
        assert result.backend == "llama-cli"
        assert result.reply == "Ok chốt lịch 12h20 nha mọi người!"
        assert result.truncated is False
        assert result.latency_ms >= 0.0

        cmd = captured["cmd"]
        assert isinstance(cmd, list)
        assert "--single-turn" in cmd
        assert cmd[cmd.index("--temp") + 1] == "0.4"
        assert cmd[cmd.index("-n") + 1] == "128"
        assert cmd[cmd.index("--seed") + 1] == "42"
        assert "-no-cnv" not in cmd
        assert "--no-display-prompt" in cmd
        assert "-sys" in cmd
        assert cmd[cmd.index("-sys") + 1] == build_system_prompt("informal")
        prompt_arg = cmd[cmd.index("-p") + 1]
        assert build_system_prompt("informal") not in prompt_arg
        assert "Ngữ cảnh: Linh: Trưa nay ăn gì?" in prompt_arg
        assert "Câu hỏi: 12h20 ổn không?" in prompt_arg
        kwargs = captured["kwargs"]
        assert isinstance(kwargs, dict)
        assert kwargs["timeout"] == 12.5

    @pytest.mark.parametrize(
        ("backend", "extra_kwargs", "match_text"),
        [
            ("ollama", {"model_name": "vn-groupchat-mvp"}, "ollama request timed out"),
            ("llama-cli", {"gguf_path": "/tmp/model.gguf"}, "llama-cli timed out"),
        ],
    )
    def test_run_inference_timeout_raises_runtime_error(
        self,
        monkeypatch: pytest.MonkeyPatch,
        backend: str,
        extra_kwargs: dict[str, str],
        match_text: str,
    ) -> None:
        def _timeout_run(cmd: list[str], **kwargs: object) -> SimpleNamespace:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=float(kwargs["timeout"]))

        def _timeout_urlopen(*_args: object, **_kwargs: object) -> None:
            raise TimeoutError("timed out")

        monkeypatch.setattr("scripts.deployer.infer._http_open", _timeout_urlopen)

        monkeypatch.setattr(
            "scripts.deployer.infer.shutil.which", lambda name: f"/usr/local/bin/{name}"
        )
        monkeypatch.setattr("scripts.deployer.infer.subprocess.run", _timeout_run)

        cfg = InferenceConfig(backend=backend, timeout_sec=1.5, **extra_kwargs)
        with pytest.raises(RuntimeError, match=match_text):
            run_inference("ctx", "q?", cfg)

    def test_benchmark_latency_runs_warmup_on_non_local_backend(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        llama_calls = 0

        def _fake_run(cmd: list[str], **kwargs: object) -> SimpleNamespace:
            nonlocal llama_calls
            if cmd and "llama-cli" in str(cmd[0]):
                llama_calls += 1
            return SimpleNamespace(returncode=0, stdout="Ok nha!\n", stderr="")

        monkeypatch.setattr(
            "scripts.deployer.infer.shutil.which", lambda name: f"/usr/local/bin/{name}"
        )
        monkeypatch.setattr("scripts.deployer.infer.subprocess.run", _fake_run)

        monkeypatch.setattr("scripts.deployer.infer.platform.platform", lambda: "test-platform")
        queries = _load_test_queries(limit=3)
        cfg = InferenceConfig(backend="llama-cli", gguf_path="/tmp/model.gguf")
        report = benchmark_latency(queries=queries, config=cfg, target_p95_ms=1500.0)
        assert llama_calls == 4  # 1 warm-up + 3 measured queries
        assert report.num_queries == 3
        assert report.backend == "llama-cli"
        assert report.model_type == "gguf-llama-cli"
        assert report.to_dict()["model_type"] == "gguf-llama-cli"

    def test_benchmark_latency_passes_gate(self) -> None:
        queries = _load_test_queries(limit=25)
        cfg = InferenceConfig(
            backend="local",
            checkpoint_dir=str(BASELINE_CHECKPOINT),
        )
        report = benchmark_latency(queries=queries, config=cfg, target_p95_ms=1500.0)
        assert isinstance(report, LatencyReport)
        assert report.backend == "local"
        assert report.model_type == "baseline-tfidf-lookup"
        assert report.to_dict()["model_type"] == "baseline-tfidf-lookup"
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
                "--force",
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
        assert report_json["model_type"] == "baseline-tfidf-lookup"
        assert report_json["num_queries"] == 20
        assert report_json["passed_gate"] is True
        assert report_json["p95_ms"] < 1500.0

    def test_cli_benchmark_refuses_output_inside_checkpoint(self, tmp_path: Path) -> None:
        ckpt_copy = tmp_path / "checkpoint"
        ckpt_copy.mkdir()
        for fname in ("checkpoint_meta.json", "model.json"):
            (ckpt_copy / fname).write_bytes((BASELINE_CHECKPOINT / fname).read_bytes())
        before_hashes = _snapshot_dir_hashes(ckpt_copy)

        rc = deployer_main(
            [
                "benchmark",
                "--backend",
                "local",
                "--checkpoint",
                str(ckpt_copy),
                "--input",
                str(TEST_DATASET),
                "--output",
                str(ckpt_copy / "model.json"),
                "--limit",
                "5",
            ]
        )
        assert rc == 1
        assert _snapshot_dir_hashes(ckpt_copy) == before_hashes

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

    def test_package_eval_report_gate_keep_discard_mismatch_null_and_force(
        self, tmp_path: Path
    ) -> None:
        keep_eval = tmp_path / "keep.json"
        discard_eval = tmp_path / "discard.json"
        null_promo_eval = tmp_path / "null_promo.json"
        other_ckpt_eval = tmp_path / "other_ckpt.json"

        keep_eval.write_text(
            json.dumps(
                {
                    "checkpoint_dir": str(BASELINE_CHECKPOINT),
                    "promotion": {"decision": "KEEP"},
                }
            ),
            encoding="utf-8",
        )
        discard_eval.write_text(
            json.dumps(
                {
                    "checkpoint_dir": str(BASELINE_CHECKPOINT),
                    "promotion": {"decision": "DISCARD"},
                }
            ),
            encoding="utf-8",
        )
        null_promo_eval.write_text(
            json.dumps({"checkpoint_dir": str(BASELINE_CHECKPOINT), "promotion": None}),
            encoding="utf-8",
        )
        other_ckpt_eval.write_text(
            json.dumps(
                {
                    "checkpoint_dir": str(tmp_path / "other_checkpoint"),
                    "promotion": {"decision": "KEEP"},
                }
            ),
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="eval_report_path is required"):
            package_model(
                PackageConfig(
                    checkpoint_dir=str(BASELINE_CHECKPOINT),
                    output_dir=str(tmp_path / "out_no_eval"),
                )
            )

        with pytest.raises(FileNotFoundError, match="Evaluation report not found"):
            package_model(
                PackageConfig(
                    checkpoint_dir=str(BASELINE_CHECKPOINT),
                    output_dir=str(tmp_path / "out_missing"),
                    eval_report_path=str(tmp_path / "nope.json"),
                )
            )

        with pytest.raises(ValueError, match="Refusing to package checkpoint"):
            package_model(
                PackageConfig(
                    checkpoint_dir=str(BASELINE_CHECKPOINT),
                    output_dir=str(tmp_path / "out_discard"),
                    eval_report_path=str(discard_eval),
                )
            )

        with pytest.raises(ValueError, match="Refusing to package checkpoint"):
            package_model(
                PackageConfig(
                    checkpoint_dir=str(BASELINE_CHECKPOINT),
                    output_dir=str(tmp_path / "out_null_promo"),
                    eval_report_path=str(null_promo_eval),
                )
            )

        with pytest.raises(ValueError, match="does not match target checkpoint"):
            package_model(
                PackageConfig(
                    checkpoint_dir=str(BASELINE_CHECKPOINT),
                    output_dir=str(tmp_path / "out_mismatch"),
                    eval_report_path=str(other_ckpt_eval),
                )
            )

        forced_art = package_model(
            PackageConfig(
                checkpoint_dir=str(BASELINE_CHECKPOINT),
                output_dir=str(tmp_path / "out_forced"),
                eval_report_path=str(discard_eval),
                force=True,
            )
        )
        forced_manifest = json.loads(Path(forced_art.manifest_path).read_text(encoding="utf-8"))
        assert forced_manifest["promotion_decision"] == "DISCARD"
        assert forced_manifest["forced"] is True

        keep_art = package_model(
            PackageConfig(
                checkpoint_dir=str(BASELINE_CHECKPOINT),
                output_dir=str(tmp_path / "out_keep"),
                eval_report_path=str(keep_eval),
                force=True,
            )
        )
        keep_manifest = json.loads(Path(keep_art.manifest_path).read_text(encoding="utf-8"))
        assert keep_manifest["promotion_decision"] == "KEEP"
        assert keep_manifest["forced"] is False


class _FakeOllamaResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeOllamaResponse":
        return self

    def __exit__(self, *_exc: object) -> None:
        return None


@pytest.mark.parametrize(
    ("host", "expected"),
    [("127.0.0.2", "direct"), ("[::1]", "direct"), ("localhost", "direct"),
     ("0.0.0.0", "proxy"), ("ollama.example", "proxy")],
)
def test_http_open_bypasses_proxy_for_loopback(monkeypatch, host, expected):
    import urllib.request

    from scripts.deployer.infer import _http_open

    def build_opener(handler):
        assert handler.proxies == {}
        return SimpleNamespace(open=lambda request, timeout: "direct")

    monkeypatch.setattr(urllib.request, "build_opener", build_opener)
    monkeypatch.setattr(urllib.request, "urlopen", lambda request, timeout: "proxy")
    assert _http_open(urllib.request.Request(f"http://{host}:11434"), timeout=1) == expected


@pytest.mark.parametrize(("modelfile", "has_blob"), [
    (None, False),
    ("FROM qwen2.5:latest", False),
    ("FROM /models/blobs/sha256-" + "a" * 64, True),
    (r"FROM C:\models\blobs\sha256-" + "a" * 64, True),
])
def test_ollama_model_blob_sha256(monkeypatch, modelfile, has_blob):
    from scripts.deployer.infer import ollama_model_blob_sha256

    monkeypatch.setattr(
        "scripts.deployer.infer._ollama_metadata_request",
        lambda *args, **kwargs: {"modelfile": modelfile},
    )
    assert ollama_model_blob_sha256("example", 1) == ("a" * 64 if has_blob else None)


def test_ollama_backend_sends_training_system_prompt_per_tone(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.trainer.backends import TONE_INSTRUCTIONS, format_chat_sample

    captured: list[dict[str, object]] = []
    urls: list[str] = []

    def fake_urlopen(request: object, timeout: float) -> _FakeOllamaResponse:
        urls.append(request.full_url)  # type: ignore[attr-defined]
        captured.append(json.loads(request.data.decode("utf-8")))  # type: ignore[attr-defined]
        return _FakeOllamaResponse({"message": {"role": "assistant", "content": "Ok đi quán đầu ngõ nhé."}})

    monkeypatch.setattr("scripts.deployer.infer._http_open", fake_urlopen)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)

    cfg = InferenceConfig(backend="ollama", model_name="vn-groupchat-mvp")
    context, question = "Nhóm đang bàn ăn trưa.", "Trưa nay ăn gì?"
    tones = ("formal", "informal", "teencode", None)
    for tone in tones:
        res = run_inference(context=context, question=question, config=cfg, tone=tone)
        assert res.backend == "ollama"
        assert res.reply == "Ok đi quán đầu ngõ nhé."

    assert urls == ["http://127.0.0.1:11434/api/chat"] * 4
    systems = [payload["messages"][0]["content"] for payload in captured]  # type: ignore[index]
    assert len(set(systems)) == 4, "Each tone must produce a distinct system prompt"
    for tone, payload in zip(tones, captured):
        assert payload["model"] == "vn-groupchat-mvp"
        assert payload["stream"] is False
        assert payload["options"] == {"temperature": 0.4, "num_predict": 128, "seed": 42}
        # Train/serve parity: identical system + user messages to the SFT chat format.
        record = {"context": context, "question": question, "reply": "x"}
        if tone is not None:
            record["tone"] = tone
        assert payload["messages"] == format_chat_sample(record)["messages"][:2]
    assert TONE_INSTRUCTIONS["formal"] in systems[0]
    assert TONE_INSTRUCTIONS["informal"] in systems[1]
    assert TONE_INSTRUCTIONS["teencode"] in systems[2]
    assert systems[3] == DEFAULT_SYSTEM_PROMPT

    # Unknown tone values fall back to the base prompt (matching build_system_prompt).
    run_inference(context=context, question=question, config=cfg, tone="unknown-tone")
    assert captured[-1]["messages"] == captured[3]["messages"]


def test_benchmark_latency_records_hardware_metadata() -> None:
    cfg = InferenceConfig(backend="local", checkpoint_dir=str(BASELINE_CHECKPOINT))
    queries = _load_test_queries(limit=5)
    report = benchmark_latency(queries=queries, config=cfg, target_p95_ms=1500.0)
    payload = report.to_dict()

    assert isinstance(payload.get("hardware"), dict)
    hw = payload["hardware"]
    assert isinstance(hw["machine"], str) and hw["machine"]
    assert isinstance(hw["cpu"], str) and hw["cpu"]
    assert isinstance(hw["cpu_count"], int) and hw["cpu_count"] >= 0
    assert hw["accelerator"] in ("apple-silicon", "cpu", "cuda")
    if "ram_gb" in hw:
        assert hw["ram_gb"] > 0
    assert payload["seed"] == 42
    assert payload["temperature"] == 0.4
    assert payload["num_predict"] == 128


def test_package_lineage_accepts_relative_merged_checkpoint_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models" / "v9-unsloth").mkdir(parents=True)
    (tmp_path / "models" / "v9-unsloth-merged").mkdir()
    (tmp_path / "models" / "v9-unsloth" / "checkpoint_meta.json").write_text(
        json.dumps({"backend": "unsloth", "merged_checkpoint_dir": "models/v9-unsloth-merged"}),
        encoding="utf-8",
    )
    report = tmp_path / "eval.json"
    report.write_text(
        json.dumps({"checkpoint_dir": "models/v9-unsloth", "promotion": {"decision": "KEEP"}}),
        encoding="utf-8",
    )
    art = package_model(
        PackageConfig(
            checkpoint_dir="models/v9-unsloth-merged",
            output_dir="out",
            eval_report_path=str(report),
        )
    )
    manifest = json.loads(Path(art.manifest_path).read_text(encoding="utf-8"))
    assert manifest["evaluated_adapter"] == "models/v9-unsloth"
    assert manifest["forced"] is False


def test_package_accepts_merged_checkpoint_of_evaluated_adapter(tmp_path: Path) -> None:
    adapter = tmp_path / "v9-unsloth"
    merged = tmp_path / "v9-unsloth-merged"
    unrelated = tmp_path / "v9-other-merged"
    for directory in (adapter, merged, unrelated):
        directory.mkdir()
    (merged / "config.json").write_text("{}", encoding="utf-8")
    (unrelated / "config.json").write_text("{}", encoding="utf-8")
    (adapter / "checkpoint_meta.json").write_text(
        json.dumps({"backend": "unsloth", "merged_checkpoint_dir": str(merged)}),
        encoding="utf-8",
    )

    def _eval(decision: str) -> str:
        path = tmp_path / f"eval-{decision}.json"
        path.write_text(
            json.dumps({"checkpoint_dir": str(adapter), "promotion": {"decision": decision}}),
            encoding="utf-8",
        )
        return str(path)

    art = package_model(
        PackageConfig(
            checkpoint_dir=str(merged),
            output_dir=str(tmp_path / "out_keep"),
            eval_report_path=_eval("KEEP"),
        )
    )
    manifest = json.loads(Path(art.manifest_path).read_text(encoding="utf-8"))
    assert manifest["promotion_decision"] == "KEEP"
    assert manifest["evaluated_adapter"] == str(adapter)
    assert manifest["source_checkpoint_meta"] == {}
    assert manifest["evaluated_adapter_meta"]["backend"] == "unsloth"
    assert manifest["forced"] is False

    # A merged dir the adapter does not point to is still a mismatch.
    with pytest.raises(ValueError, match="does not match target checkpoint"):
        package_model(
            PackageConfig(
                checkpoint_dir=str(unrelated),
                output_dir=str(tmp_path / "out_unrelated"),
                eval_report_path=_eval("KEEP"),
            )
        )

    # The adapter's DISCARD still blocks its merged export, even with allow-baseline.
    with pytest.raises(ValueError, match="Refusing to package checkpoint"):
        package_model(
            PackageConfig(
                checkpoint_dir=str(merged),
                output_dir=str(tmp_path / "out_discard"),
                eval_report_path=_eval("DISCARD"),
                on_discard="allow-baseline",
            )
        )


def test_quantize_script_stages_transformers5_tokenizer_config(tmp_path: Path) -> None:
    """The generated script normalizes list-valued extra_special_tokens without touching the checkpoint."""
    from scripts.deployer.package import _render_quantize_script

    ckpt = tmp_path / "merged"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}", encoding="utf-8")
    (ckpt / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    original = {"extra_special_tokens": ["<|im_start|>", "<|im_end|>"], "eos_token": "<|im_end|>"}
    (ckpt / "tokenizer_config.json").write_text(json.dumps(original), encoding="utf-8")

    script = _render_quantize_script(
        PackageConfig(checkpoint_dir=str(ckpt), output_dir=str(tmp_path / "out")),
        ckpt,
        tmp_path / "out",
    )
    blocks = script.split("<<'PY'\n")[1:]
    staging_py = next(
        code for code in (b.split("\nPY\n")[0] for b in blocks) if "extra_special_tokens" in code
    )
    stage = tmp_path / "stage"
    proc = subprocess.run(
        [sys.executable, "-", str(ckpt), str(stage)],
        input=staging_py,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == str(stage)
    staged = json.loads((stage / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert "extra_special_tokens" not in staged
    assert staged["additional_special_tokens"] == ["<|im_start|>", "<|im_end|>"]
    assert staged["chat_template"] == "{{ messages }}"
    assert (stage / "config.json").is_symlink()
    assert json.loads((ckpt / "tokenizer_config.json").read_text(encoding="utf-8")) == original

    # Checkpoints already in the transformers<5 format are converted in place.
    (ckpt / "tokenizer_config.json").write_text(json.dumps({"eos_token": "x"}), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-", str(ckpt), str(stage)],
        input=staging_py,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == str(ckpt.resolve())



def test_run_inference_ollama_non_json_body_raises_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class _PlainResponse:
        def read(self) -> bytes:
            return b"<html>not json</html>"

        def __enter__(self) -> "_PlainResponse":
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

    monkeypatch.setattr(
        "scripts.deployer.infer._http_open",
        lambda *_args, **_kwargs: _PlainResponse(),
    )
    cfg = InferenceConfig(backend="ollama", model_name="vn-groupchat-mvp")
    with pytest.raises(RuntimeError, match="ollama /api/chat returned non-JSON"):
        run_inference("ctx", "q?", cfg)


def test_chatml_modelfile_template_renders_expected_chatml() -> None:
    """Pin the intended ChatML wrapping of CHATML_TEMPLATE (Go text/template semantics)."""
    from scripts.deployer.package import CHATML_TEMPLATE, _render_modelfile
    from scripts.deployer.models import PackageConfig
    from scripts.trainer.backends import DEFAULT_SYSTEM_PROMPT

    rendered = _render_modelfile(
        PackageConfig(checkpoint_dir="ckpt", output_dir="out", model_name="demo")
    )
    assert CHATML_TEMPLATE in rendered

    def render(*, system: str = "", messages: list[dict[str, str]] | None = None, prompt: str = "", response: str = "") -> str:
        # Faithful transcription of the two branches in CHATML_TEMPLATE.
        parts: list[str] = []
        if messages is not None:
            if system and (not messages or messages[0]["role"] != "system"):
                parts.append(f"<|im_start|>system\n{system}<|im_end|>\n")
            for index, message in enumerate(messages):
                last = index == len(messages) - 1
                parts.append(f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n")
                if last and message["role"] != "assistant":
                    parts.append("<|im_start|>assistant\n")
        else:
            if system:
                parts.append(f"<|im_start|>system\n{system}<|im_end|>\n")
            if prompt:
                parts.append(f"<|im_start|>user\n{prompt}<|im_end|>\n")
            parts.append("<|im_start|>assistant\n")
        parts.append(response)
        if response:
            parts.append("<|im_end|>")
        return "".join(parts)

    # /api/chat path: first message is already role=system, so .System is not prepended again.
    chat = render(
        system=DEFAULT_SYSTEM_PROMPT,
        messages=[
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": "Câu hỏi: Trưa nay ăn gì?"},
        ],
    )
    assert chat.startswith(f"<|im_start|>system\n{DEFAULT_SYSTEM_PROMPT}<|im_end|>\n")
    assert chat.count("<|im_start|>system") == 1
    assert "<|im_start|>user\nCâu hỏi: Trưa nay ăn gì?<|im_end|>\n<|im_start|>assistant\n" in chat

    # Bare .System + .Prompt path (`ollama run` without a chat payload).
    prompt_path = render(system=DEFAULT_SYSTEM_PROMPT, prompt="Câu hỏi: Trưa nay ăn gì?")
    assert prompt_path == (
        f"<|im_start|>system\n{DEFAULT_SYSTEM_PROMPT}<|im_end|>\n"
        "<|im_start|>user\nCâu hỏi: Trưa nay ăn gì?<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

    # If Messages do not start with system, the template prepends .System.
    prepended = render(
        system=DEFAULT_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": "xin chào"}],
    )
    assert prepended.startswith(f"<|im_start|>system\n{DEFAULT_SYSTEM_PROMPT}<|im_end|>\n")
    assert "<|im_start|>user\nxin chào<|im_end|>\n<|im_start|>assistant\n" in prepended



def test_collect_hardware_info_records_nvidia_smi(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from scripts.deployer import infer as infer_mod

    def fake_which(name: str) -> str | None:
        return "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None

    def fake_run(cmd: list[str], **_kwargs: object) -> SimpleNamespace:
        assert "nvidia-smi" in str(cmd[0])
        return SimpleNamespace(returncode=0, stdout="Tesla T4, 15360\nTesla T4, 15360\n")

    monkeypatch.setattr(infer_mod.platform, "system", lambda: "Linux")
    monkeypatch.setattr(infer_mod.shutil, "which", fake_which)
    monkeypatch.setattr(infer_mod.subprocess, "run", fake_run)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    info = infer_mod._collect_hardware_info()
    assert info["accelerator"] == "cuda"
    assert info["gpu_name"] == "Tesla T4"
    assert info["gpu_count"] == 2
    assert info["vram_gb"] == 15.0
