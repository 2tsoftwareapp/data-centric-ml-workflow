from __future__ import annotations

import json
from pathlib import Path

import yaml

from scripts.common.params import load_params
from scripts.deployer.models import InferenceConfig, PackageConfig
from scripts.deployer.package import _render_modelfile

REPO_ROOT = Path(__file__).resolve().parents[1]
MVP = Path("examples/vn-groupchat-mvp")
DEPLOY = MVP / "deploy/v1.1.0-unsloth"


def test_published_gguf_matches_packaging_and_evaluation_metadata() -> None:
    def read_json(path: Path) -> dict:
        return json.loads((REPO_ROOT / path).read_text(encoding="utf-8"))

    params = load_params()
    gpu = params["train_gpu"]
    deploy = params["deploy"]
    report_path = MVP / "eval/v1.1.0-unsloth-eval.json"
    provenance = read_json(DEPLOY / "build_provenance.json")
    manifest = read_json(DEPLOY / "deploy_manifest.json")
    evaluation = read_json(report_path)
    lineage = manifest["evaluated_adapter_meta"]

    assert manifest["model_name"] == provenance["model_name"] == deploy["model_name"]
    assert manifest["quantization"] == provenance["quantization"] == deploy["quantization"]
    assert manifest["max_reply_chars"] == deploy["max_reply_chars"]
    assert manifest["source_checkpoint"] == provenance["checkpoint_dir"] == gpu["save_merged_dir"]
    assert manifest["source_checkpoint"] == lineage["merged_checkpoint_dir"]
    assert manifest["eval_report_path"] == provenance["eval_report"] == report_path.as_posix()
    assert manifest["evaluated_adapter"] == evaluation["checkpoint_dir"] == gpu["output_dir"]
    assert manifest["promotion_decision"] == evaluation["promotion"]["decision"] == "KEEP"
    assert manifest["forced"] is False
    assert provenance["deploy_version"] == f"v{lineage['dataset_version']}"
    assert provenance["llama_cpp_ref"] == "b5092"
    assert provenance["llama_cpp_commit"] == "d3bd7193ba66c15963fd1c59448f22019a8caf6e"
    for name in ("backend", "base_model", "epochs", "learning_rate", "lora_r",
                 "max_seq_length", "replay_ratio", "seed", "code_version"):
        assert lineage[name] == gpu[name], name
    assert evaluation["frozen_test_verified"] is True

    modelfile = (REPO_ROOT / DEPLOY / "Modelfile").read_text(encoding="utf-8")
    config = PackageConfig(
        checkpoint_dir=manifest["source_checkpoint"],
        output_dir=DEPLOY.as_posix(),
        model_name=deploy["model_name"],
        quantization=deploy["quantization"],
        max_reply_chars=deploy["max_reply_chars"],
    )
    assert modelfile == _render_modelfile(config)
    assert "{{- if .Messages }}" in modelfile
    assert "<|im_start|>{{ .Role }}" in modelfile
    infer = InferenceConfig(backend="ollama", model_name=config.model_name)
    assert f"PARAMETER temperature {infer.temperature}" in modelfile.splitlines()
    assert f"PARAMETER num_predict {infer.num_predict}" in modelfile.splitlines()
    assert [line for line in modelfile.splitlines() if line.startswith("PARAMETER stop ")] == [
        'PARAMETER stop "<|im_start|>"',
        'PARAMETER stop "<|im_end|>"',
    ]

    gguf = manifest["gguf_filename"]
    assert modelfile.splitlines()[0] == f"FROM ./{gguf}"
    pointer = yaml.safe_load((REPO_ROOT / DEPLOY / f"{gguf}.dvc").read_text(encoding="utf-8"))
    assert pointer["outs"][0]["path"] == gguf
    assert pointer["outs"][0]["md5"] == "e1be072ff9b6447c39aa8e2874350e7b"
