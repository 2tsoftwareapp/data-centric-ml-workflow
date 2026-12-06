from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def test_end_to_end_pipeline_runs_all_stages_and_keeps_model(tmp_path: Path) -> None:
    work_dir = tmp_path / "mvp_run"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.run_e2e",
            "--work-dir",
            str(work_dir),
            "--count",
            "90",
            "--version",
            "1.0.0",
            "--threshold",
            "0.75",
            "--seed",
            "42",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr

    summary = json.loads((work_dir / "e2e_summary.json").read_text(encoding="utf-8"))
    assert summary["collection"]["total"] == 90
    assert summary["cleaning"]["kept"] > 0
    assert summary["scoring"]["kept"] > 0
    assert summary["manifest"]["counts"]["total"] == summary["scoring"]["kept"]
    assert summary["evaluation"]["promotion"]["decision"] == "KEEP"
    assert summary["deployed"] is True
    assert summary["latency"]["passed_gate"] is True
    assert (work_dir / "deploy" / "v1.0.0" / "Modelfile").is_file()
    assert (work_dir / "CHANGELOG.md").is_file()
