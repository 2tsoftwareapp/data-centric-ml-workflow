from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from scripts.common.params import load_params
from scripts.common.paths import find_project_root


def test_find_project_root_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    custom = tmp_path / "custom_proj"
    custom.mkdir()
    monkeypatch.setenv("DCMW_PROJECT_ROOT", str(custom))
    assert find_project_root(tmp_path) == custom.resolve()


def test_find_project_root_prefers_project_markers_over_git_and_ignores_submodule_gitfile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DCMW_PROJECT_ROOT", raising=False)

    # Outer project has params.yaml and .git dir; nested submodule has a `.git` file (not dir).
    outer = tmp_path / "vitext"
    sub = outer / "framework" / "scripts"
    sub.mkdir(parents=True)
    (outer / ".git").mkdir()
    (outer / "params.yaml").write_text("data:\n  seed: 99\n", encoding="utf-8")
    (outer / "framework" / ".git").write_text("gitdir: ../.git/modules/framework\n", encoding="utf-8")

    assert find_project_root(sub) == outer.resolve()

    # Even without params.yaml, submodule `.git` file is skipped in favor of parent `.git` directory.
    (outer / "params.yaml").unlink()
    assert find_project_root(sub) == outer.resolve()


def test_find_project_root_prefers_nested_dvc_yaml_over_outer_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DCMW_PROJECT_ROOT", raising=False)

    repo = tmp_path / "mono"
    proj = repo / "projects" / "vitts"
    leaf = proj / "eval"
    leaf.mkdir(parents=True)
    (repo / ".git").mkdir()
    (proj / "dvc.yaml").write_text("stages: {}\n", encoding="utf-8")

    assert find_project_root(leaf) == proj.resolve()


def test_find_project_root_fallback_and_load_params_bundled_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DCMW_PROJECT_ROOT", raising=False)
    isolated = tmp_path / "no_markers"
    isolated.mkdir()
    fallback = tmp_path / "fallback_root"
    fallback.mkdir()

    assert find_project_root(isolated, fallback=fallback) == fallback.resolve()
    assert find_project_root(isolated) == isolated.resolve()

    # Simulate non-editable wheel install where DEFAULT_PARAMS_PATH does not exist.
    monkeypatch.chdir(isolated)
    monkeypatch.setattr("scripts.common.params.DEFAULT_PARAMS_PATH", isolated / "missing_params.yaml")
    params = load_params()
    assert params["data"]["seed"] == 42
    assert params["data"]["versions_root"] == "versions"
    assert "vn-groupchat-mvp" not in str(params)


def test_submodule_with_own_params_yields_to_parent_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("DCMW_PROJECT_ROOT", raising=False)

    outer = tmp_path / "vitext"
    framework = outer / "framework"
    leaf = framework / "scripts"
    leaf.mkdir(parents=True)
    (outer / ".git").mkdir()
    (framework / ".git").write_text("gitdir: ../.git/modules/framework\n", encoding="utf-8")
    (outer / "params.yaml").write_text("data:\n  seed: 99\n", encoding="utf-8")
    (framework / "params.yaml").write_text("data:\n  seed: 1\n", encoding="utf-8")

    monkeypatch.chdir(leaf)
    assert load_params()["data"]["seed"] == 99
    assert str(framework) in caplog.text

    # A standalone submodule (parent has no markers) keeps its own root.
    (outer / "params.yaml").unlink()
    assert find_project_root(leaf) == framework.resolve()


def test_linked_worktree_with_params_is_not_treated_as_submodule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DCMW_PROJECT_ROOT", raising=False)

    outer = tmp_path / "repo"
    worktree = outer / "wt"
    worktree.mkdir(parents=True)
    (outer / "params.yaml").write_text("{}\n", encoding="utf-8")
    (worktree / "params.yaml").write_text("{}\n", encoding="utf-8")
    (worktree / ".git").write_text("gitdir: ../.git/worktrees/wt\n", encoding="utf-8")

    assert find_project_root(worktree) == worktree.resolve()


def test_worktree_with_absolute_gitdir_under_a_modules_folder_is_not_a_submodule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DCMW_PROJECT_ROOT", raising=False)
    repo = tmp_path / "modules" / "repo"
    worktree = repo / "wt"
    worktree.mkdir(parents=True)
    (repo / ".git").mkdir()
    (repo / "params.yaml").write_text("{}\n", encoding="utf-8")
    (worktree / "params.yaml").write_text("{}\n", encoding="utf-8")
    (worktree / ".git").write_text(f"gitdir: {repo}/.git/worktrees/wt\n", encoding="utf-8")

    assert find_project_root(worktree) == worktree.resolve()


def test_submodule_does_not_jump_above_its_host_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DCMW_PROJECT_ROOT", raising=False)
    far = tmp_path / "far"
    framework = far / "host" / "framework"
    framework.mkdir(parents=True)
    (far / "dvc.yaml").write_text("stages: {}\n", encoding="utf-8")
    (far / "host" / ".git").mkdir()
    (framework / ".git").write_text("gitdir: ../.git/modules/framework\n", encoding="utf-8")
    (framework / "params.yaml").write_text("{}\n", encoding="utf-8")

    assert find_project_root(framework) == framework.resolve()


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_real_git_submodule_resolves_parent_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DCMW_PROJECT_ROOT", raising=False)

    def git(cwd: Path, *args: str) -> None:
        base = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "protocol.file.allow=always"]
        subprocess.run([*base, *args], cwd=cwd, check=True, capture_output=True)

    lib, parent = tmp_path / "lib", tmp_path / "parent"
    for repo in (lib, parent):
        repo.mkdir()
        git(repo, "init", "-q")
        (repo / "params.yaml").write_text("{}\n", encoding="utf-8")
        git(repo, "add", ".")
        git(repo, "commit", "-qm", "init")
    git(parent, "submodule", "add", "-q", str(lib), "framework")

    assert find_project_root(parent / "framework") == parent.resolve()
