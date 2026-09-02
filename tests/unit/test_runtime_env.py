"""Tests for the self-contained tool/data path resolver."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from casp17.runtime.env import (
    ToolNotFoundError,
    external_dir,
    find_bin,
    have_bin,
    repo_root,
    templates_dir,
    venv_python,
    weights_dir,
)


def test_repo_root_contains_pyproject() -> None:
    assert (repo_root() / "pyproject.toml").is_file()


def test_path_helpers_point_under_repo() -> None:
    root = repo_root()
    assert external_dir() == root / "external"
    assert templates_dir() == root / "data" / "templates"
    assert weights_dir("boltz") == root / "external" / "weights" / "boltz"
    assert venv_python("boltz") == root / "external" / ".venvs" / "boltz" / "bin" / "python"


def test_find_bin_missing_tool_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CASP17_NEVER_HEARD_OF_BIN", raising=False)
    with pytest.raises(ToolNotFoundError, match="never_heard_of"):
        find_bin("never_heard_of")
    assert have_bin("never_heard_of") is False


def test_find_bin_picks_external_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_external = tmp_path / "external"
    bin_dir = fake_external / "bin"
    bin_dir.mkdir(parents=True)
    fake_tool = bin_dir / "fake_mmseqs"
    fake_tool.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    fake_tool.chmod(fake_tool.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)

    monkeypatch.setattr("casp17.runtime.env.external_dir", lambda: fake_external)
    resolved = find_bin("fake_mmseqs")
    assert resolved.path == fake_tool.resolve()
    assert resolved.source == "external"


def test_env_override_takes_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    override = tmp_path / "override_tool"
    override.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    override.chmod(override.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)

    monkeypatch.setenv("CASP17_FAKE_TOOL_BIN", str(override))
    resolved = find_bin("fake_tool")
    assert resolved.path == override.resolve()
    assert resolved.source == "env"


def test_env_override_must_be_executable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bad = tmp_path / "not_executable"
    bad.write_text("hi", encoding="utf-8")
    monkeypatch.setenv("CASP17_BAD_TOOL_BIN", str(bad))
    with pytest.raises(ToolNotFoundError, match="not an executable"):
        find_bin("bad_tool")


def test_env_override_dash_normalized(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Tool name `auto-dock` resolves env var `CASP17_AUTO_DOCK_BIN`."""
    override = tmp_path / "auto-dock"
    override.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    override.chmod(override.stat().st_mode | 0o755)
    monkeypatch.setenv("CASP17_AUTO_DOCK_BIN", str(override))
    resolved = find_bin("auto-dock")
    assert resolved.path == override.resolve()


def test_external_dir_resolves_under_repo() -> None:
    # Our standard tree must exist (gitkeep'd) so wrappers don't crash early.
    for sub in (".gitkeep", "bin/.gitkeep", ".venvs/.gitkeep", "weights/.gitkeep"):
        path = external_dir() / sub
        assert path.exists(), f"missing skeleton: {path.relative_to(repo_root())}"
    _ = os.environ  # touch to keep import in scope
