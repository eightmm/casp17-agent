"""Tests for manifest version stamp + git provenance."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from casp17.io.manifest import (
    env_snapshot,
    git_provenance,
    init_manifest,
)


def test_init_manifest_records_git_and_version(tmp_path: Path) -> None:
    target_yaml = tmp_path / "target.yaml"
    target_yaml.write_text("# stub\n", encoding="utf-8")
    path = init_manifest(
        tmp_path / "run", target_id="T1", preset="balanced", target_yaml=target_yaml
    )
    body = json.loads(path.read_text(encoding="utf-8"))
    assert body["schema_version"] == 2
    assert body["casp17_version"]
    assert "git" in body
    assert "sha" in body["git"]
    assert "dirty" in body["git"]


def test_git_provenance_outside_repo_is_graceful(tmp_path: Path) -> None:
    res = git_provenance(repo_root=tmp_path)
    assert res["sha"] == "unavailable"
    assert res["dirty"] == "false"


def test_git_provenance_inside_repo_returns_real_sha(tmp_path: Path) -> None:
    """Init a synthetic repo and verify git_provenance reads it."""
    subprocess.run(["git", "init", str(tmp_path)], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(tmp_path), "config", "user.email", "test@test"],
        check=True, capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(tmp_path), "config", "user.name", "test"],
        check=True, capture_output=True,
    )
    (tmp_path / "x.txt").write_text("a", encoding="utf-8")
    subprocess.run(
        ["git", "-C", str(tmp_path), "add", "x.txt"], check=True, capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(tmp_path), "commit", "-m", "init"],
        check=True, capture_output=True,
    )

    res = git_provenance(repo_root=tmp_path)
    assert len(res["sha"]) == 40
    assert res["dirty"] == "false"

    (tmp_path / "x.txt").write_text("b", encoding="utf-8")
    res2 = git_provenance(repo_root=tmp_path)
    assert res2["dirty"] == "true"


def test_env_snapshot_contains_core_versions() -> None:
    snap = env_snapshot()
    assert snap["python"]
    assert "rdkit" in snap
    assert "numpy" in snap
    assert "biopython" in snap
