"""Tests for casp17.submit.method_lines."""

from __future__ import annotations

import json
from pathlib import Path

from casp17.submit.method_lines import derive_method_lines


def _write_manifest(path: Path, body: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=2), encoding="utf-8")
    return path


def test_derive_returns_version_when_manifest_missing(tmp_path: Path) -> None:
    out = derive_method_lines(tmp_path / "nope.json")
    assert out
    assert out[0].startswith("CASP17_own v")


def test_derive_includes_preset(tmp_path: Path) -> None:
    out = derive_method_lines(tmp_path / "missing.json", preset="quality")
    assert out[0].endswith("preset=quality")


def test_derive_describes_cofolders(tmp_path: Path) -> None:
    manifest = _write_manifest(
        tmp_path / "m.json",
        {
            "stages": {
                "fold.boltz2": {"n_samples": 5},
                "fold.chai1": {"n_samples": 3},
                "fold.protenix": {"n_samples": 4},
            }
        },
    )
    out = derive_method_lines(manifest)
    cofold_line = next((line for line in out if line.startswith("Cofolding:")), None)
    assert cofold_line is not None
    assert "Boltz-2(5)" in cofold_line
    assert "Chai-1(3)" in cofold_line
    assert "Protenix(4)" in cofold_line


def test_derive_describes_lanes(tmp_path: Path) -> None:
    manifest = _write_manifest(
        tmp_path / "m.json",
        {
            "stages": {
                "dock.template_align": {"n_poses": 8},
                "dock.vina": {"n_poses": 12},
                "dock.reactive": {"n_poses": 4},
            }
        },
    )
    out = derive_method_lines(manifest)
    docking_line = next((line for line in out if line.startswith("Docking:")), None)
    assert docking_line is not None
    assert "template-align(8)" in docking_line
    assert "Vina(12)" in docking_line
    assert "AutoDock-reactive(4)" in docking_line


def test_derive_includes_quarantine(tmp_path: Path) -> None:
    manifest = _write_manifest(
        tmp_path / "m.json",
        {
            "stages": {
                "search.quarantine": {
                    "cutoff": "2025-05-01",
                    "n_dropped": 3,
                    "n_backfilled": 17,
                }
            }
        },
    )
    out = derive_method_lines(manifest)
    quar = next((line for line in out if "Template-quarantine" in line), None)
    assert quar is not None
    assert "cutoff=2025-05-01" in quar
    assert "dropped=3" in quar
    assert "backfilled=17" in quar


def test_derive_handles_empty_manifest(tmp_path: Path) -> None:
    manifest = _write_manifest(tmp_path / "m.json", {})
    out = derive_method_lines(manifest)
    assert out  # at least the version line
    assert all(isinstance(line, str) for line in out)
