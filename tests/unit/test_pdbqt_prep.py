"""Smoke tests for the PDBQT prep helpers — exercise the obabel path when
Meeko isn't installed so the wrapper at least runs end-to-end."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from casp17.dock.pdbqt import _meeko_available, _obabel_path

_RECEPTOR_PDB = """\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 50.00           N
ATOM      2  CA  ALA A   1       1.500   0.000   0.000  1.00 50.00           C
ATOM      3  C   ALA A   1       2.300   1.200   0.000  1.00 50.00           C
ATOM      4  O   ALA A   1       3.200   1.200   0.700  1.00 50.00           O
ATOM      5  CB  ALA A   1       2.000  -1.300   0.000  1.00 50.00           C
TER
"""


@pytest.mark.skipif(
    not _meeko_available() and _obabel_path() is None,
    reason="needs Meeko or obabel for PDBQT prep",
)
def test_receptor_to_pdbqt_runs(tmp_path: Path) -> None:
    from casp17.dock.pdbqt import receptor_to_pdbqt

    receptor = tmp_path / "receptor.pdb"
    receptor.write_text(_RECEPTOR_PDB, encoding="utf-8")
    out = receptor_to_pdbqt(receptor, tmp_path / "out.pdbqt")
    assert out.is_file()
    text = out.read_text(encoding="utf-8")
    assert "ATOM" in text or "HETATM" in text


def test_pdbqt_module_importable() -> None:
    """At minimum the module imports without optional deps."""
    from casp17.dock import pdbqt

    assert hasattr(pdbqt, "receptor_to_pdbqt")
    assert hasattr(pdbqt, "ligand_to_pdbqt")
    assert hasattr(pdbqt, "pdbqt_to_sdf")
    _ = shutil  # keep import for parity
