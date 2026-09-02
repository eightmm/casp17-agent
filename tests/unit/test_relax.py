"""Tests for the OpenMM relax wrapper passthrough behaviour.

When OpenMM is not installed (the master node case), the helper must copy
inputs through unchanged and report ``minimized=False``. This test only
exercises the passthrough — the real OpenMM run is GPU-side.
"""

from __future__ import annotations

from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem

from casp17.score.relax import _openmm_available, relax_complex


def _embed(smiles: str, path: Path) -> None:
    mol = Chem.MolFromSmiles(smiles)
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, randomSeed=0xC457)  # type: ignore[no-untyped-call]
    writer = Chem.SDWriter(str(path))
    writer.write(mol)
    writer.close()


def test_relax_passthrough_when_openmm_missing(tmp_path: Path) -> None:
    receptor = tmp_path / "rec.pdb"
    receptor.write_text(
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 50.00           N\n"
        "ATOM      2  CA  ALA A   1       1.500   0.000   0.000  1.00 50.00           C\n"
        "TER\n",
        encoding="utf-8",
    )
    ligand = tmp_path / "lig.sdf"
    _embed("CCO", ligand)

    if _openmm_available():
        # When OpenMM is present, the passthrough path is not exercised; just
        # verify the function returns and emits both files.
        result = relax_complex(
            receptor_pdb=receptor, ligand_sdf=ligand, out_dir=tmp_path / "out", max_iterations=10
        )
        assert result.receptor_pdb.is_file()
        assert result.ligand_sdf.is_file()
        return

    result = relax_complex(
        receptor_pdb=receptor, ligand_sdf=ligand, out_dir=tmp_path / "out"
    )
    assert result.minimized is False
    assert result.note == "openmm-not-installed"
    assert result.receptor_pdb.is_file()
    assert result.ligand_sdf.is_file()
    # Receptor content is byte-identical when passthrough triggers.
    assert result.receptor_pdb.read_text(encoding="utf-8") == receptor.read_text(encoding="utf-8")
