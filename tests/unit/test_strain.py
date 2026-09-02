"""Tests for casp17.score.strain."""

from __future__ import annotations

from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

from casp17.score.strain import compute_strain


def _write_relaxed_sdf(path: Path) -> None:
    mol = Chem.MolFromSmiles("CCCCO")
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, randomSeed=42)
    AllChem.MMFFOptimizeMolecule(mol)
    writer = Chem.SDWriter(str(path))
    writer.write(mol)
    writer.close()


def _write_strained_sdf(path: Path) -> None:
    """Write the same molecule but with one atom shifted far off-bond."""
    mol = Chem.MolFromSmiles("CCCCO")
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, randomSeed=42)
    AllChem.MMFFOptimizeMolecule(mol)
    conf = mol.GetConformer(0)
    pos = conf.GetAtomPosition(0)
    conf.SetAtomPosition(0, Point3D(pos.x + 0.7, pos.y, pos.z))
    writer = Chem.SDWriter(str(path))
    writer.write(mol)
    writer.close()


def test_compute_strain_relaxed_mol_is_low_strain(tmp_path: Path) -> None:
    sdf = tmp_path / "relaxed.sdf"
    _write_relaxed_sdf(sdf)
    res = compute_strain(sdf)
    assert res.delta_e_kcal is not None
    assert res.delta_e_kcal < 1.0  # nearly identical to the relaxed reference
    assert res.quality > 0.85


def test_compute_strain_distorted_mol_is_high_strain(tmp_path: Path) -> None:
    sdf = tmp_path / "strained.sdf"
    _write_strained_sdf(sdf)
    res = compute_strain(sdf)
    assert res.delta_e_kcal is not None
    assert res.delta_e_kcal > 5.0
    assert res.quality < 0.7


def test_compute_strain_handles_missing_file(tmp_path: Path) -> None:
    res = compute_strain(tmp_path / "missing.sdf", pose_id="ghost")
    assert res.quality == 1.0
    assert res.delta_e_kcal is None
