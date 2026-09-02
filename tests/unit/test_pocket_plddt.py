"""Tests for casp17.score.pocket_plddt."""

from __future__ import annotations

from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem

from casp17.score.pocket_plddt import compute_pocket_plddt


def _write_synthetic_receptor(path: Path, plddt_inside: float, plddt_outside: float) -> None:
    """Write a fake receptor: 3 CA atoms at (0,0,0), (10,0,0), (20,0,0).

    The first residue sits at the ligand centroid (B-factor=plddt_inside),
    the others are 10/20 Å away (B-factor=plddt_outside).
    """
    lines = []
    coords = [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (20.0, 0.0, 0.0)]
    bfactors = [plddt_inside, plddt_outside, plddt_outside]
    for i, ((x, y, z), b) in enumerate(zip(coords, bfactors, strict=True), start=1):
        lines.append(
            f"ATOM  {i:5d}  CA  ALA A{i:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00{b:6.2f}           C"
        )
    lines.append("TER")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_synthetic_ligand(path: Path) -> None:
    mol = Chem.MolFromSmiles("CCO")
    AllChem.EmbedMolecule(mol, randomSeed=42)
    AllChem.MMFFOptimizeMolecule(mol)
    # Translate so heavy-atom centroid is at (0, 0, 0).
    conf = mol.GetConformer(0)
    cx = cy = cz = 0.0
    n = 0
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        pos = conf.GetAtomPosition(atom.GetIdx())
        cx += pos.x
        cy += pos.y
        cz += pos.z
        n += 1
    cx /= n
    cy /= n
    cz /= n
    from rdkit.Geometry import Point3D

    for idx in range(mol.GetNumAtoms()):
        pos = conf.GetAtomPosition(idx)
        conf.SetAtomPosition(idx, Point3D(pos.x - cx, pos.y - cy, pos.z - cz))
    writer = Chem.SDWriter(str(path))
    writer.write(mol)
    writer.close()


def test_compute_pocket_plddt_picks_pocket_residue(tmp_path: Path) -> None:
    receptor = tmp_path / "receptor.pdb"
    ligand = tmp_path / "ligand.sdf"
    _write_synthetic_receptor(receptor, plddt_inside=85.0, plddt_outside=40.0)
    _write_synthetic_ligand(ligand)

    result = compute_pocket_plddt(receptor, ligand, radius_a=5.0)

    assert result is not None
    assert result.n_residues == 1
    assert result.mean_plddt == 0.85


def test_compute_pocket_plddt_returns_none_when_no_residue_in_radius(tmp_path: Path) -> None:
    receptor = tmp_path / "receptor.pdb"
    ligand = tmp_path / "ligand.sdf"
    _write_synthetic_receptor(receptor, plddt_inside=85.0, plddt_outside=40.0)
    _write_synthetic_ligand(ligand)

    result = compute_pocket_plddt(receptor, ligand, radius_a=0.5)
    assert result is None


def test_compute_pocket_plddt_handles_missing_files(tmp_path: Path) -> None:
    assert compute_pocket_plddt(tmp_path / "nope.pdb", tmp_path / "nope.sdf") is None
