"""Tests for receptor superposition (cross-source consensus prep)."""

from __future__ import annotations

import math
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem

from casp17.score.superpose import (
    RigidTransform,
    superpose_receptors,
    superpose_receptors_pocket,
    transform_mol,
    transform_pdb_block,
)


def _identity() -> RigidTransform:
    return RigidTransform(
        rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        translation=(2.0, -1.0, 3.0),
        rmsd=0.0,
        n_atoms=10,
    )


def test_apply_translates_by_vector() -> None:
    t = _identity()
    out = t.apply((1.0, 1.0, 1.0))
    assert out == (3.0, 0.0, 4.0)


def test_apply_rotation_then_translation() -> None:
    # 90 deg rotation about z: (1,0,0) -> (0,1,0); then translate (2,-1,3).
    t = RigidTransform(
        rotation=((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        translation=(2.0, -1.0, 3.0),
        rmsd=0.0,
        n_atoms=4,
    )
    out = t.apply((1.0, 0.0, 0.0))
    assert math.isclose(out[0], 2.0)
    assert math.isclose(out[1], 0.0)
    assert math.isclose(out[2], 3.0)


def test_transform_mol_preserves_atom_count() -> None:
    mol = Chem.MolFromSmiles("CCO")
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, randomSeed=0xC457)  # type: ignore[no-untyped-call]
    moved = transform_mol(mol, _identity())
    assert moved.GetNumAtoms() == mol.GetNumAtoms()
    # Translation invariant: heavy atom centroid offset must equal (2, -1, 3).
    orig_conf = mol.GetConformer(0)
    moved_conf = moved.GetConformer(0)
    o = orig_conf.GetAtomPosition(0)
    n = moved_conf.GetAtomPosition(0)
    assert math.isclose(n.x - o.x, 2.0)
    assert math.isclose(n.y - o.y, -1.0)
    assert math.isclose(n.z - o.z, 3.0)


def test_transform_pdb_block_shifts_coords() -> None:
    block = (
        "ATOM      1  N   ALA A   2       1.000   2.000   3.000  1.00 50.00           N\n"
        "ATOM      2  CA  ALA A   2       4.000   5.000   6.000  1.00 50.00           C\n"
        "TER\n"
    )
    out = transform_pdb_block(block, _identity())
    line1 = out.splitlines()[0]
    # X column moved 1->3, Y column 2->1, Z column 3->6
    assert "   3.000   1.000   6.000" in line1


# ---------- Pocket-local Kabsch ----------


_AMINO_TLC = ["ALA", "GLY", "VAL", "LEU", "ILE", "SER", "THR", "ASN", "GLN", "PHE"]


def _write_ca_pdb(path: Path, residues: list[tuple[float, float, float]]) -> None:
    """Write a minimal CA-only protein PDB. Residues use a fixed TLC sequence
    so longest-common-substring matching pairs them up identically."""
    lines = []
    for i, ((x, y, z), tlc) in enumerate(zip(residues, _AMINO_TLC, strict=False), start=1):
        lines.append(
            f"ATOM  {i:5d}  CA  {tlc:>3} A{i:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 50.00           C"
        )
    lines.append("TER")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_superpose_receptors_pocket_falls_back_when_too_few_pocket_residues(
    tmp_path: Path,
) -> None:
    src = tmp_path / "src.pdb"
    dst = tmp_path / "dst.pdb"
    coords = [(float(i), 0.0, 0.0) for i in range(10)]
    _write_ca_pdb(src, coords)
    # Translate dst by (5, 0, 0) so pocket-local is the same as global Kabsch.
    _write_ca_pdb(dst, [(x + 5.0, y, z) for x, y, z in coords])

    # Centroid (1000, 0, 0) is far from any residue → no pocket residues → fallback.
    transform = superpose_receptors_pocket(
        src, dst, pocket_centroid_dst=(1000.0, 0.0, 0.0), pocket_radius_a=2.0
    )
    expected = superpose_receptors(src, dst)
    assert math.isclose(transform.translation[0], expected.translation[0], abs_tol=1e-6)


def test_superpose_receptors_pocket_uses_local_residues(tmp_path: Path) -> None:
    src = tmp_path / "src.pdb"
    dst = tmp_path / "dst.pdb"
    coords = [(float(i), 0.0, 0.0) for i in range(10)]
    _write_ca_pdb(src, coords)
    _write_ca_pdb(dst, [(x + 5.0, y, z) for x, y, z in coords])

    # Centroid sits next to dst residues 5..7 (after the +5 shift, src residues
    # 0..2 map there) → pocket-local Kabsch picks the same translation.
    transform = superpose_receptors_pocket(
        src, dst, pocket_centroid_dst=(6.0, 0.0, 0.0), pocket_radius_a=3.0
    )
    assert math.isclose(transform.translation[0], 5.0, abs_tol=1e-6)
    assert transform.n_atoms < len(coords)  # only the local subset
