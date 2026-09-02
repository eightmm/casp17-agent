"""Tests for casp17.score.metal_sentinel."""

from __future__ import annotations

from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

from casp17.score.metal_sentinel import (
    MetalSite,
    detect_metal_sites,
    measure_proximity,
)


def _pdb_line(record: str, serial: int, name: str, resname: str, chain: str, resi: int,
              x: float, y: float, z: float, element: str) -> str:
    """Build a PDB ATOM/HETATM line with strict column alignment (1-indexed cols)."""
    line = list(" " * 80)
    line[0:6] = list(f"{record:<6}")
    line[6:11] = list(f"{serial:>5}")
    # Atom name: cols 13-16 (0-idx 12-16). Two-letter elements left-aligned.
    line[12:16] = list(f"{name:<4}")
    line[17:20] = list(f"{resname:<3}")
    line[21:22] = [chain]
    line[22:26] = list(f"{resi:>4}")
    line[30:38] = list(f"{x:>8.3f}")
    line[38:46] = list(f"{y:>8.3f}")
    line[46:54] = list(f"{z:>8.3f}")
    line[54:60] = list("  1.00")
    line[60:66] = list(" 50.00")
    line[76:78] = list(f"{element:>2}")
    return "".join(line).rstrip()


def _write_metal_pdb(path: Path, metal_xyz: tuple[float, float, float]) -> None:
    """Minimal PDB with one ALA residue and one ZN HETATM."""
    x, y, z = metal_xyz
    lines = [
        _pdb_line("ATOM", 1, "CA", "ALA", "A", 1, 10.0, 10.0, 10.0, "C"),
        _pdb_line("HETATM", 2, "ZN", "ZN", "A", 2, x, y, z, "ZN"),
        "TER",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_ligand_at(path: Path, centroid: tuple[float, float, float]) -> None:
    mol = Chem.MolFromSmiles("CCO")
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, randomSeed=0xC457)
    AllChem.MMFFOptimizeMolecule(mol)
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
    tx, ty, tz = centroid
    for idx in range(mol.GetNumAtoms()):
        pos = conf.GetAtomPosition(idx)
        conf.SetAtomPosition(idx, Point3D(pos.x - cx + tx, pos.y - cy + ty, pos.z - cz + tz))
    writer = Chem.SDWriter(str(path))
    writer.write(mol)
    writer.close()


def test_detect_metal_sites_picks_zinc(tmp_path: Path) -> None:
    pdb = tmp_path / "rec.pdb"
    _write_metal_pdb(pdb, metal_xyz=(5.0, 5.0, 5.0))
    sites = detect_metal_sites(pdb)
    assert len(sites) == 1
    assert sites[0].element == "ZN"
    assert sites[0].x == 5.0


def test_detect_metal_sites_returns_empty_on_no_metal(tmp_path: Path) -> None:
    pdb = tmp_path / "rec.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 50.00           C\nTER\n",
        encoding="utf-8",
    )
    assert detect_metal_sites(pdb) == []


def test_measure_proximity_inside_first_shell(tmp_path: Path) -> None:
    sdf = tmp_path / "lig.sdf"
    _write_ligand_at(sdf, centroid=(0.0, 0.0, 0.0))
    site = MetalSite(chain="A", resi=2, element="ZN", x=1.5, y=0.0, z=0.0)
    report = measure_proximity("p1", sdf, [site])
    assert report.inside_first_shell is True
    assert report.quality == 0.4


def test_measure_proximity_outside_radius(tmp_path: Path) -> None:
    sdf = tmp_path / "lig.sdf"
    _write_ligand_at(sdf, centroid=(0.0, 0.0, 0.0))
    site = MetalSite(chain="A", resi=2, element="ZN", x=20.0, y=0.0, z=0.0)
    report = measure_proximity("p1", sdf, [site])
    assert report.inside_first_shell is False
    assert report.quality == 1.0


def test_measure_proximity_no_metal_sites_returns_neutral_quality(tmp_path: Path) -> None:
    sdf = tmp_path / "lig.sdf"
    _write_ligand_at(sdf, centroid=(0.0, 0.0, 0.0))
    report = measure_proximity("p1", sdf, [])
    assert report.quality == 1.0
    assert report.nearest_metal is None
