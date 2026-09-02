"""Test the analytical Vina box-size auto-tuner."""

from __future__ import annotations

from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem

from casp17.dock.lane_c import _box_edge_for_ligand


def _embed_to_sdf(smiles: str, path: Path) -> None:
    mol = Chem.MolFromSmiles(smiles)
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, randomSeed=0xC457)  # type: ignore[no-untyped-call]
    writer = Chem.SDWriter(str(path))
    writer.write(mol)
    writer.close()


def test_box_edge_clamps_to_min(tmp_path: Path) -> None:
    sdf = tmp_path / "tiny.sdf"
    _embed_to_sdf("C", sdf)  # methane: tiny span
    edge = _box_edge_for_ligand(sdf, min_edge=16.0, max_edge=32.0)
    assert edge == 16.0


def test_box_edge_clamps_to_max(tmp_path: Path) -> None:
    sdf = tmp_path / "huge.sdf"
    # Force a large bbox by writing a ligand with widely spaced atoms.
    sdf.write_text(
        "huge\n"
        "  -OEChem-\n\n"
        "  4  3  0  0  0  0  0  0  0  0999 V2000\n"
        "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "   30.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "   30.0000   30.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "   30.0000   30.0000   30.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "  1  2  1  0  0  0  0\n"
        "  2  3  1  0  0  0  0\n"
        "  3  4  1  0  0  0  0\n"
        "M  END\n$$$$\n",
        encoding="utf-8",
    )
    edge = _box_edge_for_ligand(sdf, min_edge=16.0, max_edge=24.0)
    assert edge == 24.0


def test_box_edge_typical_drug(tmp_path: Path) -> None:
    sdf = tmp_path / "aspirin.sdf"
    _embed_to_sdf("CC(=O)Oc1ccccc1C(=O)O", sdf)
    edge = _box_edge_for_ligand(sdf, min_edge=10.0, max_edge=40.0, buffer_a=6.0)
    # Aspirin span is ~9 A; with 12 A buffer we should land in low-20s.
    assert 16.0 <= edge <= 28.0
