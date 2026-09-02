"""Unit tests for Lane B template alignment."""

from __future__ import annotations

from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from casp17.dock.template_align import align_to_template, write_aligned_sdf


def _embed_3d(smiles: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    mol = Chem.AddHs(mol)
    cid = AllChem.EmbedMolecule(mol, randomSeed=1)  # type: ignore[no-untyped-call]
    assert cid >= 0
    return mol


def _identity_mapping(n: int) -> tuple[list[int], list[int]]:
    return list(range(n)), list(range(n))


def _heavy_atom_indices(mol: Chem.Mol) -> list[int]:
    return [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() != 1]


def test_align_to_template_anchor_rmsd_is_small() -> None:
    template = _embed_3d("CC(=O)Oc1ccccc1C(=O)O")  # aspirin
    heavy = _heavy_atom_indices(template)
    mcs = (heavy.copy(), heavy.copy())  # full overlap on heavy atoms

    res = align_to_template(template, "CC(=O)Oc1ccccc1C(=O)O", mcs, minimize=False)
    assert res.aligned_mol.GetNumConformers() == 1
    assert res.rmsd_anchor < 0.1  # constrained embedding pins anchors exactly


def test_align_to_template_partial_mcs() -> None:
    """Salicylic acid's heavy atoms map onto a subset of aspirin atoms."""
    template = _embed_3d("CC(=O)Oc1ccccc1C(=O)O")  # aspirin
    # Map only the salicylic core (drop the acetyl group: indices 0,1,2 in heavy
    # ordering are CH3, C=O, =O which are the acetyl head). Take the rest.
    heavy = _heavy_atom_indices(template)
    core_template = heavy[3:]  # the phenol+carboxylic ring system
    core_query = list(range(len(core_template)))  # salicylic acid atom order

    res = align_to_template(template, "OC(=O)c1ccccc1O", (core_query, core_template))
    assert res.aligned_mol.GetNumConformers() == 1
    assert res.rmsd_anchor < 0.5


def test_align_to_template_drops_hydrogen_anchors() -> None:
    template = _embed_3d("CCO")
    # Build a mapping that includes a hydrogen index — must be silently dropped.
    h_idx = next(a.GetIdx() for a in template.GetAtoms() if a.GetAtomicNum() == 1)
    heavy_t = _heavy_atom_indices(template)
    heavy_q = [0, 1, 2]
    mcs = ([*heavy_q, 3], [*heavy_t, h_idx])
    res = align_to_template(template, "CCO", mcs, minimize=False)
    assert res.aligned_mol.GetNumConformers() == 1


def test_align_to_template_rejects_unparseable_smiles() -> None:
    template = _embed_3d("CCO")
    with pytest.raises(ValueError, match="unparseable query SMILES"):
        align_to_template(template, "not a smiles", _identity_mapping(3))


def test_align_to_template_rejects_2d_template() -> None:
    flat = Chem.MolFromSmiles("CCO")
    assert flat is not None
    with pytest.raises(ValueError, match="no 3D conformer"):
        align_to_template(flat, "CCO", _identity_mapping(3))


def test_align_to_template_rejects_mismatched_mapping() -> None:
    template = _embed_3d("CCO")
    with pytest.raises(ValueError, match="length mismatch"):
        align_to_template(template, "CCO", ([0, 1], [0]))


def test_write_aligned_sdf_round_trip(tmp_path: Path) -> None:
    template = _embed_3d("CCO")
    heavy = _heavy_atom_indices(template)
    res = align_to_template(template, "CCO", (heavy.copy(), heavy.copy()), minimize=False)
    out = tmp_path / "aligned.sdf"
    write_aligned_sdf(res, out, name="ETH")

    body = out.read_text(encoding="utf-8")
    assert body.startswith("ETH")
    assert "M  END" in body
    assert "anchor_rmsd" in body
