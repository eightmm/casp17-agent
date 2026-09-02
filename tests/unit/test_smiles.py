"""Unit tests for SMILES canonicalization and 3D embedding."""

from __future__ import annotations

from pathlib import Path

import pytest

from casp17.io import smiles as sm


def test_canonicalize_returns_descriptors() -> None:
    canon = sm.canonicalize("OCC")  # ethanol, written backwards
    assert canon.canonical == "CCO"
    assert canon.n_heavy == 3
    assert canon.formula == "C2H6O"
    assert len(canon.inchikey) == 27  # standard InChIKey length with separators


def test_canonicalize_rejects_garbage() -> None:
    with pytest.raises(ValueError):
        sm.canonicalize("not a smiles ###")


def test_split_components_single() -> None:
    assert sm.split_components("CCO") == ["CCO"]


def test_split_components_multi() -> None:
    parts = sm.split_components("CCO.[Na+]")
    assert "CCO" in parts
    assert "[Na+]" in parts
    assert len(parts) == 2


def test_embed_3d_produces_conformers() -> None:
    mol = sm.embed_3d("CCO", n_conformers=3, seed=42)
    assert mol.GetNumConformers() >= 1
    assert mol.GetNumConformers() <= 3
    # Heavy + hydrogens; ethanol has 9 atoms total after AddHs.
    assert mol.GetNumAtoms() == 9


def test_embed_3d_handles_aspirin() -> None:
    mol = sm.embed_3d("CC(=O)Oc1ccccc1C(=O)O", n_conformers=2, seed=42)
    assert mol.GetNumConformers() >= 1


def test_embed_3d_rejects_garbage() -> None:
    with pytest.raises(ValueError):
        sm.embed_3d("not a smiles", n_conformers=1, seed=42)


def test_write_sdf_roundtrip(tmp_path: Path) -> None:
    mol = sm.embed_3d("CCO", n_conformers=2, seed=42)
    out = tmp_path / "ethanol.sdf"
    sm.write_sdf(mol, out, name="ETH")
    body = out.read_text(encoding="utf-8")
    assert "ETH" in body
    assert body.count("M  END") == mol.GetNumConformers()
