"""Unit tests for Morgan fingerprint utilities."""

from __future__ import annotations

import pytest

from casp17.search.fingerprint import (
    DEFAULT_BITS,
    FpParams,
    fp_from_bytes,
    fp_from_smiles,
    fp_to_bytes,
    tanimoto,
    tanimoto_bulk,
)


def test_self_tanimoto_is_one() -> None:
    fp = fp_from_smiles("CCO")
    assert tanimoto(fp, fp) == pytest.approx(1.0)


def test_distinct_molecules_have_lower_tanimoto() -> None:
    fp_a = fp_from_smiles("CCO")  # ethanol
    fp_b = fp_from_smiles("c1ccncc1")  # pyridine
    sim = tanimoto(fp_a, fp_b)
    assert sim < 0.3


def test_byte_roundtrip_preserves_fingerprint() -> None:
    fp = fp_from_smiles("CC(=O)Oc1ccccc1C(=O)O")  # aspirin
    blob = fp_to_bytes(fp)
    restored = fp_from_bytes(blob)
    assert tanimoto(fp, restored) == pytest.approx(1.0)
    assert len(blob) == DEFAULT_BITS // 8


def test_tanimoto_bulk_shape_and_self_match() -> None:
    fps = [fp_from_smiles(s) for s in ("CCO", "CCC", "c1ccccc1", "CC(=O)O")]
    sims = tanimoto_bulk(fps[0], fps)
    assert sims.shape == (4,)
    assert sims[0] == pytest.approx(1.0)
    assert (sims >= 0).all() and (sims <= 1).all()


def test_fp_params_rejects_non_byte_alignment() -> None:
    with pytest.raises(ValueError, match="multiple of 8"):
        FpParams(radius=2, n_bits=2050)


def test_fp_from_smiles_rejects_garbage() -> None:
    with pytest.raises(ValueError):
        fp_from_smiles("not a smiles ###")
