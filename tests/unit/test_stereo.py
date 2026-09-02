"""Ligand stereochemistry gate."""

from __future__ import annotations

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from casp17.score.stereo import (
    GRAPH_MISMATCH,
    MATCH,
    STEREO_MISMATCH,
    UNREADABLE,
    check_pose,
    check_poses,
    reference_mol,
    rejected_pose_ids,
    summarize,
)

# A single stereocentre, both hands, plus the cyclopropane diastereomer pair
# that CASP target T2414v1's ligand actually carries.
R_SMILES = "C[C@H](N)C(=O)O"
S_SMILES = "C[C@@H](N)C(=O)O"
CYCLOPROPANE = "Cc1ccc(-c2noc([C@@H]3C[C@H]3F)n2)cc1N"
CYCLOPROPANE_ENANTIOMER = "Cc1ccc(-c2noc([C@H]3C[C@@H]3F)n2)cc1N"


def _embed(smiles: str) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=0xC0FFEE) == 0
    return mol


def test_same_hand_matches() -> None:
    verdict = check_pose("p1", _embed(R_SMILES), reference_mol(R_SMILES))
    assert verdict.status == MATCH
    assert verdict.is_match


def test_inverted_stereocentre_is_rejected() -> None:
    verdict = check_pose("p1", _embed(S_SMILES), reference_mol(R_SMILES))
    assert verdict.status == STEREO_MISMATCH
    assert not verdict.is_match


def test_diastereomer_pair_is_rejected() -> None:
    verdict = check_pose("p1", _embed(CYCLOPROPANE_ENANTIOMER), reference_mol(CYCLOPROPANE))
    assert verdict.status == STEREO_MISMATCH


def test_different_graph_is_not_a_stereo_drop() -> None:
    verdict = check_pose("p1", _embed("CCO"), reference_mol(R_SMILES))
    assert verdict.status == GRAPH_MISMATCH
    assert rejected_pose_ids([verdict]) == set()


def test_unspecified_reference_centre_accepts_both_hands() -> None:
    racemic = reference_mol("CC(N)C(=O)O")
    assert check_pose("r", _embed(R_SMILES), racemic).status == MATCH
    assert check_pose("s", _embed(S_SMILES), racemic).status == MATCH


def test_unspecified_double_bond_accepts_either_geometry() -> None:
    # The published L01 guanidine leaves its C=N geometry open. RDKit records
    # that as STEREONONE rather than STEREOANY, so a gate that only looks for
    # STEREOANY drops whichever geometry the cofolder happens to produce.
    guanidine = reference_mol("NC(=Nc1ccccc1)N1CCCCC1")
    for tag in ("N/C(=N\\c1ccccc1)N1CCCCC1", "N/C(=N/c1ccccc1)N1CCCCC1"):
        assert check_pose(tag, _embed(tag), guanidine).status == MATCH


def test_specified_double_bond_geometry_is_still_enforced() -> None:
    assert check_pose("e", _embed("C/C=C/C"), reference_mol("C/C=C/C")).status == MATCH
    assert check_pose("z", _embed("C/C=C\\C"), reference_mol("C/C=C/C")).status == (
        STEREO_MISMATCH
    )


def test_pose_without_conformer_is_unreadable() -> None:
    flat = Chem.MolFromSmiles(R_SMILES)
    assert check_pose("p1", flat, reference_mol(R_SMILES)).status == UNREADABLE
    assert check_pose("p2", None, reference_mol(R_SMILES)).status == UNREADABLE


def test_summarize_counts_and_lists_dropped() -> None:
    verdicts = check_poses(
        [("good", _embed(R_SMILES)), ("bad", _embed(S_SMILES)), ("other", _embed("CCO"))],
        R_SMILES,
    )
    summary = summarize(verdicts)
    assert summary["n_checked"] == 3
    assert summary["n_match"] == 1
    assert summary["n_stereo_mismatch"] == 1
    assert summary["n_graph_mismatch"] == 1
    assert summary["dropped_pose_ids"] == ["bad"]


def test_unparseable_reference_raises() -> None:
    with pytest.raises(ValueError):
        reference_mol("not-a-smiles")
