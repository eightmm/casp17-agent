"""Tests for the PLIP fingerprint helpers (count math + Jaccard overlap)."""

from __future__ import annotations

from casp17.score.plip import (
    InteractionFingerprint,
    overlap_score,
)


def test_total_counts_sum() -> None:
    fp = InteractionFingerprint(
        h_bonds=2,
        salt_bridges=1,
        pi_stacks=1,
        pi_cation=0,
        halogen_bonds=1,
        hydrophobic=3,
        metal=0,
    )
    assert fp.total == 8


def test_overlap_identical_returns_one() -> None:
    fp = InteractionFingerprint(
        h_bonds=3, hydrophobic=2, residues=("ALA10", "GLY12")
    )
    assert overlap_score(fp, fp) == 1.0


def test_overlap_disjoint_residues_below_half() -> None:
    a = InteractionFingerprint(h_bonds=2, residues=("ALA10", "VAL11"))
    b = InteractionFingerprint(h_bonds=2, residues=("PHE30", "TYR31"))
    score = overlap_score(a, b)
    # Same interaction profile, no residue overlap -> 0.5 + 0.0 = 0.5
    assert 0.45 <= score <= 0.55


def test_overlap_handles_empty_template() -> None:
    fp = InteractionFingerprint()
    assert overlap_score(fp, fp) == 1.0
