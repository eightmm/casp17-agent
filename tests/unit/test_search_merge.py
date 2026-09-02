"""Unit tests for the search-merge layer."""

from __future__ import annotations

import json
from pathlib import Path

from casp17.search.ligand_anchor import LigandAnchorHit
from casp17.search.merge import MergedHit, MergeWeights, merge_hits, write_shortlist
from casp17.search.sequence import SequenceHit
from casp17.search.structure import StructureHit


def _seq_hit(pdb: str, chain: str, seq_id: float, e: float = 1e-10) -> SequenceHit:
    return SequenceHit(pdb, chain, f"{pdb}_{chain}", seq_id, e, 200, 400.0, 0.9, 0.9)


def _lig_hit(pdb: str, chain: str, mcs_ratio: float, ccd: str = "AIN") -> LigandAnchorHit:
    return LigandAnchorHit(
        pdb_id=pdb,
        chain_id=chain,
        bound_ccd=ccd,
        tanimoto=0.7,
        mcs_ratio=mcs_ratio,
        mcs_n_atoms=10,
        resolution=2.0,
        r_free=0.22,
        release_date="2020-01-01",
        mcs_atom_indices={"target_lig": [0, 1], "template_lig": [3, 4]},
    )


def test_merge_dedups_by_chain_and_marks_axes() -> None:
    seq = [_seq_hit("1ABC", "A", 0.40), _seq_hit("2DEF", "B", 0.55)]
    lig = [_lig_hit("1ABC", "A", 0.80), _lig_hit("3GHI", "X", 0.60, ccd="SAL")]
    merged = merge_hits(sequence_hits=seq, ligand_hits=lig)

    by_key = {h.key: h for h in merged}
    assert by_key[("1ABC", "A")].axes_passed == ["S", "L"]
    assert by_key[("2DEF", "B")].axes_passed == ["S"]
    assert by_key[("3GHI", "X")].axes_passed == ["L"]


def test_merge_consensus_boost_outranks_single_axis() -> None:
    # One 2-axis hit at moderate scores should beat a single-axis high score.
    weights = MergeWeights(w_s=0.30, w_f=0.30, w_l=0.30, consensus_lambda=0.10)
    seq = [_seq_hit("1ABC", "A", 0.50), _seq_hit("2DEF", "B", 0.95)]
    lig = [_lig_hit("1ABC", "A", 0.50)]
    merged = merge_hits(sequence_hits=seq, ligand_hits=lig, weights=weights)

    top = merged[0]
    assert top.key == ("1ABC", "A")
    assert top.hit_score > merged[1].hit_score


def test_merge_keeps_best_per_axis() -> None:
    """If two SequenceHits collide on the same chain, keep the lower e_value /
    higher seq_id values."""
    rows = [
        _seq_hit("1ABC", "A", 0.30, e=1e-3),
        _seq_hit("1ABC", "A", 0.80, e=1e-30),
    ]
    merged = merge_hits(sequence_hits=rows)
    [row] = merged
    assert row.seq_id == 0.80
    assert row.e_value == 1e-30


def _struct_hit(pdb: str, chain: str, lddt: float, tm: float = 0.7) -> StructureHit:
    return StructureHit(
        pdb_id=pdb,
        chain_id=chain,
        target_raw=f"{pdb.lower()}.cif_{chain}",
        aln_tm_score=tm,
        lddt=lddt,
        e_value=1e-20,
        bits=400,
        aln_len=180,
        q_len=200,
        t_len=200,
    )


def test_merge_returns_empty_on_no_hits() -> None:
    assert merge_hits() == []


def test_merge_three_axes_consensus() -> None:
    seq = [_seq_hit("1ABC", "A", 0.40)]
    struct = [_struct_hit("1ABC", "A", lddt=0.75, tm=0.85)]
    lig = [_lig_hit("1ABC", "A", 0.60)]
    merged = merge_hits(sequence_hits=seq, structure_hits=struct, ligand_hits=lig)
    [row] = merged
    assert sorted(row.axes_passed) == ["F", "L", "S"]
    assert row.struct_lddt == 0.75
    # Three-axis consensus beats any single-axis row in scoring.
    seq2 = [_seq_hit("9XYZ", "B", 0.99)]
    merged2 = merge_hits(sequence_hits=seq + seq2, structure_hits=struct, ligand_hits=lig)
    assert merged2[0].key == ("1ABC", "A")


def test_score_formula() -> None:
    weights = MergeWeights(w_s=0.30, w_f=0.30, w_l=0.40, consensus_lambda=0.10)
    seq = [_seq_hit("1ABC", "A", 0.50)]
    lig = [_lig_hit("1ABC", "A", 0.80)]
    [row] = merge_hits(sequence_hits=seq, ligand_hits=lig, weights=weights)
    expected = 0.30 * 0.50 + 0.30 * 0.0 + 0.40 * 0.80 + 0.10 * (2 - 1)
    assert row.hit_score == round(expected, 10) or abs(row.hit_score - expected) < 1e-9


def test_to_record_shape() -> None:
    row = MergedHit(
        pdb_id="1ABC",
        chain_id="A",
        seq_id=0.42,
        mcs_ratio=0.70,
        bound_ccd="AIN",
        resolution=1.8,
        r_free=0.20,
        axes_passed=["S", "L"],
        hit_score=0.567891,
    )
    rec = row.to_record()
    assert rec["pdb_id"] == "1ABC"
    assert rec["axes_passed"] == ["S", "L"]
    assert rec["hit_score"] == 0.5679  # rounded to 4 dp


def test_write_shortlist_round_trip(tmp_path: Path) -> None:
    seq = [_seq_hit("1ABC", "A", 0.40), _seq_hit("2DEF", "B", 0.55)]
    lig = [_lig_hit("1ABC", "A", 0.80)]
    merged = merge_hits(sequence_hits=seq, ligand_hits=lig)

    out = tmp_path / "shortlist.json"
    write_shortlist(out, target_id="L1000", pass_label="pass2", hits=merged, keep_top_k=10)
    body = json.loads(out.read_text(encoding="utf-8"))
    assert body["target_id"] == "L1000"
    assert body["pass"] == "pass2"
    assert body["n_hits"] == 2
    assert body["hits"][0]["pdb_id"] == "1ABC"
    assert body["weights"]["consensus_lambda"] == 0.10


def test_write_shortlist_keep_top_k(tmp_path: Path) -> None:
    seq = [
        _seq_hit("1AAA", "A", 0.90),
        _seq_hit("2BBB", "B", 0.80),
        _seq_hit("3CCC", "C", 0.70),
    ]
    merged = merge_hits(sequence_hits=seq)
    out = tmp_path / "short.json"
    write_shortlist(out, target_id="X", pass_label="pass1", hits=merged, keep_top_k=2)
    body = json.loads(out.read_text(encoding="utf-8"))
    assert body["n_hits"] == 2
    assert {h["pdb_id"] for h in body["hits"]} == {"1AAA", "2BBB"}
