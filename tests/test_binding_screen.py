"""Unit tests for casp17.score.binding_screen.

Tests cover format_bind_txt formatting and residue handling.
No GPU or real Boltz output required.
"""

from __future__ import annotations

from casp17.score.binding_screen import (
    LigandBindingResult,
    format_bind_txt,
    fuse_binding_scores,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _result(
    index: int,
    casp_id: str,
    prob: float,
    residues: list[str] | None = None,
) -> LigandBindingResult:
    return LigandBindingResult(
        ligand_index=index,
        casp_id=casp_id,
        prob=prob,
        pocket_residues=residues or [],
    )


# ---------------------------------------------------------------------------
# format_bind_txt: basic formatting
# ---------------------------------------------------------------------------


def test_format_bind_txt_non_binder_omits_col3() -> None:
    """prob=0 → only two columns; no pocket residues emitted."""
    results = [_result(1, "L010001", 0.0)]
    txt = format_bind_txt(results)
    lines = txt.strip().splitlines()
    assert len(lines) == 1
    parts = lines[0].split()
    assert parts == ["L010001", "0.000"]


def test_format_bind_txt_binder_emits_col3() -> None:
    """prob > 0 + residues → three columns."""
    results = [_result(1, "L010001", 0.95, ["A75", "A77", "B10"])]
    txt = format_bind_txt(results)
    lines = txt.strip().splitlines()
    assert len(lines) == 1
    parts = lines[0].split()
    assert parts[0] == "L010001"
    assert parts[1] == "0.950"
    assert parts[2] == "A75,A77,B10"


def test_format_bind_txt_prob_rounds_to_three_decimals() -> None:
    """Binder prob is formatted to exactly 3 decimal places (rank resolution)."""
    results = [_result(1, "L010001", 0.9, ["A10"])]  # pocket present -> stays a binder row
    txt = format_bind_txt(results)
    assert "0.900" in txt


def test_format_bind_txt_row_order_follows_ligand_index() -> None:
    """Rows are emitted in ascending ligand_index order regardless of input order."""
    results = [
        _result(3, "L010003", 0.75, ["A5"]),
        _result(1, "L010001", 0.0),
        _result(2, "L010002", 0.50, ["B20"]),
    ]
    txt = format_bind_txt(results)
    lines = txt.strip().splitlines()
    assert lines[0].startswith("L010001")
    assert lines[1].startswith("L010002")
    assert lines[2].startswith("L010003")


def test_format_bind_txt_empty_list_returns_empty_string() -> None:
    assert format_bind_txt([]) == ""


def test_format_bind_txt_mixed_binder_nonbinder() -> None:
    """Mixed list: non-binders get two columns, binders get three."""
    results = [
        _result(1, "L010001", 0.95, ["A75", "A77"]),
        _result(2, "L010002", 0.0),
        _result(3, "L010003", 0.75, ["A5", "A7", "A355"]),
    ]
    txt = format_bind_txt(results)
    lines = txt.strip().splitlines()
    assert len(lines) == 3
    # Row 1: binder
    p1 = lines[0].split()
    assert p1[1] == "0.950"
    assert p1[2] == "A75,A77"
    # Row 2: non-binder
    p2 = lines[1].split()
    assert len(p2) == 2
    assert p2[1] == "0.000"
    # Row 3: binder
    p3 = lines[2].split()
    assert p3[1] == "0.750"
    assert p3[2] == "A5,A7,A355"


def test_format_bind_txt_residue_comma_join_no_spaces() -> None:
    """Pocket residues are joined with commas and no interior spaces."""
    results = [_result(1, "L010001", 0.80, ["A10", "A20", "B5"])]
    txt = format_bind_txt(results)
    # Col3 is comma-joined with no spaces inside the residue token list.
    assert "A10,A20,B5" in txt
    assert ", " not in txt  # no space after comma inside the residue list


def test_format_bind_txt_ends_with_newline() -> None:
    """Output always ends with a trailing newline."""
    results = [_result(1, "L010001", 0.5, ["A1"])]
    txt = format_bind_txt(results)
    assert txt.endswith("\n")


# ---------------------------------------------------------------------------
# LigandBindingResult: residue formatting and dedup invariant
# ---------------------------------------------------------------------------


def test_ligand_binding_result_stores_sorted_residues() -> None:
    """Pocket residues are stored as provided; caller is responsible for sort/dedup."""
    r = LigandBindingResult(
        ligand_index=1,
        casp_id="L010001",
        prob=0.9,
        pocket_residues=["A75", "A77", "B10"],
    )
    assert r.pocket_residues == ["A75", "A77", "B10"]


def test_format_bind_txt_no_pocket_forces_nonbinder() -> None:
    """prob > 0 but no usable pose (empty pocket) → non-binder 0.000 (validator-safe).

    The CASP validator rejects a score>0 row lacking a pocket list, so a ligand
    with no obtainable pocket must be emitted as a non-binder rather than a bare
    score.
    """
    results = [_result(1, "L010001", 0.5, [])]
    txt = format_bind_txt(results)
    parts = txt.strip().split()
    assert parts == ["L010001", "0.000"]


# ---------------------------------------------------------------------------
# fuse_binding_scores: rank-fusion of raw_prob + iptm
# ---------------------------------------------------------------------------


def _fresult(
    index: int, raw_prob: float, iptm: float | None, cnn: float | None = None
) -> LigandBindingResult:
    return LigandBindingResult(
        ligand_index=index,
        casp_id=f"L01{index:04d}",
        prob=raw_prob,
        pocket_residues=[],
        raw_prob=raw_prob,
        iptm=iptm,
        cnn_score=cnn,
    )


def test_fuse_preserves_raw_prob_distribution() -> None:
    """Quantile-remap keeps the exact raw_prob score multiset (magnitudes honest)."""
    results = [
        _fresult(1, 0.1, 0.70),
        _fresult(2, 0.3, 0.85),
        _fresult(3, 0.5, 0.95),
    ]
    fuse_binding_scores(results)
    assert sorted(r.prob for r in results) == [0.1, 0.3, 0.5]
    assert all(0.0 <= r.prob <= 1.0 for r in results)
    # signals agree → order preserved
    assert results[0].prob < results[1].prob < results[2].prob


def test_fuse_iptm_reorders_against_raw() -> None:
    """A strong iptm advantage promotes a ligand above a higher-raw_prob one."""
    a = _fresult(1, 0.40, 0.99)  # lowest raw, best iptm
    b = _fresult(2, 0.42, 0.70)  # middle raw, worst iptm
    c = _fresult(3, 0.50, 0.72)  # highest raw
    results = [a, b, c]
    fuse_binding_scores(results, prob_weight=0.2, iptm_weight=0.8)  # iptm-dominated
    assert a.prob >= b.prob  # iptm lifts a above b despite a's lower raw_prob


def test_fuse_missing_iptm_falls_back_to_prob_only() -> None:
    """No iptm/cnn anywhere → order follows raw_prob; distribution preserved."""
    results = [
        _fresult(1, 0.2, None),
        _fresult(2, 0.6, None),
    ]
    fuse_binding_scores(results)
    assert sorted(r.prob for r in results) == [0.2, 0.6]
    assert results[1].prob > results[0].prob


def test_fuse_cnn_axis_reorders() -> None:
    """A strong GNINA cnn_score advantage promotes a ligand under cnn-dominated weights."""
    a = _fresult(1, 0.40, 0.80, cnn=0.95)  # lowest raw, best cnn
    b = _fresult(2, 0.45, 0.80, cnn=0.10)  # higher raw, worst cnn
    results = [a, b]
    fuse_binding_scores(results, prob_weight=0.2, iptm_weight=0.0, cnn_weight=0.8)
    assert a.prob >= b.prob  # cnn lifts a above b despite a's lower raw_prob


def test_fuse_default_is_prob_cnn_equal_iptm_off() -> None:
    """Default weights = prob+cnn equal, iptm off. No cnn → prob-only; dist preserved."""
    # iptm present but off by default, cnn absent -> ranking follows raw_prob only
    results = [_fresult(1, 0.2, 0.9), _fresult(2, 0.6, 0.1)]
    fuse_binding_scores(results)
    assert sorted(r.prob for r in results) == [0.2, 0.6]
    assert results[1].prob > results[0].prob  # raw_prob order (iptm ignored by default)


def test_fuse_default_cnn_reorders_against_prob() -> None:
    """With default 0.5/0.5 prob+cnn, a strong cnn lifts a ligand above a higher-raw one."""
    a = _fresult(1, 0.40, None, cnn=0.98)  # lowest raw, top cnn
    b = _fresult(2, 0.41, None, cnn=0.02)  # slightly higher raw, bottom cnn
    c = _fresult(3, 0.90, None, cnn=0.95)  # top raw + top cnn
    results = [a, b, c]
    fuse_binding_scores(results)  # defaults: prob 0.5, cnn 0.5
    assert a.prob >= b.prob  # cnn lifts a over b despite b's higher raw_prob
    assert c.prob == max(r.prob for r in results)  # strong on both stays top
