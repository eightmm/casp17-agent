"""End-to-end test for axis-L (ligand-anchored) search.

Builds a tiny on-disk CCD parquet and PDB-ligand SQLite, runs the search with
aspirin as the query, and verifies that the aspirin CCD entry surfaces along
with the PDB chains binding it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from casp17.search.ligand_anchor import (
    fan_out_to_chains,
    screen_ccds,
    search_ligand_anchor,
)
from casp17.search.ligand_db import (
    PdbLigandRow,
    init_pdb_ligand_db,
    insert_pdb_ligand_rows,
    load_ccd_parquet,
    write_ccd_parquet,
)

# Small but realistic CCD-style fixture.
_CCD_ROWS: list[tuple[str, str]] = [
    ("AIN", "CC(=O)Oc1ccccc1C(=O)O"),  # aspirin (the target)
    ("SAL", "OC(=O)c1ccccc1O"),  # salicylic acid (close analog)
    ("BEN", "OC(=O)c1ccccc1"),  # benzoic acid (further analog)
    ("ATP", "Nc1ncnc2c1ncn2C"),  # adenine fragment (irrelevant)
    ("HEM", "CC1=C(CCC(O)=O)C2=NC1=Cc1c(C)c(C=C)c3n1[Fe]"),  # heme-ish (unrelated)
]

_PDB_ROWS = [
    PdbLigandRow("1AIN", "A", "AIN", resolution=1.8, r_free=0.20),
    PdbLigandRow("2AIN", "B", "AIN", resolution=2.6, r_free=0.24),
    PdbLigandRow("3SAL", "A", "SAL", resolution=2.0, r_free=0.21),
    PdbLigandRow("9ATP", "X", "ATP", resolution=1.5, r_free=0.18),  # unrelated chain
]


@pytest.fixture()
def fixture_ccd(tmp_path: Path) -> Path:
    path = tmp_path / "ccd_fp.parquet"
    write_ccd_parquet(_CCD_ROWS, path)
    return path


@pytest.fixture()
def fixture_pdb(tmp_path: Path) -> Path:
    path = tmp_path / "pdb_ligand.sqlite"
    conn = init_pdb_ligand_db(path)
    try:
        insert_pdb_ligand_rows(conn, _PDB_ROWS)
    finally:
        conn.close()
    return path


def test_screen_ccds_pulls_close_analogs(fixture_ccd: Path) -> None:
    entries = load_ccd_parquet(fixture_ccd)
    hits = screen_ccds(
        "CC(=O)Oc1ccccc1C(=O)O",  # aspirin
        entries,
        min_tanimoto=0.30,
        min_mcs_ratio=0.40,
    )
    codes = [h.ccd_code for h in hits]
    assert codes[0] == "AIN", "exact-match CCD should rank first"
    assert "SAL" in codes, "salicylic acid should pass MCS threshold"
    assert "ATP" not in codes
    assert "HEM" not in codes
    assert all(0 <= h.tanimoto <= 1 for h in hits)
    assert all(0 < h.mcs_ratio <= 1 for h in hits)


def test_fan_out_dedups_per_chain(fixture_ccd: Path, fixture_pdb: Path) -> None:
    entries = load_ccd_parquet(fixture_ccd)
    ccd_hits = screen_ccds(
        "CC(=O)Oc1ccccc1C(=O)O",
        entries,
        min_tanimoto=0.30,
        min_mcs_ratio=0.40,
    )
    conn = init_pdb_ligand_db(fixture_pdb)
    try:
        chain_hits = fan_out_to_chains(conn, ccd_hits, max_resolution_a=3.5)
    finally:
        conn.close()

    keys = {(h.pdb_id, h.chain_id) for h in chain_hits}
    assert ("1AIN", "A") in keys
    assert ("2AIN", "B") in keys
    assert ("3SAL", "A") in keys
    # Unrelated ATP chain must be absent.
    assert ("9ATP", "X") not in keys

    # Chains should be ranked best-MCS first; aspirin chains beat the salicylic chain.
    top = chain_hits[0]
    assert top.bound_ccd == "AIN"
    assert top.mcs_ratio == pytest.approx(1.0)


def test_search_ligand_anchor_e2e(fixture_ccd: Path, fixture_pdb: Path) -> None:
    ccd_hits, chain_hits = search_ligand_anchor(
        "CC(=O)Oc1ccccc1C(=O)O",
        ccd_parquet=fixture_ccd,
        pdb_ligand_sqlite=fixture_pdb,
        min_tanimoto=0.30,
        min_mcs_ratio=0.40,
    )
    assert any(h.ccd_code == "AIN" for h in ccd_hits)
    assert any(h.pdb_id == "1AIN" for h in chain_hits)
    assert all(h.to_record()["axes_passed"] == ["L"] for h in chain_hits)


def test_search_returns_empty_when_no_hits(fixture_ccd: Path, fixture_pdb: Path) -> None:
    ccd_hits, chain_hits = search_ligand_anchor(
        "[U]",  # uranium atom — no CCD analog in the fixture
        ccd_parquet=fixture_ccd,
        pdb_ligand_sqlite=fixture_pdb,
        min_tanimoto=0.40,
        min_mcs_ratio=0.40,
    )
    assert ccd_hits == []
    assert chain_hits == []
