"""Unit tests for the ligand DB I/O layer."""

from __future__ import annotations

from pathlib import Path

from casp17.search.ligand_db import (
    PdbLigandRow,
    chains_for_ccds,
    init_pdb_ligand_db,
    insert_pdb_ligand_rows,
    load_ccd_parquet,
    write_ccd_parquet,
)


def test_ccd_parquet_roundtrip(tmp_path: Path) -> None:
    rows = [("AIN", "CC(=O)Oc1ccccc1C(=O)O"), ("ATP", "Nc1ncnc2c1ncn2C")]
    path = tmp_path / "ccd_fp.parquet"
    n = write_ccd_parquet(rows, path)
    assert n == len(rows)
    entries = load_ccd_parquet(path)
    by_code = {e.ccd_code: e for e in entries}
    assert "AIN" in by_code and "ATP" in by_code
    assert by_code["AIN"].fp.GetNumOnBits() > 0


def test_pdb_ligand_sqlite_roundtrip(tmp_path: Path) -> None:
    db = tmp_path / "pdb_ligand.sqlite"
    rows = [
        PdbLigandRow("1AIN", "A", "AIN", resolution=1.8, r_free=0.20, release_date="2020-01-01"),
        PdbLigandRow("2XYZ", "B", "ATP", resolution=2.5, r_free=0.25, release_date="2021-06-30"),
        PdbLigandRow("3PQR", "A", "AIN", resolution=4.5, r_free=None, release_date=None),
    ]
    conn = init_pdb_ligand_db(db)
    try:
        inserted = insert_pdb_ligand_rows(conn, rows)
        assert inserted == 3

        all_ain = chains_for_ccds(conn, ["AIN"])
        assert len(all_ain) == 2

        hi_res_ain = chains_for_ccds(conn, ["AIN"], max_resolution_a=3.0)
        assert len(hi_res_ain) == 1
        assert hi_res_ain[0].pdb_id == "1AIN"

        empty = chains_for_ccds(conn, [])
        assert empty == []
    finally:
        conn.close()


def test_ccd_parquet_skips_unparseable(tmp_path: Path) -> None:
    rows = [
        ("GOOD", "CCO"),
        ("BAD!", "this is not a smiles ###"),
    ]
    path = tmp_path / "mixed.parquet"
    n = write_ccd_parquet(rows, path)
    assert n == 1
    codes = {e.ccd_code for e in load_ccd_parquet(path)}
    assert codes == {"GOOD"}
