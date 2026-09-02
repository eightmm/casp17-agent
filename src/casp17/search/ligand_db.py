"""Ligand-anchored search backing store.

Two on-disk artefacts feed axis-L:

1. ``ccd_fp.parquet`` — one row per CCD entry:
   ``ccd_code, smiles, n_heavy, fp_bytes`` (FP packed via ``fingerprint.fp_to_bytes``).
   Built once from ``components.cif.gz``; small enough (~50k rows) to load fully.

2. ``pdb_ligand.sqlite`` — one row per (PDB chain, bound CCD) pair:
   ``pdb_id, chain_id, ccd_code, resolution, r_free, release_date``.
   Joined to (1) at query time. Apo chains never enter this table.

This module owns the schemas and the fixture builders used in tests; the live
DB build script (`scripts/build_ligand_db.py`) writes the same shapes.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import DataStructs

from casp17.search.fingerprint import (
    DEFAULT_BITS,
    FpParams,
    fp_from_bytes,
    fp_from_smiles,
    fp_to_bytes,
)

CCD_SCHEMA = pa.schema(
    [
        ("ccd_code", pa.string()),
        ("smiles", pa.string()),
        ("n_heavy", pa.int32()),
        ("fp_bytes", pa.binary()),
    ]
)

PDB_LIGAND_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS pdb_ligand (
    pdb_id TEXT NOT NULL,
    chain_id TEXT NOT NULL,
    ccd_code TEXT NOT NULL,
    resolution REAL,
    r_free REAL,
    release_date TEXT,
    PRIMARY KEY (pdb_id, chain_id, ccd_code)
);
CREATE INDEX IF NOT EXISTS idx_ccd_code ON pdb_ligand (ccd_code);
CREATE INDEX IF NOT EXISTS idx_pdb_id  ON pdb_ligand (pdb_id);
"""


@dataclass(frozen=True)
class CcdEntry:
    ccd_code: str
    smiles: str
    n_heavy: int
    fp: DataStructs.ExplicitBitVect


@dataclass(frozen=True)
class PdbLigandRow:
    pdb_id: str
    chain_id: str
    ccd_code: str
    resolution: float | None = None
    r_free: float | None = None
    release_date: str | None = None


def write_ccd_parquet(
    rows: Iterable[tuple[str, str]],  # (ccd_code, smiles)
    path: Path,
    params: FpParams = FpParams(),
) -> int:
    """Compute Morgan FP for each row and write the CCD parquet. Returns row count."""
    codes: list[str] = []
    smiles_list: list[str] = []
    n_heavy_list: list[int] = []
    fp_blobs: list[bytes] = []
    for code, smi in rows:
        try:
            fp = fp_from_smiles(smi, params)
        except ValueError:
            continue
        from rdkit import Chem  # local import keeps module imports lean

        mol = Chem.MolFromSmiles(smi)
        n_heavy = mol.GetNumHeavyAtoms() if mol is not None else 0
        codes.append(code)
        smiles_list.append(smi)
        n_heavy_list.append(n_heavy)
        fp_blobs.append(fp_to_bytes(fp))

    table = pa.table(
        {
            "ccd_code": codes,
            "smiles": smiles_list,
            "n_heavy": n_heavy_list,
            "fp_bytes": fp_blobs,
        },
        schema=CCD_SCHEMA,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return len(codes)


def load_ccd_parquet(path: Path, n_bits: int = DEFAULT_BITS) -> list[CcdEntry]:
    """Materialize the CCD parquet into in-memory `CcdEntry` rows."""
    table = pq.read_table(path)
    codes = table.column("ccd_code").to_pylist()
    smiles_list = table.column("smiles").to_pylist()
    n_heavy_list = table.column("n_heavy").to_pylist()
    fp_bytes_list = table.column("fp_bytes").to_pylist()
    return [
        CcdEntry(
            ccd_code=code,
            smiles=smi,
            n_heavy=int(nh),
            fp=fp_from_bytes(blob, n_bits=n_bits),
        )
        for code, smi, nh, blob in zip(codes, smiles_list, n_heavy_list, fp_bytes_list, strict=True)
    ]


def init_pdb_ligand_db(path: Path) -> sqlite3.Connection:
    """Create (if needed) and connect to the PDB-ligand SQLite DB."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(PDB_LIGAND_SCHEMA_SQL)
    conn.commit()
    return conn


def insert_pdb_ligand_rows(conn: sqlite3.Connection, rows: Iterable[PdbLigandRow]) -> int:
    """Bulk insert PDB-ligand rows. Returns inserted count."""
    payload = [
        (r.pdb_id, r.chain_id, r.ccd_code, r.resolution, r.r_free, r.release_date) for r in rows
    ]
    conn.executemany(
        "INSERT OR IGNORE INTO pdb_ligand "
        "(pdb_id, chain_id, ccd_code, resolution, r_free, release_date) "
        "VALUES (?, ?, ?, ?, ?, ?);",
        payload,
    )
    conn.commit()
    return len(payload)


def chains_for_ccds(
    conn: sqlite3.Connection,
    ccd_codes: Iterable[str],
    *,
    max_resolution_a: float | None = None,
) -> list[PdbLigandRow]:
    """Fetch all chains binding any of `ccd_codes`, optionally resolution-filtered."""
    codes = list(ccd_codes)
    if not codes:
        return []
    placeholders = ",".join("?" * len(codes))
    query = (
        "SELECT pdb_id, chain_id, ccd_code, resolution, r_free, release_date "
        "FROM pdb_ligand WHERE ccd_code IN (" + placeholders + ")"
    )
    params: list[object] = list(codes)
    if max_resolution_a is not None:
        query += " AND (resolution IS NULL OR resolution <= ?)"
        params.append(max_resolution_a)
    cur = conn.execute(query, params)
    return [PdbLigandRow(*row) for row in cur.fetchall()]
