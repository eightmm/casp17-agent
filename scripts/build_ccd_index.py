#!/usr/bin/env python3
"""Build a SQLite index of CCD ideal-coord atoms for fast lookup.

The PDB Chemical Component Dictionary (`components.cif.gz`, ~600 MB) carries
~50k ligand entries. ``casp17.io.ccd_prep.embed_from_ccd`` reparses the whole
mmCIF dump every call, which costs 15-20 s per ligand. This builder walks the
dump exactly once and writes a per-CCD blob into ``data/templates/ccd_atoms.sqlite``,
turning subsequent embeds into <1 s SQLite lookups.

Schema::

    CREATE TABLE ccd_atoms (
        ccd_code TEXT PRIMARY KEY,
        n_atoms  INTEGER NOT NULL,
        atoms_json TEXT NOT NULL    -- [(symbol, x, y, z), ...]
    );

Usage::

    uv run python scripts/build_ccd_index.py \
        --components data/templates/_raw/components.cif.gz \
        --out data/templates/ccd_atoms.sqlite
"""

from __future__ import annotations

import argparse
import gzip
import json
import sqlite3
import sys
from pathlib import Path

import gemmi


def _atoms_for_block(block: gemmi.cif.Block) -> list[tuple[str, float, float, float]]:
    table = block.find(
        "_chem_comp_atom.",
        [
            "type_symbol",
            "pdbx_model_Cartn_x_ideal",
            "pdbx_model_Cartn_y_ideal",
            "pdbx_model_Cartn_z_ideal",
            "model_Cartn_x",
            "model_Cartn_y",
            "model_Cartn_z",
        ],
    )
    out: list[tuple[str, float, float, float]] = []
    for row in table:
        sym = row[0].strip()
        try:
            x = float(row[1])
            y = float(row[2])
            z = float(row[3])
        except ValueError:
            try:
                x = float(row[4])
                y = float(row[5])
                z = float(row[6])
            except ValueError:
                continue
        out.append((sym, x, y, z))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--components", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap on CCD entries (smoke testing).",
    )
    args = ap.parse_args(argv)

    if not args.components.is_file():
        print(f"missing: {args.components}", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.is_file():
        args.out.unlink()
    conn = sqlite3.connect(args.out)
    conn.execute(
        """CREATE TABLE ccd_atoms (
               ccd_code TEXT PRIMARY KEY,
               n_atoms INTEGER NOT NULL,
               atoms_json TEXT NOT NULL
           )"""
    )

    print(f"reading {args.components} (this is the slow step)...")
    if args.components.suffix == ".gz":
        with gzip.open(args.components, "rt", encoding="utf-8") as fh:
            doc = gemmi.cif.read_string(fh.read())
    else:
        doc = gemmi.cif.read(str(args.components))

    n_written = 0
    n_empty = 0
    cur = conn.cursor()
    for block in doc:
        atoms = _atoms_for_block(block)
        if not atoms:
            n_empty += 1
            continue
        cur.execute(
            "INSERT OR REPLACE INTO ccd_atoms(ccd_code, n_atoms, atoms_json) VALUES (?, ?, ?)",
            (block.name.upper(), len(atoms), json.dumps(atoms)),
        )
        n_written += 1
        if args.limit and n_written >= args.limit:
            break
        if n_written % 5000 == 0:
            print(f"  {n_written} written")
    conn.commit()
    conn.close()
    print(f"wrote {n_written} entries to {args.out} (skipped {n_empty} empty blocks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
