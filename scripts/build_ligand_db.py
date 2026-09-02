"""Build the ligand-anchored search artefacts.

Inputs (must be supplied by caller):
- ``components.cif.gz`` from the wwPDB CCD distribution (RCSB mirror works).
- ``pdb_ligand.tsv`` (PDB chain x bound CCD), produced by an RCSB API harvester
  that lives outside this repo. The harvester is intentionally not wired here:
  the API contract changes more often than the schema, and we want the DB build
  step to be runnable offline.

Outputs:
- ``data/templates/ccd_fp.parquet``
- ``data/templates/pdb_ligand.sqlite``

Typical use:

    uv run python scripts/build_ligand_db.py \\
        --components components.cif.gz \\
        --pdb-ligand-tsv pdb_ligand.tsv \\
        --out-dir data/templates

The CCD parser is tolerant of partial entries: rows whose SMILES fail to parse
are skipped with a count printed at the end.
"""

from __future__ import annotations

import argparse
import gzip
import sys
from collections.abc import Iterable
from pathlib import Path

from casp17.search.fingerprint import FpParams
from casp17.search.ligand_db import (
    PdbLigandRow,
    init_pdb_ligand_db,
    insert_pdb_ligand_rows,
    write_ccd_parquet,
)


def iter_ccd_components_cif(path: Path) -> Iterable[tuple[str, str]]:
    """Yield (ccd_code, smiles) from a wwPDB components.cif(.gz).

    Uses the canonical mmCIF item ``_pdbx_chem_comp_descriptor`` with type
    ``SMILES_CANONICAL`` / program ``OpenEye OEToolkits``. Falls back to
    ``CACTVS`` SMILES if OE is missing. We intentionally lean on a streaming
    line parser instead of loading the full mmCIF — the official file is ~150 MB
    and we only need two columns.
    """
    opener = gzip.open if path.suffix == ".gz" else open
    code: str | None = None
    smi_oe: dict[str, str] = {}
    smi_cactvs: dict[str, str] = {}
    in_descriptor_loop = False
    columns: list[str] = []

    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:  # type: ignore[arg-type]
        for raw in fh:
            line = raw.rstrip("\n")
            if line.startswith("data_"):
                code = line[len("data_") :].strip().upper() or None
                in_descriptor_loop = False
                columns = []
                continue
            if line.startswith("loop_"):
                in_descriptor_loop = False
                columns = []
                continue
            if line.startswith("_pdbx_chem_comp_descriptor."):
                in_descriptor_loop = True
                columns.append(line.strip())
                continue
            if in_descriptor_loop and line.startswith("_"):
                # Some other loop's column header — drop out of descriptor loop.
                in_descriptor_loop = False
                columns = []
                continue
            if not in_descriptor_loop or not columns:
                continue
            if not line.strip() or line.startswith("#"):
                continue
            tokens = _split_cif_row(line)
            if len(tokens) != len(columns):
                continue
            row = dict(zip(columns, tokens, strict=True))
            comp_id = row.get("_pdbx_chem_comp_descriptor.comp_id", "").upper().strip('"')
            descriptor = row.get("_pdbx_chem_comp_descriptor.descriptor", "").strip().strip('"')
            type_ = row.get("_pdbx_chem_comp_descriptor.type", "").strip()
            program = row.get("_pdbx_chem_comp_descriptor.program", "").strip()
            if not comp_id or not descriptor or type_ != "SMILES_CANONICAL":
                continue
            if "OpenEye" in program:
                smi_oe.setdefault(comp_id, descriptor)
            elif "CACTVS" in program:
                smi_cactvs.setdefault(comp_id, descriptor)

    seen: set[str] = set()
    for comp_id, smi in smi_oe.items():
        if comp_id in seen:
            continue
        seen.add(comp_id)
        yield comp_id, smi
    for comp_id, smi in smi_cactvs.items():
        if comp_id in seen:
            continue
        seen.add(comp_id)
        yield comp_id, smi
    _ = code  # silence linter; loop variable used during streaming


def _split_cif_row(line: str) -> list[str]:
    """Split a CIF row, respecting double-quoted tokens."""
    out: list[str] = []
    cur = ""
    in_quote = False
    for ch in line:
        if ch == '"':
            in_quote = not in_quote
            continue
        if ch.isspace() and not in_quote:
            if cur:
                out.append(cur)
                cur = ""
            continue
        cur += ch
    if cur:
        out.append(cur)
    return out


def iter_pdb_ligand_tsv(path: Path) -> Iterable[PdbLigandRow]:
    """Yield rows from a TSV with header
    ``pdb_id\tchain_id\tccd_code\tresolution\tr_free\trelease_date``.
    """
    with path.open("r", encoding="utf-8") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        expected = ["pdb_id", "chain_id", "ccd_code", "resolution", "r_free", "release_date"]
        if header != expected:
            raise ValueError(
                f"{path}: header mismatch.\n  expected {expected}\n  got      {header}"
            )
        for raw in fh:
            cols = raw.rstrip("\n").split("\t")
            if len(cols) != 6:
                continue
            pdb_id, chain_id, ccd_code, res, r_free, date = cols
            yield PdbLigandRow(
                pdb_id=pdb_id.upper(),
                chain_id=chain_id,
                ccd_code=ccd_code.upper(),
                resolution=float(res) if res else None,
                r_free=float(r_free) if r_free else None,
                release_date=date or None,
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--components", type=Path, help="components.cif(.gz)")
    parser.add_argument("--pdb-ligand-tsv", type=Path, help="PDB chain x CCD TSV")
    parser.add_argument("--out-dir", type=Path, default=Path("data/templates"))
    parser.add_argument("--fp-radius", type=int, default=2)
    parser.add_argument("--fp-bits", type=int, default=2048)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and report counts without writing artefacts.",
    )
    args = parser.parse_args(argv)

    if not args.components and not args.pdb_ligand_tsv:
        parser.error("at least one of --components or --pdb-ligand-tsv is required")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fp_params = FpParams(radius=args.fp_radius, n_bits=args.fp_bits)

    if args.components:
        rows = list(iter_ccd_components_cif(args.components))
        print(f"[ccd] parsed {len(rows)} CCD entries from {args.components}")
        if not args.dry_run:
            n = write_ccd_parquet(rows, args.out_dir / "ccd_fp.parquet", params=fp_params)
            print(f"[ccd] wrote {n} rows to {args.out_dir / 'ccd_fp.parquet'}")

    if args.pdb_ligand_tsv:
        rows_pl = list(iter_pdb_ligand_tsv(args.pdb_ligand_tsv))
        print(f"[pdb] parsed {len(rows_pl)} PDB-ligand rows from {args.pdb_ligand_tsv}")
        if not args.dry_run:
            sqlite_path = args.out_dir / "pdb_ligand.sqlite"
            conn = init_pdb_ligand_db(sqlite_path)
            try:
                n = insert_pdb_ligand_rows(conn, rows_pl)
            finally:
                conn.close()
            print(f"[pdb] inserted {n} rows into {sqlite_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
