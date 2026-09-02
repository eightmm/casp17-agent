#!/usr/bin/env python3
"""Build a PDB ID -> deposition date index from holo CIFs.

The :mod:`casp17.search.quarantine` filter looks for ``release_date`` on each
shortlist hit, but the sequence (axis-S) and structure (axis-F) axes don't
carry dates. This script scans the holo CIF directory and emits a small JSON
mapping that ``_stage_search`` can use to backfill missing dates before the
quarantine filter runs.

Usage::

    uv run python scripts/build_pdb_date_index.py \
        --holo-cif-dir data/templates/_raw/holo_pdb_cif \
        --out data/templates/pdb_dates.json
"""

from __future__ import annotations

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import gemmi

_DATE_KEY = "_pdbx_database_status.recvd_initial_deposition_date"


def extract_date(cif_path: Path) -> tuple[str, str | None]:
    """Return (pdb_id_lowercase, ISO date) for a single CIF. ``None`` on miss."""
    pdb_id = cif_path.name.split(".", 1)[0].lower()
    try:
        if cif_path.suffix == ".gz":
            with gzip.open(cif_path, "rt", encoding="utf-8") as fh:
                text = fh.read()
            doc = gemmi.cif.read_string(text)
        else:
            doc = gemmi.cif.read(str(cif_path))
        block = doc.sole_block()
    except Exception:
        return pdb_id, None
    val = block.find_value(_DATE_KEY)
    if val is None:
        return pdb_id, None
    val = val.strip().strip("'\"").strip()
    if val in {"", "?", "."}:
        return pdb_id, None
    return pdb_id, val


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--holo-cif-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8, help="Parallel workers.")
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on CIF count (smoke testing).",
    )
    args = ap.parse_args()

    cifs = sorted(args.holo_cif_dir.glob("*.cif.gz"))
    if args.limit:
        cifs = cifs[: args.limit]
    if not cifs:
        print(f"no CIFs in {args.holo_cif_dir}")
        return 1

    print(f"scanning {len(cifs)} CIFs with {args.workers} workers...")
    out: dict[str, str] = {}
    n_missing = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(extract_date, p) for p in cifs]
        for i, fut in enumerate(as_completed(futures), 1):
            pdb_id, dt = fut.result()
            if dt is None:
                n_missing += 1
            else:
                out[pdb_id] = dt
            if i % 5000 == 0:
                print(f"  {i}/{len(cifs)} processed (missing so far: {n_missing})")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"wrote {len(out)} entries to {args.out} "
        f"(skipped {n_missing} CIFs with no deposition date)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
