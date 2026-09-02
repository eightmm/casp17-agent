"""Build the axis-F Foldseek structure DB from holo PDB mmCIFs.

Foldseek's ``createdb`` takes a directory of mmCIF / PDB files and emits a
prefixed DB just like MMseqs2 (``<prefix>``, ``<prefix>.dbtype``, ...).

Usage:

    uv run python scripts/build_structure_db.py \\
        --cif-dir data/templates/_raw/holo_pdb_cif \\
        --out-db data/templates/pdb_struct.foldseek

A simple manifest is written next to the DB so downstream tooling can verify
freshness.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections.abc import Iterable
from pathlib import Path

from casp17.runtime.env import find_bin


def run(cmd: Iterable[str]) -> None:
    cmd = list(cmd)
    print(f"+ {' '.join(cmd)}")
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(cmd)}")


def count_cifs(cif_dir: Path) -> int:
    return sum(1 for _ in cif_dir.glob("*.cif.gz")) + sum(1 for _ in cif_dir.glob("*.cif"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cif-dir",
        type=Path,
        required=True,
        help="directory of mmCIF (.cif or .cif.gz) files",
    )
    parser.add_argument(
        "--out-db",
        type=Path,
        required=True,
        help="output DB prefix (Foldseek adds suffixes)",
    )
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args(argv)

    bin_path = find_bin("foldseek").path
    if not args.cif_dir.is_dir():
        raise SystemExit(f"--cif-dir {args.cif_dir} is not a directory")

    n_cifs = count_cifs(args.cif_dir)
    if n_cifs == 0:
        raise SystemExit(
            f"no mmCIF files in {args.cif_dir}; run scripts/install/fetch_holo_pdb_cif.sh first"
        )

    out_db = args.out_db.resolve()
    out_db.parent.mkdir(parents=True, exist_ok=True)
    work = out_db.with_suffix(out_db.suffix + ".build")
    work.mkdir(parents=True, exist_ok=True)

    cmd = [str(bin_path), "createdb", str(args.cif_dir), str(out_db)]
    if args.threads is not None:
        cmd += ["--threads", str(args.threads)]

    started = time.time()
    run(cmd)
    elapsed = time.time() - started

    manifest_path = out_db.with_name(out_db.name + ".manifest.json")
    manifest = {
        "out_db": str(out_db),
        "cif_dir": str(args.cif_dir),
        "n_cifs": n_cifs,
        "elapsed_s": round(elapsed, 2),
        "foldseek_bin": str(bin_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[done] manifest -> {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
