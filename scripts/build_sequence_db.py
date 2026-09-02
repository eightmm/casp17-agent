"""Build the axis-S MMseqs2 target DB from a holo PDB FASTA.

Convention enforced here: every sequence header is rewritten to the strict form
``<PDB>_<CHAIN>`` (uppercase PDB, original chain id). The wrapper at
``casp17.search.sequence._split_target_id`` relies on this format, so the same
script is the single point that pins the contract.

Usage:

    uv run python scripts/build_sequence_db.py \\
        --fasta data/templates/_raw/holo_pdb.fasta \\
        --out-db data/templates/pdb_seq.mmseqs2 \\
        [--cluster-id 0.30]

Inputs:
- a FASTA where each entry has a header parseable as ``>PDBID_CHAIN ...``;
  e.g. RCSB's ``pdb_seqres.txt`` after holo filtering.

Outputs:
- ``<out_db>``           : MMseqs2 sequence DB
- ``<out_db>_clu``       : cluster DB (only if ``--cluster-id`` is set)
- ``<out_db>_clu_rep``   : representative sequence DB (cluster mode)
- ``<out_db>.manifest.json``: build provenance (counts, timings, mmseqs version)
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from collections.abc import Iterable
from pathlib import Path

from casp17.runtime.env import find_bin

HEADER_RE = re.compile(r"^([0-9A-Za-z]{3,4})[_:]([A-Za-z0-9]{1,4})\b")


def normalize_fasta(src: Path, dst: Path) -> int:
    """Rewrite each header to ``>PDBID_CHAIN``; drop entries that don't parse.

    Returns the number of sequences written.
    """
    n = 0
    with src.open("r", encoding="utf-8") as fh_in, dst.open("w", encoding="utf-8") as fh_out:
        write = False
        for raw in fh_in:
            line = raw.rstrip("\n")
            if line.startswith(">"):
                m = HEADER_RE.match(line[1:])
                if not m:
                    write = False
                    continue
                pdb_id, chain_id = m.group(1).upper(), m.group(2)
                fh_out.write(f">{pdb_id}_{chain_id}\n")
                write = True
                n += 1
                continue
            if write:
                fh_out.write(line + "\n")
    return n


def run(cmd: Iterable[str]) -> None:
    cmd = list(cmd)
    print(f"+ {' '.join(cmd)}")
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(cmd)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", type=Path, required=True, help="holo PDB FASTA")
    parser.add_argument(
        "--out-db",
        type=Path,
        required=True,
        help="output DB path (no extension; mmseqs adds suffixes)",
    )
    parser.add_argument(
        "--cluster-id",
        type=float,
        default=None,
        help="if set, also build a clustered representative DB at this min seq id",
    )
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--keep-tmp", action="store_true")
    args = parser.parse_args(argv)

    bin_path = find_bin("mmseqs").path

    out_db = args.out_db.resolve()
    out_db.parent.mkdir(parents=True, exist_ok=True)
    work_root = out_db.with_suffix(out_db.suffix + ".build")
    work_root.mkdir(parents=True, exist_ok=True)
    norm_fasta = work_root / "normalized.fasta"
    tmp = work_root / "tmp"
    tmp.mkdir(exist_ok=True)

    started = time.time()
    n_seqs = normalize_fasta(args.fasta, norm_fasta)
    print(f"[fasta] normalized {n_seqs} sequences -> {norm_fasta}")

    run([str(bin_path), "createdb", str(norm_fasta), str(out_db)])

    cluster_db: Path | None = None
    rep_db: Path | None = None
    if args.cluster_id is not None:
        cluster_db = out_db.with_name(out_db.name + "_clu")
        rep_db = out_db.with_name(out_db.name + "_clu_rep")
        cluster_cmd = [
            str(bin_path),
            "cluster",
            str(out_db),
            str(cluster_db),
            str(tmp),
            "--min-seq-id",
            f"{args.cluster_id:g}",
        ]
        if args.threads is not None:
            cluster_cmd += ["--threads", str(args.threads)]
        run(cluster_cmd)
        run(
            [
                str(bin_path),
                "createsubdb",
                str(cluster_db),
                str(out_db),
                str(rep_db),
            ]
        )

    elapsed = time.time() - started
    manifest_path = out_db.with_name(out_db.name + ".manifest.json")
    manifest = {
        "out_db": str(out_db),
        "n_sequences": n_seqs,
        "cluster_id": args.cluster_id,
        "cluster_db": str(cluster_db) if cluster_db else None,
        "rep_db": str(rep_db) if rep_db else None,
        "elapsed_s": round(elapsed, 2),
        "mmseqs_bin": str(bin_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[done] manifest -> {manifest_path}")

    if not args.keep_tmp:
        # Leave the normalised FASTA + clustering tmp behind only when explicitly asked.
        for path in (tmp,):
            if path.exists():
                for sub in sorted(path.glob("**/*"), reverse=True):
                    if sub.is_file() or sub.is_symlink():
                        sub.unlink(missing_ok=True)
                    elif sub.is_dir():
                        sub.rmdir()
                path.rmdir()

    return 0


if __name__ == "__main__":
    sys.exit(main())
