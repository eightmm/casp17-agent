"""Compare a CASP17 LG submission to a known-answer ligand pose (retrospective).

Usage::

    uv run python scripts/retrospective_compare.py \\
        --lg submissions/T1234.lg \\
        --truth-sdf retrospective/T1234/truth.sdf

For each MODEL in the LG, we extract the LIGAND mol-block, compute heavy-atom
RMSD against the ground-truth SDF (no superposition — both come from the same
receptor frame in retrospective mode), and report best-of-N.

Loose comparison only (no symmetry-corrected RMSD); good enough for quick gut
checks during pipeline development. For publication-quality numbers run
PoseBusters / DockQ-PLI separately.
"""

from __future__ import annotations

import argparse
import re
import sys
from io import StringIO
from pathlib import Path

from rdkit import Chem


def _extract_mol_blocks(lg_text: str) -> list[tuple[int, str, str]]:
    """Pull (model_idx, ligand_name, mol_block) triples out of an LG body.

    LG layout per ligand:
        LIGAND <i> <name>
        [LSCORE 0.7680]            (optional; not part of the mol block)
        <name>                     (mol-block first line: the ligand name)
        ...                        (counts/atoms/bonds)
        M  END
    We skip header lines (LIGAND/LSCORE/AFFNTY) until we see a non-record line,
    then accumulate everything through ``M  END`` as the mol block.
    """
    out: list[tuple[int, str, str]] = []
    current_model = 0
    current_ligand = ""
    in_mol = False
    waiting_for_block = False
    buf = StringIO()
    skip_prefixes = ("LIGAND", "LSCORE", "AFFNTY", "REMARK", "PARENT")
    for line in lg_text.splitlines():
        m = re.match(r"^MODEL\s+(\d+)\s*$", line)
        if m:
            current_model = int(m.group(1))
            in_mol = False
            waiting_for_block = False
            continue
        m = re.match(r"^LIGAND\s+\d+\s+(\S+)\s*$", line)
        if m:
            current_ligand = m.group(1)
            waiting_for_block = True
            in_mol = False
            buf = StringIO()
            continue
        if waiting_for_block:
            if any(line.startswith(p) for p in skip_prefixes):
                continue
            # Mol block starts here; keep this line.
            in_mol = True
            waiting_for_block = False
        if in_mol:
            buf.write(line + "\n")
            if line.strip() == "M  END":
                out.append((current_model, current_ligand, buf.getvalue()))
                in_mol = False
    return out


def _heavy_atom_rmsd(a: Chem.Mol, b: Chem.Mol) -> float:
    """Heavy-atom RMSD with **no** superposition."""
    a_idx = [at.GetIdx() for at in a.GetAtoms() if at.GetAtomicNum() != 1]
    b_idx = [at.GetIdx() for at in b.GetAtoms() if at.GetAtomicNum() != 1]
    n = min(len(a_idx), len(b_idx))
    if n == 0:
        return float("inf")
    a_conf, b_conf = a.GetConformer(0), b.GetConformer(0)
    sq = 0.0
    for i in range(n):
        ap = a_conf.GetAtomPosition(a_idx[i])
        bp = b_conf.GetAtomPosition(b_idx[i])
        sq += (ap.x - bp.x) ** 2 + (ap.y - bp.y) ** 2 + (ap.z - bp.z) ** 2
    return (sq / n) ** 0.5


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lg", type=Path, required=True)
    parser.add_argument(
        "--truth-sdf",
        type=Path,
        required=True,
        help="Ground-truth ligand pose (single conformer SDF).",
    )
    parser.add_argument(
        "--ligand-name",
        default=None,
        help="Filter MODELs by LIGAND name; defaults to whichever appears first.",
    )
    args = parser.parse_args(argv)

    lg_text = args.lg.read_text(encoding="utf-8")
    blocks = _extract_mol_blocks(lg_text)
    if not blocks:
        print("[retrospective] no LIGAND mol-blocks found in", args.lg, file=sys.stderr)
        return 64

    truth_suppl = Chem.SDMolSupplier(str(args.truth_sdf), removeHs=False)
    truth = next((m for m in truth_suppl if m is not None), None)
    if truth is None:
        print(f"[retrospective] could not parse {args.truth_sdf}", file=sys.stderr)
        return 65

    target_name = args.ligand_name or blocks[0][1]
    rows: list[tuple[int, str, float]] = []
    for model, name, mol_block in blocks:
        if name != target_name:
            continue
        mol = Chem.MolFromMolBlock(mol_block, removeHs=False)
        if mol is None:
            continue
        rows.append((model, name, _heavy_atom_rmsd(mol, truth)))

    if not rows:
        print(
            f"[retrospective] no mol-blocks matching ligand {target_name!r}",
            file=sys.stderr,
        )
        return 66

    rows.sort(key=lambda r: r[2])
    print(f"[retrospective] target ligand = {target_name!r}; {len(rows)} models")
    print(f"{'model':>5}  {'name':<10}  RMSD(A)")
    for m, n, r in rows:
        print(f"{m:>5}  {n:<10}  {r:7.3f}")
    print(f"[retrospective] best heavy-atom RMSD = {rows[0][2]:.3f} A (model {rows[0][0]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
