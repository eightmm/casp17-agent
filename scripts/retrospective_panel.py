#!/usr/bin/env python3
"""Run the retrospective regression panel and emit a per-category report.

Walks ``data/retrospective/panel.yaml`` (default), runs
``scripts/retrospective_compare.py`` per target, aggregates pass rates by
category, and prints a Markdown table + JSON summary.

Usage::

    uv run python scripts/retrospective_panel.py \
        [--panel data/retrospective/panel.yaml] \
        [--lg-root submissions] \
        [--json-out runs/retrospective_panel.json] \
        [--category covalent]

Each panel entry assumes the LG submission lives at
``<lg-root>/<target_id>.lg``. Run the pipeline against every target before
invoking this script (e.g. with ``casp17 run`` for each).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from io import StringIO
from pathlib import Path

from rdkit import Chem

from casp17.retrospective.panel import (
    PanelComparison,
    PanelTarget,
    load_panel,
    summarize_comparisons,
)


def _extract_mol_blocks(lg_text: str) -> list[tuple[int, str, str]]:
    """Reuse the parser from ``scripts.retrospective_compare`` (inlined to avoid
    importing a script-style module at runtime)."""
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
            in_mol = True
            waiting_for_block = False
        if in_mol:
            buf.write(line + "\n")
            if line.strip() == "M  END":
                out.append((current_model, current_ligand, buf.getvalue()))
                in_mol = False
    return out


def _heavy_atom_rmsd(a: Chem.Mol, b: Chem.Mol) -> float:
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


def _compare_one(target: PanelTarget, lg_root: Path) -> PanelComparison:
    lg_path = lg_root / f"{target.target_id}.lg"
    if not lg_path.is_file():
        return PanelComparison(
            target=target, best_rmsd_a=None, n_models=0, passed=False,
            error=f"missing LG: {lg_path}",
        )
    if not target.truth_sdf.is_file():
        return PanelComparison(
            target=target, best_rmsd_a=None, n_models=0, passed=False,
            error=f"missing truth SDF: {target.truth_sdf}",
        )
    blocks = _extract_mol_blocks(lg_path.read_text(encoding="utf-8"))
    if not blocks:
        return PanelComparison(
            target=target, best_rmsd_a=None, n_models=0, passed=False,
            error="no LIGAND mol-blocks parsed",
        )
    truth_suppl = Chem.SDMolSupplier(str(target.truth_sdf), removeHs=False)
    truth = next((m for m in truth_suppl if m is not None), None)
    if truth is None:
        return PanelComparison(
            target=target, best_rmsd_a=None, n_models=0, passed=False,
            error=f"could not parse truth SDF: {target.truth_sdf}",
        )
    rmsds: list[float] = []
    for _model, _name, mol_block in blocks:
        mol = Chem.MolFromMolBlock(mol_block, removeHs=False)
        if mol is None:
            continue
        rmsds.append(_heavy_atom_rmsd(mol, truth))
    if not rmsds:
        return PanelComparison(
            target=target, best_rmsd_a=None, n_models=0, passed=False,
            error="no comparable mol-blocks",
        )
    best = min(rmsds)
    return PanelComparison(
        target=target,
        best_rmsd_a=best,
        n_models=len(rmsds),
        passed=best <= target.rmsd_pass_threshold_a,
    )


def _print_markdown(rows: list[PanelComparison]) -> None:
    print("| target_id | category | best_rmsd_a | n_models | pass | notes |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        rmsd = f"{r.best_rmsd_a:.3f}" if r.best_rmsd_a is not None else "—"
        passed = "✓" if r.passed else "✗"
        note = r.error or (r.target.notes or "")
        print(
            f"| {r.target.target_id} | {r.target.category} | "
            f"{rmsd} | {r.n_models} | {passed} | {note} |"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=Path("data/retrospective/panel.yaml"))
    parser.add_argument("--lg-root", type=Path, default=Path("submissions"))
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument(
        "--category", default=None, help="Restrict to a single category."
    )
    args = parser.parse_args(argv)

    panel = load_panel(args.panel).filter(category=args.category)
    if not panel.targets:
        print(
            f"[panel] no targets in {args.panel}"
            + (f" matching category={args.category}" if args.category else ""),
            file=sys.stderr,
        )
        return 0  # empty panel is valid (CI smoke before targets are staged)

    rows = [_compare_one(t, args.lg_root) for t in panel.targets]
    _print_markdown(rows)
    summary = summarize_comparisons(rows)
    print()
    print(f"[panel] {summary['n_passed']}/{summary['n_total']} passed overall")
    for cat, body in summary["by_category"].items():  # type: ignore[union-attr]
        print(
            f"  {cat:<10} {body['n_passed']}/{body['n_total']} passed  "
            f"median_rmsd={body['median_rmsd_a']}"
        )
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "summary": summary,
                    "rows": [
                        {
                            "target_id": r.target.target_id,
                            "category": r.target.category,
                            "best_rmsd_a": r.best_rmsd_a,
                            "n_models": r.n_models,
                            "passed": r.passed,
                            "error": r.error,
                        }
                        for r in rows
                    ],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    failed = [r for r in rows if not r.passed and r.error is None]
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
