"""Leave-one-donor-out scoring of an ordered-solvent consensus.

Hold out one solvent donor, rebuild the consensus from the rest, and score the
prediction against the held-out donor's own solvent. That is the only honest
answer we can get before the assessors publish theirs: it measures whether a
change to the donor set or the weighting actually transfers to a structure the
consensus never saw.

Precision and recall are reported per species and per model size, because the
prediction is a ranked list and the assessors' cut is unknown — a change that
helps at 500 sites can hurt at 100.

CPU only.

Usage::

    .venv/bin/python scripts/solvent_loo.py \
        --template data/targets/R2386/template.pdb \
        --donors-file data/targets/R2386/solvent_donors.txt \
        --holdout 3G78 --holdout 3IGI --holdout 5J01 \
        --json runs/R2386/solvent/loo_v2.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Hit radius for calling a predicted site the same site as an observed one.
# 1.0 A is roughly the coordinate error of an ordered water at 2.8 A resolution;
# 1.5 A is reported alongside so the verdict does not hinge on the cut.
TOLERANCES_A = (1.0, 1.5)
#: Prefix sizes of the ranked list to score at.
CUTS = (100, 250, 500, 1000)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--template", type=Path, required=True)
    ap.add_argument("--donors-file", type=Path, required=True)
    ap.add_argument("--scaffold-donor", action="append", default=None)
    ap.add_argument(
        "--holdout",
        action="append",
        default=[],
        help="Donor to hold out (repeatable). Default: every donor carrying water.",
    )
    ap.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="Donor removed from the consensus pool for every hold-out (repeatable). "
        "Use to simulate the target having no near-twin donor.",
    )
    ap.add_argument("--cif-dir", type=Path, default=Path("data/templates/_raw/holo_pdb_cif"))
    ap.add_argument(
        "--target-method",
        default=None,
        help="Experimental method of the target (e.g. 'ELECTRON MICROSCOPY'); donors "
        "from another family are discounted in the consensus weighting.",
    )
    ap.add_argument("--json", type=Path, default=None, help="Write the full result table here.")
    ap.add_argument("--label", default="", help="Free-text label recorded in the JSON.")
    args = ap.parse_args()

    import gemmi

    from casp17.solvent.consensus import apply_geometry_filter, cluster_sites
    from casp17.solvent.model import graft_scaffold, load_template
    from casp17.solvent.select import R2386_NON_CORE, expand_ranges, rank_sites
    from casp17.solvent.transfer import transfer_solvent

    def cif(pdb_id: str) -> Path:
        as_path = Path(pdb_id)
        if as_path.is_file():
            return as_path
        for candidate in (
            args.cif_dir / f"{pdb_id.upper()}.cif.gz",
            args.cif_dir / f"{pdb_id.lower()}.cif.gz",
        ):
            if candidate.is_file():
                return candidate
        raise SystemExit(f"{pdb_id}: no mmCIF under {args.cif_dir}")

    donor_ids = [
        token.strip().upper()
        for token in args.donors_file.read_text(encoding="utf-8").replace(",", "\n").split()
        if token.strip()
    ]

    scaffold_donors = args.scaffold_donor or ["9C6I"]
    entries = load_template(args.template)
    grafts: list[tuple[str, gemmi.Structure]] = []
    for pdb_id in scaffold_donors:
        structure = gemmi.read_structure(str(cif(pdb_id)))
        structure.setup_entities()
        structure.remove_alternative_conformations()
        grafts.append((pdb_id.upper(), structure))
    atom_block, coverage = graft_scaffold(entries, grafts)
    scaffold = gemmi.read_pdb_string(atom_block)
    scaffold.setup_entities()
    print(
        f"[scaffold] {coverage.n_modelled}/{coverage.n_residues} residues from "
        f"{', '.join(coverage.donors_used)}",
        flush=True,
    )

    # Transfer once per donor; the hold-out loop then just re-partitions.
    sites_by_donor: dict[str, list] = {}
    for pdb_id in donor_ids:
        donor_sites, report = transfer_solvent(cif(pdb_id), scaffold=scaffold, donor_id=pdb_id)
        sites_by_donor[report.donor] = donor_sites
        print(f"[donor] {report.donor} res={report.resolution} {report.n_by_species}", flush=True)

    holdouts = args.holdout or [
        d for d, s in sites_by_donor.items() if any(x.species == "HOH" for x in s)
    ]
    ignored = expand_ranges(R2386_NON_CORE)

    rows: list[dict[str, object]] = []
    for held in holdouts:
        truth = sites_by_donor.get(held.upper())
        if not truth:
            print(f"[skip] {held}: no solvent to score against", file=sys.stderr)
            continue
        blocked = {held.upper(), *(e.upper() for e in args.exclude)}
        pool = [s for donor, group in sites_by_donor.items() if donor not in blocked for s in group]
        kept, _ = apply_geometry_filter(
            cluster_sites(pool, target_method=args.target_method), scaffold
        )
        ranked = rank_sites(kept, ignored)

        by_species_truth: dict[str, list] = {}
        for site in truth:
            by_species_truth.setdefault(site.species, []).append(site)

        for cut in CUTS:
            prefix = ranked[:cut]
            for species in sorted({*by_species_truth, *(c.species for c in prefix)}):
                observed = by_species_truth.get(species, [])
                predicted = [c for c in prefix if c.species == species]
                for tol in TOLERANCES_A:
                    hits = _match(predicted, observed, tol)
                    rows.append(
                        {
                            "holdout": held.upper(),
                            "cut": cut,
                            "species": species,
                            "tolerance_a": tol,
                            "n_predicted": len(predicted),
                            "n_observed": len(observed),
                            "n_hit": hits,
                            "precision": round(hits / len(predicted), 4) if predicted else 0.0,
                            "recall": round(hits / len(observed), 4) if observed else 0.0,
                        }
                    )

    _print_table(rows)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(
                {
                    "label": args.label,
                    "target_method": args.target_method,
                    "donors": donor_ids,
                    "scaffold_donors": scaffold_donors,
                    "holdouts": [h.upper() for h in holdouts],
                    "tolerances_a": list(TOLERANCES_A),
                    "rows": rows,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"[json] {args.json}")
    return 0


def _match(predicted: list, observed: list, tolerance_a: float) -> int:
    """Greedy one-to-one matching: each observed site can absorb one prediction."""
    used = [False] * len(observed)
    hits = 0
    for cluster in predicted:
        best = -1
        best_d = tolerance_a
        for i, site in enumerate(observed):
            if used[i]:
                continue
            d = (
                (cluster.x - site.x) ** 2 + (cluster.y - site.y) ** 2 + (cluster.z - site.z) ** 2
            ) ** 0.5
            if d <= best_d:
                best_d = d
                best = i
        if best >= 0:
            used[best] = True
            hits += 1
    return hits


def _print_table(rows: list[dict[str, object]]) -> None:
    print(f"\n{'holdout':8} {'cut':>5} {'species':7} {'tol':>4} "
          f"{'pred':>5} {'obs':>5} {'hit':>4} {'prec':>6} {'rec':>6}")
    for row in rows:
        print(
            f"{row['holdout']:8} {row['cut']:5} {row['species']:7} {row['tolerance_a']:4} "
            f"{row['n_predicted']:5} {row['n_observed']:5} {row['n_hit']:4} "
            f"{row['precision']:6.3f} {row['recall']:6.3f}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
