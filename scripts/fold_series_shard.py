"""Fold one shard of a ligand-series library on a GPU node.

Splits ``target.ligands`` by ``index % nshards == shard`` and folds each ligand
with Boltz-2 (affinity head on) into the canonical per-ligand layout that
:mod:`casp17.score.binding_screen` reads:

    <runs_root>/<target_id>/fold/<variant>/series_jobs/series_L{index}/
        boltz_results_series_L{index}/predictions/series_L{index}/
            affinity_series_L{index}.json
            series_L{index}_model_0.cif ...

No manifest writes — many shards may run concurrently against one fold root
(distinct ligand indices → distinct ``series_L{index}`` subtrees, no collision).

GPU node only. Invoke via ``external/.venvs`` are resolved inside ``run_boltz``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", type=Path, required=True, help="ligand-series target YAML")
    ap.add_argument("--runs-root", type=Path, default=Path("runs"))
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--nshards", type=int, required=True)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--variant", default="boltz2", choices=["boltz2", "boltz2x"])
    ap.add_argument(
        "--msa-mode",
        default="empty",
        choices=["empty", "server", "file"],
        help="'file' requires --msa-a3m (shared receptor MSA reused for every ligand).",
    )
    ap.add_argument("--msa-a3m", type=Path, default=None, help="receptor a3m for --msa-mode file")
    ap.add_argument("--diffusion-samples", type=int, default=5)
    ap.add_argument(
        "--cofactor-ccd",
        action="append",
        default=[],
        help="CCD code(s) to co-fold as non-binder cofactors, e.g. --cofactor-ccd ZN (repeatable).",
    )
    ap.add_argument(
        "--only-index",
        action="append",
        type=int,
        default=[],
        help="Fold only these ligand indices (repeatable); overrides shard selection.",
    )
    args = ap.parse_args()

    from casp17.fold.boltz2 import Boltz2Config, prepare_series_inputs, run_boltz
    from casp17.io.target import load_target

    target = load_target(args.target)
    if target.experiment != "ligand_series":
        print(f"[fatal] {args.target} experiment={target.experiment!r}, not ligand_series", file=sys.stderr)
        return 64
    if args.msa_mode == "file" and args.msa_a3m is None:
        print("[fatal] --msa-mode file requires --msa-a3m", file=sys.stderr)
        return 64

    if args.only_index:
        wanted = set(args.only_index)
        shard_ligs = [lig for lig in target.ligands if lig.index in wanted]
    else:
        shard_ligs = [lig for lig in target.ligands if lig.index % args.nshards == args.shard]
    if not shard_ligs:
        print(f"[shard {args.shard}/{args.nshards}] no ligands assigned")
        return 0
    shard_target = target.model_copy(update={"ligands": shard_ligs})

    fold_root = args.runs_root / target.target_id / "fold" / args.variant
    msa_paths = None
    if args.msa_mode == "file":
        msa_paths = {
            ch.chain_id: args.msa_a3m for ch in target.chains if ch.molecule_type == "protein"
        }

    n_ok = n_fail = n_skip = 0
    for seed_i in range(args.seeds):
        seed_dir = fold_root if args.seeds == 1 else fold_root / f"seed_{seed_i:02d}"
        yamls = prepare_series_inputs(
            shard_target,
            seed_dir / f"series_inputs_shard{args.shard}",
            msa_paths=msa_paths,
            msa_mode=args.msa_mode,
            cofactor_ccds=tuple(args.cofactor_ccd),
        )
        cfg = Boltz2Config(
            variant=args.variant,
            msa_mode=args.msa_mode,
            seed=seed_i,
            diffusion_samples=args.diffusion_samples,
        )
        for y in yamls:
            job_dir = seed_dir / "series_jobs" / y.stem
            done = job_dir / f"boltz_results_{y.stem}" / "predictions" / y.stem / f"affinity_{y.stem}.json"
            if done.is_file():  # idempotent resume: skip already-folded ligands
                n_skip += 1
                continue
            try:
                run_boltz(input_yaml=y, out_dir=job_dir, config=cfg)
                n_ok += 1
                print(f"[shard {args.shard}] ok {y.stem} (seed {seed_i})", flush=True)
            except Exception as exc:  # one ligand failure must not abort the shard
                n_fail += 1
                print(f"[shard {args.shard}] FAIL {y.stem}: {exc}", file=sys.stderr, flush=True)

    print(f"[shard {args.shard}/{args.nshards}] done ok={n_ok} fail={n_fail} skip={n_skip} ligands={len(shard_ligs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
