"""Fold one shard of the ligand-series phase-2 complexes on a GPU node.

Phase 2 (organizer news 2026-08-07) asks for the coordinates of each revealed
receptor-binder complex *as crystallised*: every stoichiometric copy of the
fragment plus the receptor's constitutive cofactor. So this re-folds each
complex whole rather than reusing the stage-1 single-ligand screening folds,
which carried neither the extra copies nor the cofactor and ran without an MSA.

Layout, one job per CASP target id::

    <runs_root>/<supertarget>/fold/<variant>/phase2_inputs/<casp_id>.yaml
    <runs_root>/<supertarget>/fold/<variant>/phase2_jobs/<casp_id>/
        boltz_results_<casp_id>/predictions/<casp_id>/<casp_id>_model_0.cif ...

No manifest writes — shards run concurrently against one fold root and never
share a job directory.

GPU node only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", required=True, help="supertarget id, e.g. L01")
    ap.add_argument("--specs", type=Path, required=True, help="L0x.smiles.stage2.csv")
    ap.add_argument(
        "--smiles-dir",
        type=Path,
        default=None,
        help="Directory of the organizers' <casp_id>.smiles.txt files; when given, the "
        "CSV expansion is verified against them before anything is folded.",
    )
    ap.add_argument("--receptor-fasta", type=Path, required=True)
    ap.add_argument("--msa", type=Path, default=None, help="Boltz MSA file (.csv/.a3m) for the receptor")
    ap.add_argument("--runs-root", type=Path, default=Path("runs"))
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--nshards", type=int, required=True)
    ap.add_argument("--variant", default="boltz2", choices=["boltz2", "boltz2x"])
    ap.add_argument("--diffusion-samples", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--only",
        action="append",
        default=[],
        help="Fold only these CASP ids (repeatable); overrides shard selection.",
    )
    args = ap.parse_args()

    from casp17.fold.boltz2 import Boltz2Config, prepare_phase2_inputs, run_boltz
    from casp17.io.series_spec import load_complex_specs

    specs = load_complex_specs(args.specs, smiles_dir=args.smiles_dir)
    if args.only:
        wanted = set(args.only)
        specs = [s for s in specs if s.casp_id in wanted]
    else:
        specs = [s for i, s in enumerate(specs) if i % args.nshards == args.shard]
    if not specs:
        print(f"[shard {args.shard}/{args.nshards}] no complexes assigned")
        return 0

    lines = args.receptor_fasta.read_text(encoding="utf-8").splitlines()
    sequence = "".join(line.strip() for line in lines if not line.startswith(">"))
    if not sequence:
        print(f"[fatal] no sequence in {args.receptor_fasta}", file=sys.stderr)
        return 64

    fold_root = args.runs_root / args.target / "fold" / args.variant
    yamls = prepare_phase2_inputs(
        specs,
        fold_root / "phase2_inputs",
        receptor_sequence=sequence,
        msa_path=args.msa,
    )
    cfg = Boltz2Config(
        variant=args.variant,
        msa_mode="file" if args.msa is not None else "empty",
        seed=args.seed,
        diffusion_samples=args.diffusion_samples,
    )

    n_ok = n_fail = n_skip = 0
    for yaml_path in yamls:
        stem = yaml_path.stem
        job_dir = fold_root / "phase2_jobs" / stem
        done = (
            job_dir
            / f"boltz_results_{stem}"
            / "predictions"
            / stem
            / f"confidence_{stem}_model_0.json"
        )
        if done.is_file():  # idempotent resume
            n_skip += 1
            continue
        try:
            run_boltz(input_yaml=yaml_path, out_dir=job_dir, config=cfg)
            n_ok += 1
            print(f"[shard {args.shard}] ok {stem}", flush=True)
        except Exception as exc:  # one complex must not abort the shard
            n_fail += 1
            print(f"[shard {args.shard}] FAIL {stem}: {exc}", file=sys.stderr, flush=True)

    print(
        f"[shard {args.shard}/{args.nshards}] done ok={n_ok} fail={n_fail} "
        f"skip={n_skip} complexes={len(specs)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
