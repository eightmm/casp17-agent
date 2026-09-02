"""GNINA CNN rescoring of ligand-series cofolded poses (CPU, master-node safe).

For each screening ligand: locate its Boltz ``model_0`` CIF, split into receptor
PDB + ligand SDF (``extract_cofolded_pose``), run ``gnina --score_only --cpu`` and
record ``CNNscore`` (a physics/CNN binding-pose probability, orthogonal to Boltz's
affinity head). Writes ``{index: cnn_score}`` JSON consumed by the stage-1 blend.

Runs on CPU (``--cpu``) so it needs no GPU / SLURM / job quota — parallelised across
worker processes on the master node.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# Pin math-library threads to 1 so each gnina worker stays ~1 core (the shared
# node auto-kills processes that fan out over too many cores). Set before any
# worker/gnina spawns so children inherit.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"


def _rescore_one(idx: int, name: str, smiles: str, fold_root: str, work: str) -> tuple[int, float | None]:
    from casp17.fold.extract import extract_cofolded_pose
    from casp17.score.gnina_rescore import score_pose

    stem = f"series_L{idx}"
    cifs = list(Path(fold_root).rglob(f"{stem}_model_0.cif"))
    if not cifs:
        return idx, None
    wd = Path(work) / f"L{idx}"
    wd.mkdir(parents=True, exist_ok=True)
    try:
        pose = extract_cofolded_pose(
            cifs[0], ligand_index=idx, ligand_name=name, ligand_smiles=smiles,
            out_dir=wd, pose_id=f"gnina_{idx}", model_index=0,
        )
        gs = score_pose(
            receptor_pdb=pose.receptor_pdb_path, ligand_path=pose.sdf_path, cpu=True, timeout=600.0
        )
        return idx, gs.cnn_score
    except Exception as exc:  # one pose failing must not abort the sweep
        print(f"[gnina] L{idx} FAIL: {exc}", flush=True)
        return idx, None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", type=Path, required=True, help="ligand-series screening YAML")
    ap.add_argument("--runs-root", type=Path, default=Path("runs"))
    ap.add_argument("--fold-root", type=Path, default=None, help="default runs/<id>/fold/boltz2")
    ap.add_argument("--out", type=Path, default=None, help="default runs/<id>/score/gnina_cnn.json")
    ap.add_argument("--workers", type=int, default=8)  # <=8 cores (1 gnina thread each)
    args = ap.parse_args()

    from casp17.io.target import load_target

    target = load_target(args.target)
    run_dir = args.runs_root / target.target_id
    fold_root = args.fold_root or run_dir / "fold" / "boltz2"
    out = args.out or run_dir / "score" / "gnina_cnn.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    work = run_dir / "score" / "_gnina_scratch"

    # Resume: keep scores already recorded (survives a kill/teardown mid-sweep).
    scores: dict[str, float | None] = {}
    if out.is_file():
        scores = json.loads(out.read_text(encoding="utf-8"))
    todo = [lig for lig in target.ligands if str(lig.index) not in scores]
    jobs = [(lig.index, lig.name, lig.smiles, str(fold_root), str(work)) for lig in todo]
    print(f"[gnina] {len(scores)} already done, {len(jobs)} to rescore (workers={args.workers})", flush=True)

    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_rescore_one, *j) for j in jobs]
        for fut in as_completed(futs):
            idx, cnn = fut.result()
            scores[str(idx)] = cnn
            done += 1
            if done % 100 == 0:  # periodic checkpoint so progress persists
                out.write_text(json.dumps(scores, indent=2), encoding="utf-8")
                print(f"[gnina] {done}/{len(jobs)} rescored (checkpointed)", flush=True)

    n_ok = sum(1 for v in scores.values() if v is not None)
    out.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(f"[gnina] wrote {out}: {n_ok}/{len(scores)} with CNNscore", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
