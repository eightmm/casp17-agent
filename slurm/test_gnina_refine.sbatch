#!/usr/bin/env bash
#SBATCH --job-name=casp17-test-gninaflex
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm/test_gninaflex-%j.out
#SBATCH --error=logs/slurm/test_gninaflex-%j.err

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"
mkdir -p logs/slurm
echo "[slurm] host=$(hostname) job=${SLURM_JOB_ID:-unbatched}"

echo "=== run gnina refine over existing RETRO_1STP Vina poses ==="
.venv/bin/python - <<'PY'
import json
from pathlib import Path
from casp17.dock.gnina_refine import (
    GninaRefineConfig, run_gnina_refine_lane, write_refine_manifest
)
from casp17.dock.lane_c import VinaPoseRecord
from casp17.io.target import Target

run = Path("runs/RETRO_1STP")
target = Target.model_validate_json((run / "input/target.json").read_text())
vina_json = json.loads((run / "dock/vina/poses.json").read_text())
seeds = []
for e in vina_json["poses"]:
    base = run / "dock/vina"
    sdf = base / e["sdf"]
    rec = base / e["receptor_pdb"]
    if sdf.is_file() and rec.is_file():
        seeds.append(VinaPoseRecord(
            pose_id=e["pose_id"], sdf_path=sdf, receptor_pdb_path=rec,
            ligand_index=e["ligand_index"], ligand_name=e["ligand_name"],
            pocket_rank=e.get("pocket_rank", 0),
            affinity_kcal_mol=e.get("affinity_kcal_mol", 0.0),
            kd_nm=e.get("kd_nm", 0.0),
            mode=e.get("mode", 1),
            microstate_label=e.get("microstate_label", "original"),
        ))
print(f"seeds: {len(seeds)}")

out = run / "dock/gnina_refine"
import shutil
shutil.rmtree(out, ignore_errors=True)
refined = run_gnina_refine_lane(
    seed_poses=seeds,
    out_dir=out,
    config=GninaRefineConfig(flexdist_a=4.0, cnn_scoring="rescore"),
    keep_top_per_ligand=8,
)
write_refine_manifest(out / "poses.json", refined)
print(f"refined: {len(refined)}")
for r in refined[:5]:
    print(f"  {r.pose_id} cnn={r.cnn_score} aff={r.affinity_kcal_mol}")
PY

echo "=== rescore ==="
.venv/bin/python -m casp17.cli score RETRO_1STP 2>&1 | grep -v WARNING | grep -v 'matching pattern' | grep -v 'Explicit valence' | tail -10

echo "=== top 10 ranked + RMSD vs truth (post receptor-align) ==="
.venv/bin/python <<'PY'
import json, numpy as np
from pathlib import Path
from rdkit import Chem
from casp17.score.superpose import superpose_receptors, transform_mol

truth = next(m for m in Chem.SDMolSupplier('data/retrospective/1STP/truth.sdf', removeHs=False) if m is not None)
truth_xyz = np.array([truth.GetConformer().GetAtomPosition(i) for i in range(truth.GetNumAtoms())])
rk = json.loads(Path('runs/RETRO_1STP/score/ranked.json').read_text())
rows = rk['ligands'][0]['ranked']
pose_files = {sdf.stem: sdf for sdf in Path('runs/RETRO_1STP/dock').rglob('*.sdf')}
ref_pdb = Path('/tmp/1STP.pdb')

# fetch reference if missing
if not ref_pdb.is_file():
    import urllib.request
    urllib.request.urlretrieve('https://files.rcsb.org/download/1STP.pdb', '/tmp/1STP.pdb')

print('top 10 ranked + per-pose RMSD:')
for i, r in enumerate(rows[:10], 1):
    pid = r['pose_id']
    sdf = pose_files.get(pid)
    if not sdf: continue
    rec = sdf.with_name(sdf.stem + '.receptor.pdb')
    if not rec.is_file(): continue
    try: T = superpose_receptors(rec, ref_pdb)
    except Exception: continue
    mol = next(m for m in Chem.SDMolSupplier(str(sdf), removeHs=False) if m is not None)
    aligned = transform_mol(mol, T)
    pred_xyz = np.array([aligned.GetConformer().GetAtomPosition(j) for j in range(aligned.GetNumAtoms())])
    n = min(len(pred_xyz), len(truth_xyz))
    rmsd = np.sqrt(((pred_xyz[:n] - truth_xyz[:n])**2).sum(axis=1).mean())
    src = pid.split('_',1)[0]
    print(f'  M{i:2d} {pid:35s} src={src:18s} lscore={r["lscore"]:.3f} RMSD={rmsd:.2f}A')

print('\n=== Per-lane best RMSD across ALL poses ===')
from collections import defaultdict
lane_best = defaultdict(lambda: (None, 999.))
for pid, sdf in pose_files.items():
    rec = sdf.with_name(sdf.stem + '.receptor.pdb')
    if not rec.is_file(): continue
    try: T = superpose_receptors(rec, ref_pdb)
    except Exception: continue
    mol = next(m for m in Chem.SDMolSupplier(str(sdf), removeHs=False) if m is not None)
    if mol is None: continue
    aligned = transform_mol(mol, T)
    pred_xyz = np.array([aligned.GetConformer().GetAtomPosition(j) for j in range(aligned.GetNumAtoms())])
    n = min(len(pred_xyz), len(truth_xyz))
    rmsd = float(np.sqrt(((pred_xyz[:n] - truth_xyz[:n])**2).sum(axis=1).mean()))
    src = pid.split('_',1)[0]
    if rmsd < lane_best[src][1]:
        lane_best[src] = (pid, rmsd)
for src in sorted(lane_best):
    pid, rmsd = lane_best[src]
    print(f'  {src:25s} best: {pid:35s} RMSD={rmsd:.2f}A')
PY
