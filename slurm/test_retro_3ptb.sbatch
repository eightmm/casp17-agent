#!/usr/bin/env bash
#SBATCH --job-name=casp17-retro-3ptb
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --output=logs/slurm/retro_3ptb-%j.out
#SBATCH --error=logs/slurm/retro_3ptb-%j.err

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"
mkdir -p logs/slurm
echo "[slurm] host=$(hostname) job=${SLURM_JOB_ID:-unbatched}"

TARGET=RETRO_3PTB
rm -rf "runs/$TARGET/fold" "runs/$TARGET/dock" "runs/$TARGET/score" "runs/$TARGET/submission"

echo "=== search (with template_cutoff_date 2024-01-01) ==="
.venv/bin/python -m casp17.cli search "$TARGET" --template-cutoff-date 2024-01-01 2>&1 | tail -8

echo "=== fold (boltz2 + chai1, 2 seeds, 5 samples) ==="
.venv/bin/python -m casp17.cli fold "$TARGET" \
    --models boltz2,chai1 \
    --seeds 2 --diffusion-samples 5 --msa-mode server 2>&1 | grep -v '^\s*$' | tail -20

echo "=== dock (lane B + C + DiffDock + GNINA flex) ==="
.venv/bin/python -m casp17.cli dock "$TARGET" \
    --enable-lane-c \
    --enable-diffdock --diffdock-samples 5 --diffdock-top-k 3 \
    --enable-gnina-refine --gnina-flexdist-a 4.0 --gnina-refine-top-k 3 \
    2>&1 | grep -v WARNING | grep -v 'matching pattern' | tail -20

echo "=== score (GNINA CPU auto-detect) ==="
.venv/bin/python -m casp17.cli score "$TARGET" 2>&1 | grep -v WARNING | grep -v 'matching pattern' | grep -v 'Explicit valence' | tail -10

echo "=== submit (with --enable-relax) ==="
mkdir -p submissions
.venv/bin/python -m casp17.cli submit "$TARGET" \
    --out "submissions/${TARGET}.lg" \
    --enable-relax --relax-max-iter 100 2>&1 | tail -5

echo "=== top ranked + RMSD vs truth ==="
.venv/bin/python <<'PY'
import json, numpy as np
from pathlib import Path
from rdkit import Chem
from casp17.score.superpose import superpose_receptors, transform_mol

truth = next(m for m in Chem.SDMolSupplier('data/retrospective/3PTB/truth.sdf', removeHs=False) if m is not None)
truth_xyz = np.array([truth.GetConformer().GetAtomPosition(i) for i in range(truth.GetNumAtoms())])
rk = json.loads(Path('runs/RETRO_3PTB/score/ranked.json').read_text())
rows = rk['ligands'][0]['ranked']
pose_files = {sdf.stem: sdf for sdf in Path('runs/RETRO_3PTB/dock').rglob('*.sdf')}

# fetch reference if missing
ref_pdb = Path('/tmp/3PTB.pdb')
if not ref_pdb.is_file():
    import urllib.request
    urllib.request.urlretrieve('https://files.rcsb.org/download/3PTB.pdb', '/tmp/3PTB.pdb')

from collections import defaultdict
print(f'top 10 ranked + per-pose RMSD:')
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
    print(f'  M{i:2d} {pid:40s} src={src:18s} lscore={r["lscore"]:.3f} RMSD={rmsd:.2f}A')

print('\n=== Per-lane best RMSD across ALL poses ===')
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
    print(f'  {src:25s} best: {pid:40s} RMSD={rmsd:.2f}A')

print('\n=== relax stage ===')
mf = Path('runs/RETRO_3PTB/manifest.json')
m = json.loads(mf.read_text())
relax = m.get('stages', {}).get('score.relax')
print('  score.relax:', relax)
PY
