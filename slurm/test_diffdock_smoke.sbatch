#!/usr/bin/env bash
#SBATCH --job-name=casp17-diffdock-smoke
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm/diffdock_smoke-%j.out
#SBATCH --error=logs/slurm/diffdock_smoke-%j.err

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"
mkdir -p logs/slurm
echo "[slurm] host=$(hostname) job=${SLURM_JOB_ID:-unbatched}"

echo "=== venv import check (GPU node) ==="
external/.venvs/diffdock/bin/python -c "
import torch, torch_scatter, torch_cluster, torch_geometric
print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
print('torch_scatter', torch_scatter.__version__)
print('torch_cluster', torch_cluster.__version__)
"

echo "=== run lane D = DiffDock on existing RETRO_3PTB ==="
rm -rf runs/RETRO_3PTB/dock/diffdock
.venv/bin/python -m casp17.cli dock RETRO_3PTB \
    --enable-diffdock --diffdock-samples 5 --diffdock-top-k 3 \
    --skip-lane-b 2>&1 | grep -v WARNING | grep -v 'matching pattern' | tail -25

echo "=== diffdock outputs ==="
find runs/RETRO_3PTB/dock/diffdock -name '*.sdf' | head -5
ls runs/RETRO_3PTB/dock/diffdock/ 2>&1 | head
