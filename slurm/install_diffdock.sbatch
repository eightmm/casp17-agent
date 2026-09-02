#!/usr/bin/env bash
#SBATCH --job-name=casp17-install-diffdock
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm/install_diffdock-%j.out
#SBATCH --error=logs/slurm/install_diffdock-%j.err
#
# Install DiffDock-L into external/.venvs/diffdock/ on a GPU node so torch +
# torch-geometric + esm pin against CUDA at install time.
#
# Usage: sbatch slurm/install_diffdock.sbatch

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"
mkdir -p logs/slurm

echo "[slurm] host=$(hostname) job=${SLURM_JOB_ID:-unbatched}"
bash "$REPO_ROOT/scripts/install/diffdock.sh"
"$REPO_ROOT/.venv/bin/python" -m casp17.cli doctor || true
echo "[slurm] diffdock install done."
