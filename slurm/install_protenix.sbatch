#!/usr/bin/env bash
#SBATCH --job-name=casp17-install-protenix
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm/install_protenix-%j.out
#SBATCH --error=logs/slurm/install_protenix-%j.err
#
# Install Protenix into external/.venvs/protenix/ on a GPU node.
#
# Usage: sbatch slurm/install_protenix.sbatch

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"
mkdir -p logs/slurm

echo "[slurm] host=$(hostname) job=${SLURM_JOB_ID:-unbatched}"
bash "$REPO_ROOT/scripts/install/protenix.sh"
"$REPO_ROOT/.venv/bin/python" -m casp17.cli doctor || true
echo "[slurm] protenix install done."
