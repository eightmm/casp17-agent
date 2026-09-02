#!/usr/bin/env bash
#SBATCH --job-name=casp17-install-boltz
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm/install_boltz-%j.out
#SBATCH --error=logs/slurm/install_boltz-%j.err
#
# Install Boltz-2 into external/.venvs/boltz/ on a GPU node so the torch +
# cuequivariance wheels resolve against CUDA at install time. Idempotent.
#
# Usage:
#   sbatch slurm/install_boltz.sbatch

set -euo pipefail

# SLURM may copy the script to a spool dir; resolve repo root from
# SLURM_SUBMIT_DIR (the directory where ``sbatch`` was invoked) instead.
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"
mkdir -p logs/slurm

echo "[slurm] host=$(hostname) job=${SLURM_JOB_ID:-unbatched}"
echo "[slurm] running scripts/install/boltz.sh"

bash "$REPO_ROOT/scripts/install/boltz.sh"

echo "[slurm] doctor sanity"
"$REPO_ROOT/.venv/bin/python" -m casp17.cli doctor || true

echo "[slurm] boltz install done."
