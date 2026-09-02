#!/usr/bin/env bash
#SBATCH --job-name=casp17-lphase2
#SBATCH --partition=6000ada
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm/lphase2-%A_%a.out
#SBATCH --error=logs/slurm/lphase2-%A_%a.err
# NOTE: --cpus-per-task intentionally NOT set (project rule).
#
# Fan out the ligand-series phase-2 complex folds across an sbatch array. Each
# array task folds the complexes whose position %% nshards == task_id, so
# nshards MUST equal the array size.
#
# Usage:
#   sbatch --array=0-7%8 slurm/fold_phase2.sbatch L01 \
#     --specs external/cache/casp17_20260811/L01.smiles.stage2.csv \
#     --smiles-dir external/cache/casp17_20260811/smiles_l01 \
#     --receptor-fasta runs/L01/input/receptor_A.fasta \
#     --msa data/targets/L01/receptor_A.msa.csv \
#     --nshards 8

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "usage: sbatch --array=0-N slurm/fold_phase2.sbatch <supertarget> --specs CSV ... --nshards N" >&2
    exit 64
fi

TARGET="$1"; shift

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"
mkdir -p logs/slurm

PROJECT_PY="$REPO_ROOT/.venv/bin/python"
if [[ ! -x "$PROJECT_PY" ]]; then
    echo "[fatal] $PROJECT_PY missing — run 'make sync' first." >&2
    exit 65
fi

SHARD="${SLURM_ARRAY_TASK_ID:-0}"
echo "[slurm] host=$(hostname) job=${SLURM_ARRAY_JOB_ID:-x}_${SHARD} target=$TARGET extra=$*"

"$PROJECT_PY" scripts/fold_phase2_shard.py \
    --target "$TARGET" \
    --shard "$SHARD" \
    "$@"

echo "[slurm] shard $SHARD done."
