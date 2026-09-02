#!/usr/bin/env bash
#SBATCH --job-name=casp17-lseries
#SBATCH --partition=6000ada
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm/lseries-%A_%a.out
#SBATCH --error=logs/slurm/lseries-%A_%a.err
# NOTE: --cpus-per-task intentionally NOT set (project rule).
#
# Fan out a ligand-series library fold across an sbatch array. Each array task
# folds the shard (index %% nshards == task_id). nshards MUST equal the array size.
#
# Usage:
#   sbatch --array=0-15%16 slurm/fold_series.sbatch \
#     data/targets/L01/screening.accepted.yaml --nshards 16 [--msa-mode empty|file --msa-a3m PATH]

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "usage: sbatch --array=0-N slurm/fold_series.sbatch <target_yaml> --nshards N [extra]" >&2
    exit 64
fi

TARGET_YAML="$1"; shift

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"
mkdir -p logs/slurm

PROJECT_PY="$REPO_ROOT/.venv/bin/python"
if [[ ! -x "$PROJECT_PY" ]]; then
    echo "[fatal] $PROJECT_PY missing — run 'make sync' first." >&2
    exit 65
fi

SHARD="${SLURM_ARRAY_TASK_ID:-0}"
echo "[slurm] host=$(hostname) job=${SLURM_ARRAY_JOB_ID:-x}_${SHARD} target=$TARGET_YAML extra=$*"

"$PROJECT_PY" scripts/fold_series_shard.py \
    --target "$TARGET_YAML" \
    --shard "$SHARD" \
    "$@"

echo "[slurm] shard $SHARD done."
