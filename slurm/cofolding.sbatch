#!/usr/bin/env bash
#SBATCH --job-name=casp17-fold
#SBATCH --partition=6000ada
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm/cofolding-%j.out
#SBATCH --error=logs/slurm/cofolding-%j.err
# NOTE: --cpus-per-task is intentionally NOT set (project rule).
#
# Usage:
#   sbatch slurm/cofolding.sbatch <target_id> [--variant boltz2|boltz2x] [--seeds N]
#
# Resolves repo paths from this script's location, never $PATH.

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "usage: sbatch $0 <target_id> [extra args forwarded to casp17 fold]" >&2
    exit 64
fi

TARGET_ID="$1"; shift
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"

mkdir -p logs/slurm

PROJECT_PY="$REPO_ROOT/.venv/bin/python"
if [[ ! -x "$PROJECT_PY" ]]; then
    echo "[fatal] $PROJECT_PY missing — run 'make sync' first." >&2
    exit 65
fi

echo "[slurm] host=$(hostname) job=${SLURM_JOB_ID:-unbatched}"
echo "[slurm] target=$TARGET_ID extra=$*"
echo "[slurm] python=$PROJECT_PY"

"$PROJECT_PY" -m casp17.cli fold "$TARGET_ID" --models boltz2 "$@"
