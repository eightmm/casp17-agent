#!/usr/bin/env bash
#SBATCH --job-name=casp17-run
#SBATCH --partition=6000ada
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm/run-%j.out
#SBATCH --error=logs/slurm/run-%j.err
#
# Submit the full CASP17 pipeline (parse -> search -> fold -> dock -> score ->
# submit) for a single target. The fold stage uses Boltz-2 by default; pass a
# different cofolder via `--cofold-models`.
#
# Usage:
#   sbatch slurm/run_pipeline.sbatch data/targets/L1234/target.yaml [--preset balanced]

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "usage: sbatch $0 <target_yaml> [extra args forwarded to casp17 run]" >&2
    exit 64
fi

TARGET_YAML="$1"; shift

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"
mkdir -p logs/slurm submissions

PROJECT_PY="$REPO_ROOT/.venv/bin/python"
if [[ ! -x "$PROJECT_PY" ]]; then
    echo "[fatal] $PROJECT_PY missing — run 'make sync' first." >&2
    exit 65
fi

echo "[slurm] host=$(hostname) job=${SLURM_JOB_ID:-unbatched}"
echo "[slurm] target_yaml=$TARGET_YAML extra=$*"
echo "[slurm] python=$PROJECT_PY"

"$PROJECT_PY" -m casp17.cli run "$TARGET_YAML" "$@"

echo "[slurm] pipeline done."
