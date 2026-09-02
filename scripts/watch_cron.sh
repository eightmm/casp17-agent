#!/usr/bin/env bash
# Daily watcher tick: detect + intake + dispatch new ligand targets, then
# reconcile any finished jobs. Runs on the master node (CPU only; GPU work is
# dispatched to SLURM by `casp17 watch`). Never POSTs — submission stays gated.
#
# Crontab (CASP targets release 09:30 PDT == 01:30 KST; tick at 02:00 KST):
#   0 17 * * * /home/jaemin/project/CASP17_own/scripts/watch_cron.sh   # 17:00 UTC
#
# Reconcile is cheap; run it a few times a day to pick up finished folds. It also
# spawns the advisory pose/binding-site validation agent on ready LGs and surfaces
# its verdict on a later tick (advisory only — never gates submission):
#   30 */4 * * * /home/jaemin/project/CASP17_own/scripts/watch_cron.sh reconcile
set -euo pipefail

# cron runs with a minimal PATH that lacks ~/.local/bin, so `uv` is not found.
export PATH="$HOME/.local/bin:$PATH"

REPO="/home/jaemin/project/CASP17_own"
cd "$REPO"

LOG_DIR="$REPO/logs/watch"
mkdir -p "$LOG_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"

MODE="${1:-tick}"
if [ "$MODE" = "reconcile" ]; then
    uv run casp17 watch-reconcile >>"$LOG_DIR/reconcile-$STAMP.log" 2>&1
else
    uv run casp17 watch >>"$LOG_DIR/watch-$STAMP.log" 2>&1
    uv run casp17 watch-reconcile >>"$LOG_DIR/reconcile-$STAMP.log" 2>&1
fi
