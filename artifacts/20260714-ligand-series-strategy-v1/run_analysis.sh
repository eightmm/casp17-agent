#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_DIR="$ROOT/artifacts/20260714-ligand-series-strategy-v1"
PLUGIN_ROOT="/home/jaemin/.codex/plugins/cache/codex-science/codex-science/0.1.0+codex.20260712065857"

cd "$ROOT"
{
  echo "started_at=$(date --iso-8601=seconds)"
  echo "input_sha256=screening.accepted.yaml:$({ sha256sum "$ROOT/data/targets/L01/screening.accepted.yaml" "$ROOT/data/targets/L02/screening.accepted.yaml"; } | tr '\n' ';')"
  echo "command=uv run python -c import gemmi, rdkit; print('gemmi=' + gemmi.__version__); print('rdkit=' + rdkit.__version__)"
  uv run python -c "import gemmi, rdkit; print('gemmi=' + gemmi.__version__); print('rdkit=' + rdkit.__version__)"
  echo "command=uv run python $PLUGIN_ROOT/scripts/compute_probe.py --output $RUN_DIR/compute-environment.json"
  uv run python "$PLUGIN_ROOT/scripts/compute_probe.py" --output "$RUN_DIR/compute-environment.json"
  echo "command=uv run python $RUN_DIR/analyze.py"
  uv run python "$RUN_DIR/analyze.py"
  echo "analysis_exit_code=0"
  echo "analysis_outputs=library_audit.json,receptor_audit.json,release_audit.json,l02_target_to_8rbl_mapping.tsv,l02_mapping_summary.json,candidate_panels.tsv,result.json"
  echo "completed_at=$(date --iso-8601=seconds)"
} >"$RUN_DIR/execution.log" 2>&1
