#!/usr/bin/env bash
# Download mmCIFs for every holo entry into data/templates/_raw/holo_pdb_cif/.
# Idempotent per file: existing non-empty .cif.gz files are skipped.
# Parallelism via xargs -P; default 8 workers (gentle on RCSB CDN).
#
# Usage:
#   bash scripts/install/fetch_holo_pdb_cif.sh
# Env knobs:
#   HOLO_CIF_PARALLEL  (default 8)
#   HOLO_CIF_RETRIES   (default 3)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
RAW_DIR="$REPO_ROOT/data/templates/_raw"
HOLO_LIST="$RAW_DIR/holo_entry_ids.json"
CIF_DIR="$RAW_DIR/holo_pdb_cif"
URL_LIST="$RAW_DIR/holo_pdb_cif_urls.txt"
LOG_DIR="$REPO_ROOT/logs/fetch_holo_pdb_cif"

PARALLEL="${HOLO_CIF_PARALLEL:-8}"
RETRIES="${HOLO_CIF_RETRIES:-3}"

if [[ ! -f "$HOLO_LIST" ]]; then
    echo "[cif] holo_entry_ids.json missing; run scripts/install/fetch_pdb_ligand_index.py first." >&2
    exit 64
fi

mkdir -p "$CIF_DIR" "$LOG_DIR"

echo "[cif] expanding entry list -> URL list"
"$REPO_ROOT/.venv/bin/python" - "$HOLO_LIST" "$URL_LIST" <<'PY'
import json, sys
ids = json.loads(open(sys.argv[1], encoding="utf-8").read())
with open(sys.argv[2], "w", encoding="utf-8") as out:
    for pid in ids:
        out.write(f"{pid}\n")
PY
TOTAL=$(wc -l < "$URL_LIST")
echo "[cif] target: $TOTAL entries, parallel=$PARALLEL"

LOG="$LOG_DIR/run.$(date +%Y%m%d-%H%M%S).log"

# Per-id worker: skip when file exists & non-empty, else download with retries.
xargs -a "$URL_LIST" -P "$PARALLEL" -I {} bash -c '
    pid="{}"
    out="'"$CIF_DIR"'/${pid}.cif.gz"
    if [[ -s "$out" ]]; then exit 0; fi
    url="https://files.rcsb.org/download/${pid}.cif.gz"
    for attempt in $(seq 1 '"$RETRIES"'); do
        if curl -sfL -o "${out}.partial" "$url"; then
            mv "${out}.partial" "$out"
            exit 0
        fi
        sleep $((attempt * 2))
    done
    rm -f "${out}.partial"
    echo "FAILED $pid" >&2
' 2> >(tee -a "$LOG" >&2)

DOWNLOADED=$(find "$CIF_DIR" -name '*.cif.gz' -size +0c | wc -l)
echo "[cif] done: $DOWNLOADED / $TOTAL files in $CIF_DIR"
echo "[cif] log: $LOG"
