#!/usr/bin/env bash
# Fetch the wwPDB SEQRES FASTA, then keep only chains belonging to entries that
# appear in our holo entry id list (data/templates/_raw/holo_entry_ids.json).
# Idempotent: if data/templates/_raw/holo_pdb.fasta already exists, exit early.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
RAW_DIR="$REPO_ROOT/data/templates/_raw"
SEQRES_GZ="$RAW_DIR/pdb_seqres.txt.gz"
SEQRES="$RAW_DIR/pdb_seqres.txt"
HOLO_LIST="$RAW_DIR/holo_entry_ids.json"
HOLO_FASTA="$RAW_DIR/holo_pdb.fasta"
URL="${PDB_SEQRES_URL:-https://files.wwpdb.org/pub/pdb/derived_data/pdb_seqres.txt.gz}"

mkdir -p "$RAW_DIR"

if [[ -f "$HOLO_FASTA" ]] && [[ $(stat -c %s "$HOLO_FASTA") -gt 1000 ]]; then
    echo "[seqres] $HOLO_FASTA already present ($(stat -c %s "$HOLO_FASTA") bytes)"
    exit 0
fi

if [[ ! -f "$SEQRES_GZ" ]] || ! gzip -t "$SEQRES_GZ" 2>/dev/null; then
    echo "[seqres] downloading $URL"
    curl -fL --output "$SEQRES_GZ.partial" "$URL"
    gzip -t "$SEQRES_GZ.partial"
    mv "$SEQRES_GZ.partial" "$SEQRES_GZ"
fi

if [[ ! -f "$SEQRES" ]]; then
    gunzip -k "$SEQRES_GZ"
fi

if [[ ! -f "$HOLO_LIST" ]]; then
    echo "[seqres] holo_entry_ids.json missing; run scripts/install/fetch_pdb_ligand_index.py first." >&2
    exit 64
fi

echo "[seqres] filtering to holo entries"
"$REPO_ROOT/.venv/bin/python" - "$SEQRES" "$HOLO_LIST" "$HOLO_FASTA" <<'PY'
import json, sys
seqres_path, holo_list_path, out_path = sys.argv[1:4]
holo = {pid.lower() for pid in json.loads(open(holo_list_path, encoding="utf-8").read())}
total_chains = 0
holo_chains = 0
with open(seqres_path, encoding="utf-8") as fh, open(out_path, "w", encoding="utf-8") as out:
    keep = False
    pdb_id_chain = ""
    buf: list[str] = []
    def flush():
        global holo_chains
        if keep and buf:
            out.write(buf[0])
            for line in buf[1:]:
                out.write(line)
            holo_chains += 1
    for raw in fh:
        if raw.startswith(">"):
            flush()
            buf = [raw]
            total_chains += 1
            tok = raw[1:].split()[0]  # "1abc_A"
            if "_" in tok:
                pdb_id_chain = tok
                pdb_id = tok.split("_", 1)[0].lower()
                # Keep only protein chains (mol:protein); skip RNA/DNA chains.
                # SEQRES header tail tells us the chain class.
                keep = pdb_id in holo and ("mol:protein" in raw)
            else:
                keep = False
        else:
            buf.append(raw)
    flush()
print(f"[seqres] {total_chains} chains scanned, {holo_chains} holo+protein kept")
PY

echo "[seqres] done: $(stat -c %s "$HOLO_FASTA") bytes -> $HOLO_FASTA"
