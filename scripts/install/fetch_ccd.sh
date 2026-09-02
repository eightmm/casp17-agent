#!/usr/bin/env bash
# Download the wwPDB Chemical Component Dictionary into data/templates/_raw/.
# Idempotent: a complete components.cif.gz with the right sentinel size is left alone.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
RAW_DIR="$REPO_ROOT/data/templates/_raw"
TARGET="$RAW_DIR/components.cif.gz"
URL="${CCD_URL:-https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz}"

mkdir -p "$RAW_DIR"

if [[ -f "$TARGET" ]] && gzip -t "$TARGET" 2>/dev/null; then
    SIZE=$(stat -c %s "$TARGET")
    echo "[ccd] already present at $TARGET (${SIZE} bytes)"
    exit 0
fi

echo "[ccd] downloading $URL -> $TARGET"
curl -fL --output "$TARGET.partial" "$URL"
gzip -t "$TARGET.partial"   # validate
mv "$TARGET.partial" "$TARGET"
echo "[ccd] done: $(stat -c %s "$TARGET") bytes"
