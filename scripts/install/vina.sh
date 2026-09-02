#!/usr/bin/env bash
# Install AutoDock Vina (static linux binary) into external/bin/vina.
# Idempotent: re-running is a no-op once the binary is in place.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXTERNAL="$REPO_ROOT/external"
BIN_DIR="$EXTERNAL/bin"
CACHE_DIR="$EXTERNAL/cache"
TARGET="$BIN_DIR/vina"

VERSION="${VINA_VERSION:-1.2.7}"
ASSET="${VINA_ASSET:-vina_${VERSION}_linux_x86_64}"
URL="https://github.com/ccsb-scripps/AutoDock-Vina/releases/download/v${VERSION}/${ASSET}"

mkdir -p "$BIN_DIR" "$CACHE_DIR"

if [[ -x "$TARGET" ]]; then
    echo "[vina] already present at $TARGET"
    "$TARGET" --version || true
    exit 0
fi

DOWNLOAD="$CACHE_DIR/${ASSET}"
if [[ ! -f "$DOWNLOAD" ]]; then
    echo "[vina] downloading $URL"
    curl -fL --output "$DOWNLOAD.partial" "$URL"
    mv "$DOWNLOAD.partial" "$DOWNLOAD"
fi

cp "$DOWNLOAD" "$TARGET"
chmod +x "$TARGET"
echo "[vina] installed:"
"$TARGET" --version
