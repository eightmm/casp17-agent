#!/usr/bin/env bash
# Install the GNINA static binary into external/bin/gnina.
# Idempotent.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXTERNAL="$REPO_ROOT/external"
BIN_DIR="$EXTERNAL/bin"
CACHE_DIR="$EXTERNAL/cache"
TARGET="$BIN_DIR/gnina"

VERSION="${GNINA_VERSION:-1.3}"
URL="https://github.com/gnina/gnina/releases/download/v${VERSION}/gnina"

mkdir -p "$BIN_DIR" "$CACHE_DIR"

if [[ -x "$TARGET" ]]; then
    echo "[gnina] already present at $TARGET"
    "$TARGET" --version 2>&1 | head -2 || true
    exit 0
fi

echo "[gnina] downloading $URL"
curl -fL --output "$CACHE_DIR/gnina.partial" "$URL"
mv "$CACHE_DIR/gnina.partial" "$TARGET"
chmod +x "$TARGET"

echo "[gnina] installed:"
"$TARGET" --version 2>&1 | head -2 || true
echo "[gnina] done."
