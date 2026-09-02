#!/usr/bin/env bash
# Install Foldseek (static linux binary) into external/bin/foldseek.
# Idempotent.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXTERNAL="$REPO_ROOT/external"
BIN_DIR="$EXTERNAL/bin"
CACHE_DIR="$EXTERNAL/cache"
TARGET="$BIN_DIR/foldseek"

VERSION="${FOLDSEEK_VERSION:-10-941cd33}"
BUILD="${FOLDSEEK_BUILD:-avx2}"  # cluster supports AVX2; fall back to sse41 elsewhere
URL="https://github.com/steineggerlab/foldseek/releases/download/${VERSION}/foldseek-linux-${BUILD}.tar.gz"

mkdir -p "$BIN_DIR" "$CACHE_DIR"

if [[ -x "$TARGET" ]]; then
    echo "[foldseek] already present at $TARGET"
    "$TARGET" version || true
    exit 0
fi

ARCHIVE="$CACHE_DIR/foldseek-${VERSION}-${BUILD}.tar.gz"
EXTRACT_DIR="$CACHE_DIR/foldseek-${VERSION}-${BUILD}"

if [[ ! -f "$ARCHIVE" ]]; then
    echo "[foldseek] downloading $URL"
    curl -fL --output "$ARCHIVE.partial" "$URL"
    mv "$ARCHIVE.partial" "$ARCHIVE"
fi

rm -rf "$EXTRACT_DIR"
mkdir -p "$EXTRACT_DIR"
tar -xzf "$ARCHIVE" -C "$EXTRACT_DIR" --strip-components=1

cp "$EXTRACT_DIR/bin/foldseek" "$TARGET"
chmod +x "$TARGET"
echo "[foldseek] installed:"
"$TARGET" version
