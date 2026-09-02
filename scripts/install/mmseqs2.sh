#!/usr/bin/env bash
# Install MMseqs2 (static linux binary) into external/bin/mmseqs.
# Idempotent: re-running is a no-op once the binary is in place.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXTERNAL="$REPO_ROOT/external"
BIN_DIR="$EXTERNAL/bin"
CACHE_DIR="$EXTERNAL/cache"
TARGET="$BIN_DIR/mmseqs"

VERSION="${MMSEQS_VERSION:-18-8cc5c}"  # https://github.com/soedinglab/MMseqs2/releases
BUILD="${MMSEQS_BUILD:-avx2}"           # cluster nodes support AVX2; override to sse41 if not
URL="https://github.com/soedinglab/MMseqs2/releases/download/${VERSION}/mmseqs-linux-${BUILD}.tar.gz"

mkdir -p "$BIN_DIR" "$CACHE_DIR"

if [[ -x "$TARGET" ]]; then
    echo "[mmseqs2] already present at $TARGET"
    "$TARGET" version || true
    exit 0
fi

ARCHIVE="$CACHE_DIR/mmseqs-${VERSION}-${BUILD}.tar.gz"
EXTRACT_DIR="$CACHE_DIR/mmseqs-${VERSION}-${BUILD}"

if [[ ! -f "$ARCHIVE" ]]; then
    echo "[mmseqs2] downloading $URL"
    curl -fL --output "$ARCHIVE.partial" "$URL"
    mv "$ARCHIVE.partial" "$ARCHIVE"
fi

rm -rf "$EXTRACT_DIR"
mkdir -p "$EXTRACT_DIR"
tar -xzf "$ARCHIVE" -C "$EXTRACT_DIR" --strip-components=1

cp "$EXTRACT_DIR/bin/mmseqs" "$TARGET"
chmod +x "$TARGET"
echo "[mmseqs2] installed:"
"$TARGET" version
