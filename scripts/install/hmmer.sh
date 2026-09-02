#!/usr/bin/env bash
# Install HMMER (jackhmmer + hmmalign + phmmer) into external/bin/.
# Idempotent. Builds from the official source tarball; no system package use.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXTERNAL="$REPO_ROOT/external"
BIN_DIR="$EXTERNAL/bin"
CACHE_DIR="$EXTERNAL/cache"
SRC_DIR="$EXTERNAL/src/hmmer"

VERSION="${HMMER_VERSION:-3.4}"
URL="http://eddylab.org/software/hmmer/hmmer-${VERSION}.tar.gz"

mkdir -p "$BIN_DIR" "$CACHE_DIR" "$EXTERNAL/src"

if [[ -x "$BIN_DIR/jackhmmer" ]]; then
    echo "[hmmer] already present at $BIN_DIR/jackhmmer"
    "$BIN_DIR/jackhmmer" -h 2>&1 | head -2 || true
    exit 0
fi

ARCHIVE="$CACHE_DIR/hmmer-${VERSION}.tar.gz"
if [[ ! -f "$ARCHIVE" ]]; then
    echo "[hmmer] downloading $URL"
    curl -fL --output "$ARCHIVE.partial" "$URL"
    mv "$ARCHIVE.partial" "$ARCHIVE"
fi

rm -rf "$SRC_DIR"
mkdir -p "$SRC_DIR"
tar -xzf "$ARCHIVE" -C "$SRC_DIR" --strip-components=1

(
    cd "$SRC_DIR"
    ./configure --prefix="$EXTERNAL/.local/hmmer"
    make -j 4
    make install
)

for tool in jackhmmer hmmalign hmmsearch hmmbuild phmmer hmmscan; do
    if [[ -x "$EXTERNAL/.local/hmmer/bin/$tool" ]]; then
        ln -sf "$EXTERNAL/.local/hmmer/bin/$tool" "$BIN_DIR/$tool"
    fi
done

# esl-reformat lives in easel/miniapps/, which `make install` does not copy.
# casp17.search.msa needs it for the canonical Stockholm -> a3m conversion
# (the manual fallback drops insert-state lowercasing). Link from src/.
if [[ -x "$SRC_DIR/easel/miniapps/esl-reformat" ]]; then
    ln -sf "$SRC_DIR/easel/miniapps/esl-reformat" "$BIN_DIR/esl-reformat"
fi

echo "[hmmer] installed:"
"$BIN_DIR/jackhmmer" -h 2>&1 | head -2
echo "[hmmer] done."
