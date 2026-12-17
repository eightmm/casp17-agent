#!/usr/bin/env bash
# Install Eclipse Temurin JDK 21 (LTS) into external/jdk/ + symlink java.
# P2Rank's wrapper resolves `java` from PATH; this puts a portable JDK in
# external/bin/ so the repo stays self-contained after rsync to a fresh host.
# Idempotent: rerun is a no-op when external/jdk/bin/java is present.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXTERNAL="$REPO_ROOT/external"
BIN_DIR="$EXTERNAL/bin"
CACHE_DIR="$EXTERNAL/cache"
JDK_DIR="$EXTERNAL/jdk"

# Pin to a Temurin LTS release that has a Linux x64 hotspot tarball published.
JDK_VERSION="${JDK_VERSION:-21.0.5+11}"
JDK_VERSION_TAG="${JDK_VERSION_TAG:-jdk-21.0.5%2B11}"
URL="${JDK_URL:-https://github.com/adoptium/temurin21-binaries/releases/download/${JDK_VERSION_TAG}/OpenJDK21U-jdk_x64_linux_hotspot_21.0.5_11.tar.gz}"

mkdir -p "$BIN_DIR" "$CACHE_DIR"

if [[ -x "$JDK_DIR/bin/java" && -L "$BIN_DIR/java" ]]; then
    echo "[jdk] already present at $JDK_DIR"
    "$JDK_DIR/bin/java" -version 2>&1 | head -1 || true
    exit 0
fi

ARCHIVE="$CACHE_DIR/temurin-jdk-${JDK_VERSION}.tar.gz"
if [[ ! -f "$ARCHIVE" ]]; then
    echo "[jdk] downloading $URL"
    curl -fL --output "$ARCHIVE.partial" "$URL"
    mv "$ARCHIVE.partial" "$ARCHIVE"
fi

rm -rf "$JDK_DIR"
mkdir -p "$JDK_DIR"
tar -xzf "$ARCHIVE" -C "$JDK_DIR" --strip-components=1

ln -sf "$JDK_DIR/bin/java" "$BIN_DIR/java"

echo "[jdk] installed:"
"$BIN_DIR/java" -version 2>&1 | head -1
echo "[jdk] done."
