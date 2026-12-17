#!/usr/bin/env bash
# Install P2Rank into external/bin/prank + external/src/p2rank/.
# Idempotent: rerun is a no-op once the wrapper script is present.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXTERNAL="$REPO_ROOT/external"
BIN_DIR="$EXTERNAL/bin"
CACHE_DIR="$EXTERNAL/cache"
SRC_DIR="$EXTERNAL/src/p2rank"
TARGET="$BIN_DIR/prank"

VERSION="${P2RANK_VERSION:-2.5}"
URL="https://github.com/rdk/p2rank/releases/download/${VERSION}/p2rank_${VERSION}.tar.gz"

mkdir -p "$BIN_DIR" "$CACHE_DIR" "$EXTERNAL/src"

if [[ -x "$TARGET" ]]; then
    echo "[p2rank] already present at $TARGET"
    "$TARGET" --version 2>&1 | head -1 || true
    exit 0
fi

ARCHIVE="$CACHE_DIR/p2rank-${VERSION}.tar.gz"
if [[ ! -f "$ARCHIVE" ]]; then
    echo "[p2rank] downloading $URL"
    curl -fL --output "$ARCHIVE.partial" "$URL"
    mv "$ARCHIVE.partial" "$ARCHIVE"
fi

rm -rf "$SRC_DIR"
mkdir -p "$SRC_DIR"
tar -xzf "$ARCHIVE" -C "$SRC_DIR" --strip-components=1

# Wrapper puts external/bin (portable java, see jdk.sh) ahead of PATH.
rm -f "$TARGET"
cat > "$TARGET" <<'WRAPPER'
#!/usr/bin/env bash
BIN="$(cd "$(dirname "$0")" && pwd)"
export PATH="$BIN:$PATH"
exec "$BIN/../src/p2rank/prank" "$@"
WRAPPER
chmod +x "$TARGET" "$SRC_DIR/prank"

echo "[p2rank] installed:"
"$TARGET" --version 2>&1 | head -1 || true
echo "[p2rank] done. (Requires Java; the included script falls back to system 'java'.)"
