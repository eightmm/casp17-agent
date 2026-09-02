#!/usr/bin/env bash
# Install AutoDock-GPU + autogrid4 into external/bin/.
# Idempotent. Builds from source clone — no system package use.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXTERNAL="$REPO_ROOT/external"
BIN_DIR="$EXTERNAL/bin"
CACHE_DIR="$EXTERNAL/cache"
SRC_DIR="$EXTERNAL/src/autodock_gpu"

VERSION="${ADGPU_VERSION:-1.6}"
REPO_URL="${ADGPU_REPO:-https://github.com/ccsb-scripps/AutoDock-GPU.git}"

mkdir -p "$BIN_DIR" "$CACHE_DIR" "$EXTERNAL/src"

if [[ -x "$BIN_DIR/autodock_gpu" ]]; then
    echo "[autodock-gpu] already present at $BIN_DIR/autodock_gpu"
    "$BIN_DIR/autodock_gpu" --version 2>&1 | head -2 || true
    exit 0
fi

if [[ ! -d "$SRC_DIR/.git" ]]; then
    echo "[autodock-gpu] cloning $REPO_URL@v$VERSION"
    rm -rf "$SRC_DIR"
    git clone --depth 1 --branch "v$VERSION" "$REPO_URL" "$SRC_DIR" || \
        git clone --depth 1 "$REPO_URL" "$SRC_DIR"
fi

(
    cd "$SRC_DIR"
    # CUDA build by default; falls back to OpenCL on systems without CUDA toolkit.
    if command -v nvcc >/dev/null 2>&1; then
        make DEVICE=CUDA NUMWI=128
    else
        make DEVICE=OCLGPU NUMWI=128
    fi
)

# AutoDock-GPU writes its binary into bin/ as autodock_gpu_<numwi> (e.g. _128).
ADGPU_BIN="$(find "$SRC_DIR/bin" -maxdepth 2 -name 'autodock_gpu*' -type f -executable | head -1)"
if [[ -z "$ADGPU_BIN" ]]; then
    echo "[autodock-gpu] build did not produce a binary; check $SRC_DIR/bin" >&2
    exit 1
fi
ln -sf "$ADGPU_BIN" "$BIN_DIR/autodock_gpu"

# Companion grid generator: autogrid4 ships with the AutoDockTools static
# release; we link to it if present, otherwise leave a hint.
AUTOGRID="$EXTERNAL/bin/autogrid4"
if [[ ! -x "$AUTOGRID" ]]; then
    echo "[autodock-gpu] note: autogrid4 not yet installed; obtain from"
    echo "  https://ccsb.scripps.edu/mgltools/downloads and place at $AUTOGRID"
fi

echo "[autodock-gpu] installed at $BIN_DIR/autodock_gpu"
"$BIN_DIR/autodock_gpu" --version 2>&1 | head -2 || true
echo "[autodock-gpu] done."
