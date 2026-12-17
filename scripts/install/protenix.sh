#!/usr/bin/env bash
# Install Protenix into external/.venvs/protenix/.
# Idempotent. Run on a GPU node so torch / cuequivariance pin to CUDA.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXTERNAL="$REPO_ROOT/external"
VENV="$EXTERNAL/.venvs/protenix"
CACHE="$EXTERNAL/cache/protenix"

PYTHON_VERSION="${PROTENIX_PYTHON:-3.12}"
PROTENIX_SPEC="${PROTENIX_SPEC:-protenix}"

mkdir -p "$EXTERNAL/.venvs" "$CACHE"

if [[ -x "$VENV/bin/python" ]] && "$VENV/bin/python" -c "import protenix" >/dev/null 2>&1; then
    echo "[protenix] already installed at $VENV"
    "$VENV/bin/python" -c "import protenix; print('protenix', getattr(protenix, '__version__', 'unknown'))" || true
    exit 0
fi

echo "[protenix] creating venv at $VENV (python $PYTHON_VERSION)"
uv venv --python "$PYTHON_VERSION" "$VENV"

echo "[protenix] installing $PROTENIX_SPEC into $VENV"
# Protenix JIT-compiles a fast LayerNorm CUDA extension on first import; the
# compiler driver is `ninja`, which is not pulled in by Protenix's metadata.
VIRTUAL_ENV="$VENV" uv pip install --python "$VENV/bin/python" -c "$REPO_ROOT/scripts/install/locks/protenix.txt" \
    "$PROTENIX_SPEC" "ninja"

echo "[protenix] verifying"
# Protenix's CLI entry point lazy-loads CUDA extensions on `--help`, so we
# verify importability instead. The wrapper invokes the real CLI on a GPU node.
"$VENV/bin/python" -c "import protenix; print('protenix', getattr(protenix, '__version__', 'unknown'))"

echo "[protenix] cache dir: $CACHE (set PROTENIX_CACHE_DIR via wrapper)"
echo "[protenix] done."
