#!/usr/bin/env bash
# Install Boltz-2 into external/.venvs/boltz/.
# Idempotent: rerun is a no-op once the venv exists and `boltz` resolves.
#
# This script uses uv to create the venv. It does NOT download model weights —
# Boltz lazy-fetches them on the first `boltz predict` run and stores them under
# external/cache/boltz/, which is set via the wrapper's --cache flag.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXTERNAL="$REPO_ROOT/external"
VENV="$EXTERNAL/.venvs/boltz"
CACHE="$EXTERNAL/cache/boltz"

PYTHON_VERSION="${BOLTZ_PYTHON:-3.12}"
BOLTZ_SPEC="${BOLTZ_SPEC:-boltz}"  # override e.g. BOLTZ_SPEC='boltz==2.2.0'

mkdir -p "$EXTERNAL/.venvs" "$CACHE"

if [[ -x "$VENV/bin/boltz" ]] && "$VENV/bin/boltz" --help >/dev/null 2>&1; then
    echo "[boltz] already installed at $VENV"
    "$VENV/bin/python" -c "import boltz; print('boltz', boltz.__version__)" || true
    exit 0
fi

echo "[boltz] creating venv at $VENV (python $PYTHON_VERSION)"
uv venv --python "$PYTHON_VERSION" "$VENV"

echo "[boltz] installing $BOLTZ_SPEC into $VENV"
# Use uv pip install for the in-venv install. Boltz pulls torch + cuequivariance;
# resolve into the venv only.
VIRTUAL_ENV="$VENV" uv pip install --python "$VENV/bin/python" -c "$REPO_ROOT/scripts/install/locks/boltz.txt" "$BOLTZ_SPEC"

echo "[boltz] verifying"
"$VENV/bin/boltz" --help >/dev/null
"$VENV/bin/python" -c "import boltz; print('boltz', boltz.__version__)"

echo "[boltz] cache dir: $CACHE (Boltz will populate on first prediction)"
echo "[boltz] done."
