#!/usr/bin/env bash
# Install Chai-1 (chai_lab) into external/.venvs/chai1/.
# Idempotent. Run on a GPU node so torch/cuequivariance pin cleanly.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXTERNAL="$REPO_ROOT/external"
VENV="$EXTERNAL/.venvs/chai1"
CACHE="$EXTERNAL/cache/chai1"

PYTHON_VERSION="${CHAI_PYTHON:-3.12}"
CHAI_SPEC="${CHAI_SPEC:-chai_lab}"

mkdir -p "$EXTERNAL/.venvs" "$CACHE"

if [[ -x "$VENV/bin/chai-lab" ]] && "$VENV/bin/python" -c "import chai_lab" >/dev/null 2>&1; then
    echo "[chai1] already installed at $VENV"
    "$VENV/bin/python" -c "import chai_lab; print('chai_lab', getattr(chai_lab, '__version__', 'unknown'))" || true
    exit 0
fi

echo "[chai1] creating venv at $VENV (python $PYTHON_VERSION)"
uv venv --python "$PYTHON_VERSION" "$VENV"

echo "[chai1] installing $CHAI_SPEC into $VENV"
VIRTUAL_ENV="$VENV" uv pip install --python "$VENV/bin/python" -c "$REPO_ROOT/scripts/install/locks/chai1.txt" "$CHAI_SPEC"

echo "[chai1] verifying"
# chai-lab exposes a Typer CLI as `chai-lab`; verify importability so the
# install completes even on nodes without CUDA at install time.
"$VENV/bin/python" -c "import chai_lab; print('chai_lab', getattr(chai_lab, '__version__', 'unknown'))"

echo "[chai1] cache dir: $CACHE (set CHAI_DOWNLOADS_DIR via wrapper)"
echo "[chai1] done."
