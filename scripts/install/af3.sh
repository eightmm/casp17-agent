#!/usr/bin/env bash
# Install AlphaFold 3 into external/.venvs/af3 + clone the source tree.
# Idempotent. **Requires accepting DeepMind's non-commercial licence and
# manually placing the model parameters under external/weights/af3/.**
# This script only sets up the runtime; it does not download weights.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXTERNAL="$REPO_ROOT/external"
VENV="$EXTERNAL/.venvs/af3"
SRC_DIR="$EXTERNAL/src/af3"
WEIGHTS_DIR="$EXTERNAL/weights/af3"
CACHE_DIR="$EXTERNAL/cache/af3"

PYTHON_VERSION="${AF3_PYTHON:-3.11}"
REPO_URL="${AF3_REPO:-https://github.com/google-deepmind/alphafold3.git}"
REF="${AF3_REF:-main}"

mkdir -p "$EXTERNAL/.venvs" "$WEIGHTS_DIR" "$CACHE_DIR" "$EXTERNAL/src"

if [[ -x "$VENV/bin/python" ]] && "$VENV/bin/python" -c "import jax" >/dev/null 2>&1 && [[ -d "$SRC_DIR/.git" ]]; then
    echo "[af3] already installed at $VENV (src at $SRC_DIR)"
    "$VENV/bin/python" -c "import jax; print('jax', jax.__version__)" || true
    exit 0
fi

if [[ ! -d "$SRC_DIR/.git" ]]; then
    echo "[af3] cloning $REPO_URL@$REF"
    rm -rf "$SRC_DIR"
    git clone --depth 1 --branch "$REF" "$REPO_URL" "$SRC_DIR"
fi

if [[ ! -x "$VENV/bin/python" ]]; then
    echo "[af3] creating venv at $VENV (python $PYTHON_VERSION)"
    uv venv --python "$PYTHON_VERSION" "$VENV"
fi

echo "[af3] installing dependencies into $VENV"
if [[ -f "$SRC_DIR/requirements.txt" ]]; then
    uv pip install --python "$VENV/bin/python" -r "$SRC_DIR/requirements.txt"
elif [[ -f "$SRC_DIR/pyproject.toml" ]]; then
    uv pip install --python "$VENV/bin/python" "$SRC_DIR"
else
    # Conservative fallback for the upstream JAX-based stack.
    uv pip install --python "$VENV/bin/python" \
        jax "jaxlib>=0.4" haiku-tracebacks dm-haiku absl-py chex \
        numpy scipy "rdkit-pypi" pyyaml biopython tqdm
fi

if [[ ! -d "$WEIGHTS_DIR" ]] || [[ -z "$(ls -A "$WEIGHTS_DIR" 2>/dev/null)" ]]; then
    cat <<MSG
[af3] WEIGHTS NOT INSTALLED. AlphaFold3 model parameters are gated.
[af3]   1. Accept the non-commercial licence at the upstream repo.
[af3]   2. Download params and unpack into:  $WEIGHTS_DIR
[af3]   3. Re-run this script to verify.
MSG
fi

echo "[af3] verifying imports"
"$VENV/bin/python" - <<'PY'
import importlib
for mod in ("jax", "rdkit", "Bio.PDB"):
    try:
        importlib.import_module(mod)
        print(f"  ok: {mod}")
    except Exception as exc:
        print(f"  warn: {mod}: {exc}")
PY

echo "[af3] installed at $VENV"
