#!/usr/bin/env bash
# Install DiffDock-L into external/.venvs/diffdock + clone the source tree.
# Idempotent. Run on a GPU node so torch + esm + e3nn pin against CUDA at install.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXTERNAL="$REPO_ROOT/external"
VENV="$EXTERNAL/.venvs/diffdock"
SRC_DIR="$EXTERNAL/src/diffdock"
WEIGHTS_DIR="$EXTERNAL/weights/diffdock"
CACHE_DIR="$EXTERNAL/cache/diffdock"

PYTHON_VERSION="${DIFFDOCK_PYTHON:-3.10}"
DIFFDOCK_REPO="${DIFFDOCK_REPO:-https://github.com/gcorso/DiffDock.git}"
DIFFDOCK_REF="${DIFFDOCK_REF:-85c49b60d3e0b0182a59ee43a34a6d7036981284}"

mkdir -p "$EXTERNAL/.venvs" "$WEIGHTS_DIR" "$CACHE_DIR" "$EXTERNAL/src"

if [[ -x "$VENV/bin/python" ]] && \
   "$VENV/bin/python" -c "
import torch, torch_geometric, torch_scatter, torch_cluster, torch_sparse
import rdkit, Bio, esm, yaml, e3nn, spyrmsd, prody
assert torch.__version__.startswith('2.1.'), torch.__version__
" >/dev/null 2>&1 && \
   [[ -d "$SRC_DIR/.git" ]]; then
    echo "[diffdock] already installed at $VENV (src at $SRC_DIR)"
    "$VENV/bin/python" -c "import torch; print('torch', torch.__version__)" || true
    exit 0
fi

if [[ ! -d "$SRC_DIR/.git" ]]; then
    echo "[diffdock] cloning $DIFFDOCK_REPO@$DIFFDOCK_REF"
    rm -rf "$SRC_DIR"
    git init -q "$SRC_DIR"
    git -C "$SRC_DIR" fetch --depth 1 "$DIFFDOCK_REPO" "$DIFFDOCK_REF"
    git -C "$SRC_DIR" checkout -q FETCH_HEAD
fi

if [[ ! -x "$VENV/bin/python" ]]; then
    echo "[diffdock] creating venv at $VENV (python $PYTHON_VERSION)"
    uv venv --python "$PYTHON_VERSION" "$VENV"
fi

echo "[diffdock] installing dependencies into $VENV"
# Upstream requirements.txt pins torch==1.13.1+cu117 (2022) which silently
# fails on newer CUDA nodes — the venv ends up empty. Install our own
# torch-2.1+cu121 stack and the inference-only deps. openfold and prody
# (compiled from sdist) are skipped because DiffDock-L's inference path
# does not need them; the ESM features come from fair-esm directly.
VPY="$VENV/bin/python"

# constraints.txt locks torch across every uv pip install call below.
# Without this, transitive resolution (fair-esm[esmfold], openmmforcefields,
# etc.) silently upgrades torch to PyPI's latest +cu130 wheel, breaking
# the cu121 ABI we built torch-scatter against.
CONSTRAINTS="$VENV/constraints.txt"
cat > "$CONSTRAINTS" <<EOF
torch==2.1.0+cu121
torchvision==0.16.0+cu121
setuptools<70
EOF
# Versions of the environment used during CASP17.
grep -vE '^(torch|torchvision|setuptools)==' "$REPO_ROOT/scripts/install/locks/diffdock.txt" >> "$CONSTRAINTS"

# setuptools first so legacy sdists that import pkg_resources can build.
VIRTUAL_ENV="$VENV" uv pip install --python "$VPY" -c "$CONSTRAINTS" \
    "numpy<2" "setuptools" "wheel"

# torch 2.1.0 + CUDA 12.1 — matches the cu121 wheel set the rest of the
# repo (boltz/protenix venvs) targets. The ``+cu121`` local version
# specifier is REQUIRED — without it, uv treats the pytorch.org index as
# additive and resolves to PyPI's plain ``torch==2.11.0+cu130`` wheel
# (newer, but ABI-incompatible with the cu128 nvcc on the test partition).
VIRTUAL_ENV="$VENV" uv pip install --python "$VPY" -c "$CONSTRAINTS" \
    --index-url "https://download.pytorch.org/whl/cu121" \
    "torch==2.1.0+cu121" "torchvision==0.16.0+cu121"

# Inference-only deps. pyyaml is needed by DiffDock's inference.py; the
# upstream requirements.txt forgot to list it explicitly even though the
# code does ``import yaml`` at the top. Install these BEFORE the pyg stack
# so a pyg failure doesn't strand the script in `set -euo pipefail`.
VIRTUAL_ENV="$VENV" uv pip install --python "$VPY" -c "$CONSTRAINTS" \
    "rdkit>=2024.3" \
    "biopython>=1.83" \
    "fair-esm[esmfold]>=2.0" \
    "spyrmsd>=0.6" \
    "scipy" "scikit-learn" "pandas" "tqdm" \
    "networkx" "torchmetrics" \
    "e3nn>=0.5" \
    "pyyaml" \
    "prody>=2.5" \
    "git+https://github.com/NVIDIA/dllogger.git@0540a43971f4a8a16693a9de9de73c1072020769"

# torch-geometric stack: prebuilt wheels for torch-2.1.0+cu121 are
# distributed via data.pyg.org but the released torch-scatter==2.1.2+pt21cu121
# wheel was linked against a torch 2.1.x sub-release with a different ABI
# than what download.pytorch.org currently ships (undefined symbol
# _ZN3c1017RegisterOperatorsD1Ev at load time on the GPU node). Build from
# source instead — slower but guaranteed-compatible with the installed
# torch. The TORCH_CUDA_ARCH_LIST hint lets nvcc skip kernels we don't need.
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-7.5;8.0;8.6;8.9;9.0}"
# --no-deps so the source-build does not silently upgrade torch (uv's
# default resolver pulls in the latest torch as a transitive dep, which
# overwrote the cu121 build with a fresh 2.11+cu130 in our last attempt).
# Each package only depends on torch (already installed) so dropping deps
# is safe. TORCH_DONT_CHECK_COMPILER_ABI=1 lets us compile against the
# node's nvcc 12.x even when its minor differs from torch's cu121
# (12.x runtime API is forward-compatible across minor versions).
TORCH_DONT_CHECK_COMPILER_ABI=1 PYTORCH_NVCC_FLAGS="--allow-unsupported-compiler" \
    VIRTUAL_ENV="$VENV" uv pip install --python "$VPY" -c "$CONSTRAINTS" \
    --no-build-isolation --no-deps \
    "torch-scatter" "torch-cluster" "torch-sparse" "torch-spline-conv" || \
    echo "[diffdock] warn: pyg compile failed; torch-geometric will fall back to non-accelerated paths"

VIRTUAL_ENV="$VENV" uv pip install --python "$VPY" -c "$CONSTRAINTS" "torch-geometric>=2.3"

echo "[diffdock] verifying"
"$VPY" - <<'PY'
import importlib, sys
need = ["torch", "torch_geometric", "rdkit", "Bio", "esm", "yaml", "scipy", "spyrmsd", "e3nn"]
fail = []
for mod in need:
    try:
        importlib.import_module(mod)
        print(f"  OK: {mod}")
    except ImportError as exc:
        print(f"  MISSING: {mod}: {exc}")
        fail.append(mod)
if fail:
    sys.exit(1)
PY

echo "[diffdock] weights dir: $WEIGHTS_DIR (DiffDock-L pulls weights on first inference)"
echo "[diffdock] done."
