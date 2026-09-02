#!/usr/bin/env bash
# Install ligand microstate tools into the project venv:
#   - dimorphite_dl (PyPI): pH-aware ligand protomer enumeration
#   - propka         (PyPI): receptor titratable-residue pKa report
# Both are optional. The microstate / propka modules degrade gracefully when
# the package is missing, so installation only matters when the user wants to
# enable --enumerate-microstates or surface a PROPKA report.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

if ! command -v uv >/dev/null 2>&1; then
    echo "[microstate] uv not found on PATH" >&2
    exit 1
fi

echo "[microstate] adding dimorphite_dl + propka to dev dependencies"
uv add --dev "dimorphite-dl>=1.3" "propka>=3.5"

echo "[microstate] verifying imports"
"$REPO_ROOT/.venv/bin/python" - <<'PY'
import importlib
for mod in ("dimorphite_dl", "propka.run"):
    try:
        importlib.import_module(mod)
        print(f"  ok: {mod}")
    except Exception as exc:
        raise SystemExit(f"  fail: {mod}: {exc}")
PY

if command -v propka3 >/dev/null 2>&1; then
    echo "[microstate] propka3 binary on PATH: $(command -v propka3)"
else
    echo "[microstate] note: propka3 binary not on PATH; module import works but the"
    echo "[microstate] CLI wrapper falls back to a no-op until 'propka3' is shimmed."
fi
