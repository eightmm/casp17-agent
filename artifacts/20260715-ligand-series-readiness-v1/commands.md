# Executed local commands

- `uv run casp17 prepare-receptors data/targets/L01/target.yaml --runs-root runs`
- `uv run casp17 prepare-receptors data/targets/L02/target.yaml --runs-root runs`
- `uv run casp17 series-preflight data/targets/L01/screening.accepted.yaml --provenance-json data/targets/L01/screening.provenance.json --out artifacts/20260715-ligand-series-readiness-v1/l01-preflight.json`
- `uv run casp17 series-preflight data/targets/L02/screening.accepted.yaml --provenance-json data/targets/L02/screening.provenance.json --out artifacts/20260715-ligand-series-readiness-v1/l02-preflight.json`

All commands completed with exit code 0. They perform local file conversion and
JSON validation only; no package install, network access, model inference,
docking, GPU/Slurm allocation, or submission occurred.
