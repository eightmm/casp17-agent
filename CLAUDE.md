# CLAUDE.md

Working agreement for Claude Code in this repository.
Read this file first; it overrides the global `~/.claude/CLAUDE.md` only where they conflict.

## Project context

CASP17 protein-ligand prediction pipeline. Inputs are FASTA + SMILES, outputs are
LG-format files submitted to `predictioncenter.org/casp17`. The pipeline orchestrates
co-folding models (AF3, Boltz-2/2x, Chai-1, Protenix), template search (MMseqs2,
Foldseek), classical/ML docking (Vina, DiffDock-L), and a learned pose ranker.

Read these in order before non-trivial work:
1. `docs/pipeline.md` — stage-by-stage architecture and rationale
2. `docs/casp16_notes.md` — what worked and what failed last round
3. `docs/lg_format.md` — submission format spec
4. `docs/roadmap.md` — the dated CASP17 timeline

## Commands

```bash
make sync                     # uv sync --dev
make test                     # pytest, skipping GPU-marked tests
make lint                     # ruff check
make typecheck                # mypy --strict on src/

uv run casp17 status          # CLI sanity check
uv run casp17 parse <yaml>    # parse target spec
uv run casp17 run <target>    # full pipeline (dispatches SLURM)
uv run casp17 submit <target> # build LG file
```

## Hard constraints

- **Self-contained.** Every program, tool, weight, and dataset lives **inside this
  repo**. No system packages, no global installs, no other project's venv. The
  whole tree must work after `rsync` to a fresh machine. Standard locations:
  - external binaries → `external/bin/<tool>`
  - external venvs → `external/.venvs/<tool>/`
  - model weights → `external/weights/<tool>/`
  - tool source clones → `external/src/<tool>/`
  - downloads / scratch → `external/cache/`
  - raw template inputs → `data/templates/_raw/`
  - built template DBs → `data/templates/<name>.<ext>` (e.g. `pdb_seq.mmseqs2/`)
  Tool wrappers must resolve binaries via `casp17.runtime.env` (which checks
  `external/bin/` first, env override second). Never hardcode `/usr/bin/...`.
- **Never run GPU code on the master node.** No CUDA driver here. Use `srun` / `sbatch` for anything that touches torch CUDA, JAX CUDA, autodock-gpu, or cuequivariance.
- **Never call bare `python` / `python3`.** Always the absolute venv path: `/home/jaemin/project/CASP17_own/.venv/bin/python` or `uv run …`.
- **Never specify `--cpus-per-task` / `-c` in SBATCH** unless the user explicitly asks.
- **Use `uv` for everything** (no pip, no `python -m venv`).
- **All explanations in Korean.** Code, identifiers, and commit messages stay in English.
- **Timezone is KST (UTC+9).** When reading CASP timelines (UTC), convert.

## Testing on GPU nodes

Only on a compute node:

```bash
# interactive
srun --partition=6000ada --gres=gpu:1 --time=00:30:00 \
     /home/jaemin/project/CASP17_own/.venv/bin/python tests/integration/test_fold_smoke.py

# batch
sbatch slurm/cofolding.sbatch L1000
```

Tests that require CUDA must be marked `@pytest.mark.gpu` so `make test` skips them on master.

## Code style

- Line length 100, ruff-formatted, `from __future__ import annotations` not required (3.12 has PEP 695).
- Public functions have a 1-line docstring; type hints everywhere; pydantic v2 for I/O models.
- Prefer pure functions over classes when state is not needed.
- No comments restating the code; comments only when WHY is non-obvious.
- One module = one responsibility. If you reach for `utils.py`, look for an existing module first.
- New external tools land in `src/casp17/<lane>/<tool>.py` with a thin wrapper class that takes a `ToolConfig` and returns a `ToolResult` pydantic model.

## Run tree convention

Every pipeline run creates `runs/<target>/` with a fixed layout:

```
runs/<target>/
├── input/        # normalized target.yaml + canonical SMILES + receptor FASTA
├── search/       # mmseqs/foldseek hits + ligand-filtered shortlist
├── fold/         # per-model output (af3/, boltz2/, chai1/, protenix/)
├── dock/         # per-track output (vina/, diffdock/, template_align/)
├── score/        # posebusters reports, consensus clusters, ranker scores
├── submission/   # draft LG files + validator output
└── manifest.json # provenance (git sha, configs, tool versions, timings)
```

`manifest.json` is the source of truth — every stage appends to it.

## When to delegate to subagents

- Cross-cutting refactors, multi-file features, debugging across stages → `executor` (Sonnet)
- Architecture-level design questions → `architect` (Opus, read-only)
- New SDK/tool wiring → `document-specialist` first, then `executor`
- Pre-submission verification → `verifier` (independent of writer)
- Reviewing my own draft LG/PDB output → `code-reviewer`

For trivial edits (one file, < 30 lines), do it directly.

## Don'ts

- Don't reference `/home/jaemin/project/CASP17/` or any other local repo for code.
  This project is intentionally bootstrapped from scratch.
- Don't add fallbacks or backwards-compat shims — there is no prior version.
- Don't write speculative tooling. Build the next stage when its inputs exist.
- Don't commit raw run artefacts under `runs/` (see `.gitignore`).
