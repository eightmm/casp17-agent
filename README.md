# CASP17 Protein-Ligand Pipeline

End-to-end pipeline for the **CASP17 Organic Ligand-Protein Complexes** category.
Inputs are protein sequences + ligand SMILES; outputs are validated CASP17 LG-format submissions.

CASP17 modeling season: **2026-04-27 → 2026-08-31** (per `predictioncenter.org/casp17`).

## Provenance — who wrote this

Every design decision, every line of pipeline code, and every model-selection call in
this repository was made by a Claude Opus model, not by a human. The work ran across
the CASP17 modeling season and moved forward through Opus releases as they shipped:
the bootstrap and Lane A/B architecture were laid down by **Opus 4.7**, the mid-season
work (Lane C, the ranker, the automated target watcher, the ligand-series targets) by
the Opus 4.x line that followed, and the late-season targets and the phase-2 format
rewrite by **Opus 5**. The human operator supplied targets, cluster access, and the
decision to submit — never the method.

That means the submissions in `submissions/` are the output of an LLM's own choices:
which co-folding models to ensemble, how to weight consensus, when to trust a template
over a cofolder, which pose to rank first. The predictions were submitted to
`predictioncenter.org/casp17` under CASP group 172.

The registration code in `AUTHOR` records and in `config/watch.example.yaml` has been
replaced with a `XXXX-XXXX-XXXX` placeholder; set your own before running `casp17 submit`.

## Strategy at a glance

The pipeline blends three independent "tracks" and reconciles them with a learned ranker.
Design choices follow CASP16 lessons (see `docs/casp16_notes.md`).

```
                ┌───────────────────────────────────────────────────────┐
INPUT  ──►      │ Stage 1: parse target  (SMILES + sequence + metadata) │
                └─────────────────────────┬─────────────────────────────┘
                                          │
        ┌─────────────────────────────────┼─────────────────────────────────┐
        ▼                                 ▼                                 ▼
 ┌──────────────┐               ┌──────────────────┐              ┌──────────────────┐
 │ A. Cofolding │               │ B. Template lane │              │ C. Direct dock   │
 │  AF3 +       │               │  MMseqs2 / Fold- │              │  Vina, DiffDock-L│
 │  Boltz-2/2x  │               │  seek + ligand   │              │  on receptor from│
 │  Chai-1      │               │  filter + pose   │              │  best cofolding  │
 │  Protenix    │               │  alignment       │              │  model           │
 │  (5×5 / mod.)│               │                  │              │                  │
 └──────┬───────┘               └─────────┬────────┘              └─────────┬────────┘
        │                                 │                                 │
        └─────────────────────────────────┼─────────────────────────────────┘
                                          ▼
                          ┌─────────────────────────────────┐
                          │ Stage 4: PoseBusters validity   │
                          │ Stage 5: consensus clustering   │
                          │ Stage 6: GNN re-ranker          │
                          │ Stage 7: affinity ensemble (Kd) │
                          └────────────────┬────────────────┘
                                           ▼
                          ┌─────────────────────────────────┐
                          │ Stage 8: LG submission writer   │
                          │ (top-5 MODELs, LSCORE, AFFNTY)  │
                          └────────────────┬────────────────┘
                                           ▼
                                       SUBMIT
```

Why three tracks: AF3-class cofolders dominated CASP16 baselines, but template-based
docking won the actual competition (ClusPro 0.69 lDDT-PLI). Direct docking adds
diversity for novel chemistries where neither extreme works. Consensus is the rescue
when any single track fails.

## Quick start

```bash
# 1. install (master node, CPU-only)
make sync                                    # uv sync --dev
uv run casp17 doctor                         # walk the install matrix

# 2. one-time external tools (idempotent)
bash scripts/install/mmseqs2.sh              # axis-S
bash scripts/install/foldseek.sh             # axis-F
bash scripts/install/vina.sh                 # Lane C
bash scripts/install/fetch_ccd.sh            # axis-L raw input
uv run python scripts/install/fetch_pdb_ligand_index.py
bash scripts/install/fetch_holo_pdb_fasta.sh
bash scripts/install/fetch_holo_pdb_cif.sh   # ~190 GB
uv run python scripts/build_ligand_db.py     # ccd_fp.parquet + pdb_ligand.sqlite
uv run python scripts/build_sequence_db.py   # pdb_seq.mmseqs2
uv run python scripts/build_structure_db.py  # pdb_struct.foldseek

# 3. cofolders (GPU node)
sbatch slurm/install_boltz.sbatch
sbatch slurm/install_chai1.sbatch
sbatch slurm/install_protenix.sbatch

# 4. scaffold + run a target
uv run casp17 init L1234                     # creates data/targets/L1234/target.yaml
$EDITOR data/targets/L1234/target.yaml       # paste sequence + SMILES
sbatch slurm/run_pipeline.sbatch data/targets/L1234/target.yaml --enable-lane-c

# 5. inspect + submit
uv run casp17 status L1234                   # manifest summary
ls submissions/L1234.lg                      # built by `casp17 run` automatically
uv run casp17 validate-submission submissions/L1234.lg
```

Master node alone (no GPU) still produces a Lane B-only LG via
`casp17 run <yaml> --skip fold` — useful for sanity-checking before SLURM.

## Project layout

```
.
├── src/casp17/        # python package (no GPU code on master node)
├── configs/           # pipeline + model + slurm presets
├── docs/              # pipeline.md, lg_format.md, casp16_notes.md, setup.md, roadmap.md
├── scripts/           # one-shot bridges (Python, called by SLURM jobs)
├── slurm/             # SBATCH templates per stage
├── tests/             # unit / integration / fixtures
├── data/              # target specs + template DBs (gitignored except markers)
│   └── templates/
│       ├── _raw/      # raw downloads (components.cif.gz, PDB FASTA, …)
│       ├── _build/    # intermediate build artefacts
│       └── pdb_seq.mmseqs2/, pdb_struct.foldseek/, pdb_ligand.sqlite, ccd_fp.parquet
├── external/          # SELF-CONTAINED tool tree (gitignored)
│   ├── bin/           # binaries: mmseqs, foldseek, vina, autodock_gpu, ...
│   ├── .venvs/<tool>/ # per-tool python venv (boltz, alphafold3, protenix, ...)
│   ├── weights/<tool>/  # model weights
│   ├── src/<tool>/    # tool source clone if needed
│   └── cache/         # transient downloads
├── runs/              # per-target run trees (gitignored)
└── submissions/       # final .lg files (committed)
```

The repo is **self-contained** — no system packages, no global installs.
See `docs/setup.md` for the install/build workflow and `docs/pipeline.md` for
the deep architecture dive.

## Environment

- **Master node**: no CUDA. Used for parsing, scoring, submission, orchestration.
- **SLURM partitions**:
  - `test` (default, 2h, 2080Ti/A5000) — smoke tests
  - `6000ada` (30d, RTX 6000 Ada) — main folding/docking workhorse
  - `heavy` (30d, H100/6000Pro) — large MSAs / AF3 with templates
- **Python**: 3.12 via `uv`. All scripts called via the venv interpreter — never bare `python`.
- **Tracking**: Weights & Biases project `casp17`, run name = `<target>-<preset>-<stage>`.

## Status

CASP17 modeling season **closed 2026-08-31**. The pipeline ran to completion; the files
in `submissions/` are what was actually sent.

| Category | Targets |
|----------|---------|
| Protein-ligand (LG) | T2383, T2409, T2410, T2411, T2412, T2413, T2413v1, T2414, T2414v1, T2451, T2455 |
| RNA-ligand (LG) | R2314, R2317, R2318, R2326, R2327, R2328, R2329, R2330, R2365, R2387, R2390, M2415 |
| Solvent shell (TS) | R2386 |
| Ligand series, 2-stage | L01, L02 (`*.bind.txt` screening + phase-2 poses) |

`runs/` trees are not published — they are ~150 GB of intermediate poses. Re-derive any
target with `sbatch slurm/run_pipeline.sbatch data/targets/<T>/target.yaml`.

See `docs/roadmap.md` for the dated work plan and `docs/casp16_notes.md` for the prior-round
analysis that shaped the design.
