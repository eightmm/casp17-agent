# CASP17 Protein-Ligand Pipeline

End-to-end pipeline for the **CASP17 Organic Ligand-Protein Complexes** category.
Inputs are protein sequences + ligand SMILES; outputs are validated CASP17 LG-format submissions.

CASP17 modeling season: **2026-04-27 → 2026-08-31** (per `predictioncenter.org/casp17`).

## Provenance — an agent built this, an agent ran it

**No human wrote any of the method.** Every line of this pipeline, every
architectural decision, every model-selection call, and every scoring weight was
produced by a Claude Opus model. The work spans the full CASP17 modeling season
and moved through Opus releases as they shipped — **Opus 4.7** laid down the
bootstrap and the Lane A/B architecture, the Opus 4.x line that followed added
Lane C, the consensus ranker, the automated target watcher and the ligand-series
path, and **Opus 5** carried the late-season targets and the phase-2 format
rewrite.

The agent did not stop at writing code. It **operated** the entry:

| Step | Who |
|------|-----|
| Detect a newly released CASP target and parse its spec | agent (`casp17 watch`) |
| Research the target — function, homologs, catalytic residues, ligand bioactivity | agent (headless `claude -p` over vendored science-skills) |
| Choose co-folders, pocket priors, docking lanes, ranking weights | agent |
| Dispatch the SLURM jobs and reconcile them when they finish | agent (`casp17 watch-reconcile`) |
| Validate the pose scientifically against holo structures + literature | agent (`casp17 validate-results`) |
| Build and validate the LG file | agent (`casp17 submit`) |
| Fire the submission POST to predictioncenter.org | **human-gated by design** |

The human operator's remaining job was to supply the target spec and cluster
access, and to authorize the final POST. That last gate is deliberate, not a
missing feature: a successful POST publishes a prediction to a live competition
and cannot be undone, so `watch/submit.py` defaults to `dry_run` and the watcher
only ever *stages* the request unless auto-submission is explicitly enabled and
the science verdict is not `fail`. For most targets the agent prepared a
submission that a human released unchanged; the two-stage ligand-series targets
(L01/L02) needed manual upload because the organizers changed the format
mid-season.

So the predictions in `submissions/` are an LLM's own answers, produced by an
LLM's own method, under an LLM's own quality gates — and submitted to CASP17
under group 172.

The registration code in `AUTHOR` records and in `config/watch.example.yaml` is a
`XXXX-XXXX-XXXX` placeholder; set your own before running `casp17 submit`.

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

## Research-driven pose selection

The part of this pipeline that is not standard practice: an agent researches the
target's *biology* before folding, and that research is converted into coordinates
the docking stage actually docks into. Full write-up in
[`docs/research_pose_selection.md`](docs/research_pose_selection.md).

**Pass 1, pre-fold** — `casp17 research <target>` runs a headless agent over the
vendored science-skills and writes `runs/<t>/research/research.json`: the homolog
UniProt/PDB entries, the **catalytic residues in target numbering**, and a
`covalent_suspicion` flag. The watcher fires this automatically for every newly
released target.

**The bridge** — `research/pocket_prior.py` grounds those residue names onto the
folded models and emits pocket centres on the chemically relevant atom (SER OG,
CYS SG, HIS NE2, … falling back to CA). This is deterministic: gemmi lookup, no
LLM, no network, and fail-open if there is no briefing. Those centres join the
template / co-folding / p2rank / manual candidates in `detect_pockets`, so
functional knowledge competes with geometry on equal terms instead of sitting in
a report.

**One frame** — every pocket centre is transformed into the Lane C docking
receptor's frame before detection (ADR-0002). Before that fix, template centres
were still in each template's crystal frame — on T2409 the top template centre was
`(20.8, 42.5, 96.8)` against a docking-frame `Ser157 OG` at `(2.4, -5.5, 5.2)`, so
Vina was docking the strongest prior into empty space.

**Ranking** — `LSCORE = 0.60·consensus + 0.30·ranker + 0.10·pocket_pLDDT`, where
consensus is 70 % cluster size and 30 % *source diversity*: a pose that Lane A,
Lane B and Lane C independently agree on outranks a bigger single-lane cluster.

**Gates** — PoseBusters validity, a **stereo gate** that catches co-folders
emitting the mirror image of a chiral ligand (right pocket, right 2D graph,
inverted stereocentre — chemically the wrong compound, and nothing else in the
pipeline notices), torsional strain, metal coordination, and PLIP contacts.

**Pass 2, post-run** — `casp17 validate-results <target>` spawns a second agent
that judges the *submitted* pose against known holo structures and the literature:
catalytic-proximity distance, covalent-warhead geometry, and whether the top pose
sits in the pocket that actually holds the catalytic residue. Advisory by
construction — it writes `runs/<t>/validation/verdict.json` and can recommend a
re-run, but never mutates a finished run. The watcher does refuse auto-submission
on a `fail` verdict.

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
├── docs/              # pipeline.md, research_pose_selection.md, lg_format.md, casp16_notes.md, setup.md
│   └── decisions/     # ADRs (pocket frame, post-fold research)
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

## Running on a cluster

GPU stages (co-folding, DiffDock-L, AutoDock-GPU, GNINA) never run on the login
node — they are dispatched through SLURM. The files under `slurm/` are **site
templates**: edit `--partition`, `--time`, and `--gres` for your own cluster
before use, and adjust the stage→partition map in `configs/slurm/partitions.yaml`.
Nothing else in the pipeline is cluster-specific; `casp17 run <yaml> --skip fold`
completes a template-only (Lane B) prediction on a CPU-only machine.

Python is 3.12 via `uv`. Every tool binary, venv, and weight file resolves through
`casp17.runtime.env` under `external/` — the tree is self-contained and no step
depends on a system install.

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
