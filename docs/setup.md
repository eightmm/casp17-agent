# Setup — self-contained install

Every program, tool, weight, and dataset lives **inside this repo**. The whole
tree must continue to work after `rsync` to a fresh machine. There is no
system package dependency beyond a working C/C++ toolchain and CUDA on GPU
nodes; even those are not assumed for parsing/scoring stages on the master.

The standard tree under the repo root:

```
external/
├── bin/<tool>            # statically-linked or self-built binaries
├── .venvs/<tool>/        # per-tool python venv (uv-managed)
├── weights/<tool>/       # model weights
├── src/<tool>/           # upstream source clone (only when build-from-source)
└── cache/                # transient downloads (deletable)

data/templates/
├── _raw/                 # raw upstream files (components.cif.gz, PDB FASTAs, …)
├── _build/               # intermediate build artefacts
├── pdb_seq.mmseqs2/      # axis-S DB
├── pdb_struct.foldseek/  # axis-F DB
├── pdb_ligand.sqlite     # axis-L PDB-chain ↔ CCD index
└── ccd_fp.parquet        # axis-L CCD Morgan FP table
```

Tool wrappers in `casp17.runtime.env` resolve binaries via this order:

1. environment override (`CASP17_<TOOL>_BIN`) — useful in CI sandboxes
2. `external/bin/<tool>`
3. **error** — never fall back to `$PATH` / system tools.

This guarantees that "it works on my machine" never depends on a system
package. If a tool isn't present in `external/`, the wrapper says so loudly.

## Install matrix

| Tool / data       | Where it lands                            | How to install                                    | When in pipeline |
|-------------------|-------------------------------------------|---------------------------------------------------|------------------|
| MMseqs2           | `external/bin/mmseqs`                     | `scripts/install/mmseqs2.sh`                      | Stage 2 axis-S   |
| Foldseek          | `external/bin/foldseek`                   | `scripts/install/foldseek.sh`                     | Stage 2 axis-F   |
| HMMER (jackhmmer) | `external/bin/jackhmmer`                  | `scripts/install/hmmer.sh`                        | Stage 2 axis-D   |
| AutoDock Vina     | `external/bin/vina`                       | `scripts/install/vina.sh`                         | Stage 3c         |
| AutoDock-GPU      | `external/bin/autodock_gpu` + `autogrid4` | `scripts/install/autodock_gpu.sh` (GPU node only) | Stage 3c         |
| P2Rank            | `external/bin/prank` + JDK in `external/` | `scripts/install/p2rank.sh`                       | Stage 3c         |
| DiffDock-L        | `external/.venvs/diffdock` + weights      | `scripts/install/diffdock.sh` (GPU node only)     | Stage 3c         |
| Boltz-2 / Boltz-2x| `external/.venvs/boltz`  + weights        | `scripts/install/boltz.sh` (GPU node only)        | Stage 3 Lane A   |
| Chai-1            | `external/.venvs/chai1` + weights         | `scripts/install/chai1.sh` (GPU node only)        | Stage 3 Lane A   |
| Protenix v2       | `external/.venvs/protenix` + weights      | `scripts/install/protenix.sh` (GPU node only)     | Stage 3 Lane A   |
| AlphaFold 3       | `external/.venvs/alphafold3` + weights    | `scripts/install/alphafold3.sh` (gated)           | Stage 3 Lane A   |
| GNINA             | `external/bin/gnina`                      | `scripts/install/gnina.sh`                        | Stage 6 ranker   |
| PoseBusters       | already in `casp17` extras `[chem]`       | `uv sync --extra chem`                            | Stage 4          |
| CCD components    | `data/templates/_raw/components.cif.gz`   | `scripts/install/fetch_ccd.sh`                    | axis-L DB build  |
| Holo PDB FASTA    | `data/templates/_raw/holo_pdb.fasta`      | `scripts/install/fetch_holo_pdb.sh`               | axis-S DB build  |
| Holo PDB mmCIFs   | `data/templates/_raw/holo_pdb_cif/`       | `scripts/install/fetch_holo_pdb.sh`               | axis-F DB build  |

The `scripts/install/*.sh` files do not exist yet — they land alongside the
corresponding wrapper module so that one PR brings tool + installer + tests.

## Build order

```
make sync                           # uv venv + dev deps (this repo)
bash scripts/install/mmseqs2.sh     # Stage 2 axis-S
bash scripts/install/fetch_ccd.sh   # axis-L raw input
uv run python scripts/build_ligand_db.py \
    --components data/templates/_raw/components.cif.gz \
    --pdb-ligand-tsv data/templates/_raw/pdb_ligand.tsv \
    --out-dir data/templates
bash scripts/install/fetch_holo_pdb.sh
uv run python scripts/build_sequence_db.py    # builds pdb_seq.mmseqs2/
# ... continue per the matrix above ...
```

Each `install/*.sh` is idempotent: it checks the target binary's `--version`
and exits early if already in place. Downloads land in `external/cache/`
first, then move into `external/bin/` or `data/templates/_raw/`.

## Running the full pipeline

Master node alone (no GPU; Lane B + axis-S/L/F search + LG submit):

```
uv run casp17 run data/targets/<id>/target.yaml --skip fold
```

GPU node (full Lane A cofold + Lane B + Lane C):

```
# GPU stages must run on a compute node. The batch scripts that wrapped these
# on the development cluster are site-local and not published; call the CLI
# directly from whatever job script your scheduler uses.
uv run casp17 run data/targets/<id>/target.yaml --enable-lane-c
```

## Verifying the install

```
uv run casp17 doctor
```

`doctor` (lands when more wrappers exist) walks the install matrix above and
reports `OK / MISSING / VERSION-MISMATCH` per row. CI calls it on the master
node before any pipeline run.

## Re-platforming

`rsync -av $REPO/ destination:$REPO/` reproduces the environment in full —
binaries, weights, and DBs travel with the repo. The only out-of-tree state
is the `uv` venv at `.venv/`, regenerable with `make sync`.
