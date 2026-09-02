# Ligand-series (L-target) lane

CASP17 added a **ligand-series modeling experiment**. First targets: `L01` (BFT1),
`L02` (MmaA1), entered 2026-07-07. This doc specifies the pipeline lane that runs them.

## What an L-target is

- `L`-prefixed = pharmaceutical **supertarget**: ONE receptor protein + a **series of
  many independent ligands** (delivered as a tar-gzipped SMILES file, one row per
  ligand / ligand-set). This is a virtual-screening / affinity-ranking task, **not**
  one co-bound complex.
- Per-ligand task code (SMILES file column): `P` pose, `A` affinity, `PA` both.
- Two stages: **stage-1** (3 wk) blind affinity before experimental poses public;
  **stage-2** (5 wk) with poses public. CASP16-style.
- Submission via a **dedicated gateway** `predictions_submission_LG.cgi` (login-walled,
  Prediction Center account). Exact upload protocol UNKNOWN until credentials/instructions
  obtained — see "Open blockers".

## LG affinity record (confirmed from format page)

`AFFNTY <x> <type>`:
- `aa` absolute affinity (real, nM)
- `ra` relative affinity (real, Kd ratio)
- `lr` **ligand rank (int, 1 = highest affinity)** — the screening deliverable
- `1 MODEL = one pose and/or affinity for one receptor-ligand pair`; **1 model per file**.

## Design principle: ADDITIVE, non-breaking

Live T/R/M-ligand targets (T2413/T2414 submitted, etc.) MUST keep working unchanged.
Every change below is a NEW code path selected by an explicit lane marker. Do not mutate
the existing complex path in `fold/boltz2.prepare_input`, `submit/lg_writer.serialize_lg`
co-bound invariant, or the ranker.

## Changes by gap

### 1. Intake / lane marker  (`io/target.py`)
- Add `Target.experiment: Literal["complex", "ligand_series"] = "complex"`.
- Add `Ligand.task: Literal["P", "A", "PA"] | None = None` (from SMILES task column).
- `experiment="ligand_series"` semantics: `ligands` is a SERIES (each an independent
  receptor+1-ligand job), NOT co-bound. Keep existing default `"complex"` behavior intact.

### 2. Watcher recognition + dispatch  (`watch/targetlist.py`, `watch/dispatch.py`)
- Regex `_NAME_RE`: allow `L\d{2,}` (current `\d{3,}` rejects `L01/L02`). Keep T/R/M/D at 3+.
- `type_class` / target-page parse sets `experiment="ligand_series"` for `L`-prefix.
- `dispatch.build_sbatch_cmd`: new recipe branch for ligand_series →
  `--only parse,fold,score,submit` + `--ligand-series` (fan-out; no template search/dock
  by default for stage-1 affinity). Do not touch the nucleic-only branch.

### 3. Fold fan-out  (`fold/boltz2.py` — new function, don't edit `prepare_input`)
- New `prepare_series_inputs(target, out_dir, ...) -> list[Path]`: emit ONE YAML per
  ligand = receptor chains + that single ligand + `properties.affinity.binder = Lk`.
  Reuse the per-ligand block builder. Each becomes an independent Boltz job.
- Batching/queue: N ligands → N jobs; cap concurrency in the sbatch driver.

### 4. Cross-ligand ranking  (NEW `score/ligand_screen.py`)
- `rank_ligands(per_ligand: dict[int, LigandScreenResult]) -> list[LigandRank]` where each
  input carries the ligand's best-pose ensemble Kd (`score/affinity.ensemble_kd`) and
  pose confidence. Output: ligand_index → integer `lr` (1 = strongest), plus the Kd for
  `aa`/`ra`. This is the missing A/PA deliverable. Deterministic tie-break by Kd then index.

### 5. LG writer series mode  (`submit/lg_writer.py` — additive)
- New `serialize_lg_series(...)`: for `experiment="ligand_series"`, RELAX the
  "every MODEL contains every ligand" invariant — one MODEL = one receptor-ligand pair.
- Emit `AFFNTY` with unit from `target.affinity.unit` (aa/ra/lr), not hardcoded `aa`.
  For `lr`, write the integer rank from §4. For `A`-only tasks, emit block-3 only
  (no ligand MDL). For `P`, blocks 1+2. For `PA`, 1+2+3.
- Keep `serialize_lg` (complex mode) untouched.

### 6. Two-stage flow  (`watch/state.py`, `cli.py`)
- Add `stage: Literal[1, 2] | None` to watcher target state.
- stage-1: A-only submission (blind affinity). stage-2: P/PA once poses released.
- Re-submit path + gating on pose release. DEFERRED until gateway protocol known.

## Open blockers (cannot finish without these)
1. **Gateway protocol** — `predictions_submission_LG.cgi` needs a Prediction Center
   login. Need: exact upload format (one combined file vs per-ligand), form fields,
   whether `lr` ranks upload separately from poses, stage-1/2 endpoints. Submission code
   is STUBBED until then. User action: log in, copy the instructions.
2. **Per-ligand task codes** — the locally recovered L01/L02 SMILES files have only
   `CASP_ID` and `Canonical_smiles`; they do not encode the `P`/`A`/`PA` task column.
   Keep tasks unset in generated screening targets and confirm them before serializing LG.

## Full-library materialization

`target.yaml` stays a 3-ligand representative spec. Build the full screening input with
the explicit, provenance-preserving preprocessor:

```bash
uv run python scripts/build_ligand_series_target.py \
  --template data/targets/L01/target.yaml \
  --library data/targets/L01/ligands.smi \
  --out data/targets/L01/screening.accepted.yaml \
  --provenance data/targets/L01/screening.provenance.json \
  --allow-quarantine
```

The `monatomic_counterion_parent_v1` policy removes a component only when the row has
one carbon-containing component and every other component is one of Li/F/Na/Cl/K/Br/I.
It preserves the original CASP identifier, raw SMILES, selected parent, discarded ions,
policy version, and source SHA-256 in the provenance sidecar. Everything else is
quarantined rather than silently split or normalized. For the current L01 file this
admits 1208 rows and quarantines `L011035` (sulfuric-acid multi-component form); L02
has 647 single-component rows.

## Receptor and submission readiness commands

Before any ligand-series docking, materialize the experimental receptor states
with their source checksum, selected model/chain, and retained non-polymer
components. These references deliberately stop before PDBQT conversion:

```bash
uv run casp17 prepare-receptors data/targets/L01/target.yaml --runs-root runs
uv run casp17 prepare-receptors data/targets/L02/target.yaml --runs-root runs
```

`L01` references retain Zn and are marked `metal_aware_required`. `L02` keeps
the observed `8RBL` CSO268+SAH state distinct from the `8RAQ` CYS268+SAM
sensitivity state; neither is a declared ligand-docking receptor.

Use the fail-closed preflight before constructing any LG bundle:

```bash
uv run casp17 series-preflight data/targets/L01/screening.accepted.yaml \
  --provenance-json data/targets/L01/screening.provenance.json \
  --ranked-json runs/L01/score/ranked.json \
  --gateway-contract-json config/casp_lg_gateway_contract.json \
  --out runs/L01/submit/preflight.json
```

The command writes a structured report rather than guessing `P`/`A`/`PA`, a
ligand ordinal convention, or the gateway's bundle format. It requires explicit
task coverage, a complete one-to-one ligand rank, no unresolved quarantine, a
verified gateway contract, and a wired per-ligand LG bundle writer before
reporting ready.

## Verification ladder
- Unit: `io/target.py` schema round-trip; `ligand_screen.rank_ligands` ordering; writer
  series-mode round-trip through `validator.py`.
- Integration (GPU node only): `prepare_series_inputs` → Boltz fan-out smoke on a 3-ligand
  toy series.
- `make lint` + `make typecheck` clean.
