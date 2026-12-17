# Pipeline Architecture

This document is the source of truth for stage boundaries, inputs/outputs, and
design rationale. Every stage runs as a SLURM job (or a chain of jobs) and writes
into `runs/<target>/<stage>/`. The orchestrator is `casp17 run`.

For how the agent's pre-fold target research becomes a pocket the docking stage
actually docks into — and how the surviving poses are ranked and gated — see
[`research_pose_selection.md`](research_pose_selection.md).

## Overview

```
parse → search ─┬─► fold (A: cofolding ensemble) ─────────────┐
                │           │                                  │
                │           └─► pocket detection (3c) ─────┐   │
                │                  ▲    ▲    ▲             │   │
                │                  │    │    │             ▼   │
                ├─► template (B) ──┼────┼────┘ ── direct dock (C)─►─┐
                │                  │    │                            │
                │                  │    │                            │
                │            template  cofolding  P2Rank             │
                │            ligand    ligand     ML                 │
                │            (top trust) (mid)    (fallback)         │
                │                                                    │
                └────────────────────────────────────────────►─score─► submit
```

Three lanes feed one scoring stage. **Pocket detection (3c) is the join point**:
template superposition gives the strongest pocket prior, cofolding fills in when
templates are silent, P2Rank covers novel-chemistry tail. The scorer is the
**only** place pose tracks are mixed; up to that point each lane is independent
and can be re-run in isolation.

## Stage 1 — parse

**Input:** `data/targets/<id>/target.yaml`
**Output:** `runs/<id>/input/{target.json, receptor.fasta, ligand_<n>.smi, ligand_<n>.sdf}`

Responsibilities:
- Validate the YAML against `casp17.io.target.Target` (pydantic v2).
- Canonicalize SMILES (RDKit, neutralize, dearomatize-roundtrip, stereo retained).
- Generate a 3D conformer per ligand (RDKit ETKDG → MMFF94 minimize, top 5 conformers).
- Resolve ions / cofactors via CCD (`data/ccd/components.cif.gz`).
- Emit FASTA per receptor chain; emit one `ligand_<n>.sdf` per ligand instance.
- Initialize `runs/<id>/manifest.json`.

Failure modes to guard against:
- Multi-component SMILES (`.` separator) — split into independent ligands.
- Stereo undefined → flag and emit both enantiomers, score both.
- Non-standard residues → fall back to mmCIF lookup before erroring.

## Stage 2 — template search (3-axis, 2-pass)

**Input:** receptor FASTA, ligand SMILES, optional cofolding draft (Pass 2 only).
**Output:**
```
runs/<id>/search/
├── pass1/
│   ├── mmseqs.m8           # axis-S raw
│   ├── ligand_anchor.tsv   # axis-L raw
│   ├── jackhmmer/          # axis-D MSA (background, fed to fold lane)
│   └── shortlist.json      # merged hits (S + L)
├── pass2/
│   ├── foldseek.m8         # axis-F raw (after first cofolding)
│   └── shortlist.json      # final merged hits (S + F + L) with consensus boost
└── manifest.json           # DB build timestamps + tool versions
```

### Pre-built DBs (`data/templates/`)

Built once, refreshed weekly by `scripts/build_template_dbs.sh`. Holo-only:
apo PDB chains never enter the DBs because they have no pocket information for
Lane B to use.

| File                    | Contents                                       |
|-------------------------|------------------------------------------------|
| `pdb_seq.mmseqs2/`      | MMseqs2 DB of holo PDB chains, 30% clustered   |
| `pdb_struct.foldseek/`  | Foldseek DB of holo PDB chain mmCIFs           |
| `pdb_ligand.sqlite`     | `(pdb_id, chain_id, ccd, smiles, resolution, r_free, release_date)` |
| `ccd_fp.parquet`        | RDKit Morgan FP (2048-bit, radius 2) for every CCD code |

Update cadence: weekly cron during CASP17 season. New PDB releases land Wednesdays
UTC; the cron runs Thursday 03:00 KST. Build provenance recorded in `manifest.json`.

### Three search axes (run in parallel within a pass)

**axis-S — sequence (MMseqs2)**
- E-value ≤ 1e-3 (1e-4 in `quality`); max-seqs from preset.
- Output: `pdb_id`, `chain_id`, `seq_id`, `e_value`, `aln_len`.
- Strength: cheap, high precision on close homologs.
- Failure mode: novel-fold, low-identity homologs.

**axis-F — structure (Foldseek)** *— Pass 2 only*
- Query = best cofolding model from Pass 1 cheap fold.
- Score: `lddt`, `tm`, `prob`. Threshold `prob ≥ 0.7` (`quality` 0.5).
- Strength: catches mutation/chimera/distant homologs that S misses.
- Cost: ~2 min per query against 250k-chain DB.

**axis-L — ligand-anchored**
- For every CCD in `pdb_ligand.sqlite`, precomputed Morgan FP.
- Tanimoto vs. query SMILES → keep ≥ 0.4. Then RDKit `rdFMCS` MCS → keep
  `mcs_ratio ≥ 0.4`.
- Output: `pdb_id`, `chain_id`, `bound_ccd`, `tanimoto`, `mcs_ratio`,
  `mcs_atom_indices` (used later by Lane B for atom-mapped pose copy).
- Strength: works even when receptor has no detectable homolog. Sometimes the
  *only* signal for novel-receptor / known-chemotype targets.

**axis-D — deep MSA (JackHMMER, AF3 protocol)** *— not a template axis*
- Runs in the background during Pass 1; output feeds Lane A (AF3) MSA.
- Listed here because it shares search infrastructure, not because it produces
  templates.

### 2-pass flow

```
Pass 1 (parse 직후, cheap)              ┌─► Boltz-2 1-seed cheap fold
  axis-S + axis-L (parallel)  ─► merge ─┤   (its template channel + provides
  axis-D (background MSA)               │    fold for Pass 2)
                                        └─► axis-D continues for AF3

Pass 2 (cheap fold 도착 후)
  axis-F on cheap fold                ┌─► Lane B (template alignment)
  + axis-S, axis-L from Pass 1 ─► merge consensus ─┤
                                                   └─► Stage 3c (pocket prior)
```

Why two passes: Foldseek needs a structure; running it after a 1-seed Boltz-2
fold (~5 min) costs less than skipping it and missing distant homologs.

### Hit merging + consensus boost

Hits across axes are dedup'd on `(pdb_id, chain_id)`. Per-hit feature row:
`(seq_id, struct_lddt, mcs_ratio, axes_passed, bound_ccd, resolution, r_free)`.

Score for shortlist ranking (only — alignment uses raw cutoffs):

```
hit_score = w_S · σ(seq_id)
          + w_F · σ(struct_lddt)
          + w_L · σ(mcs_ratio)
          + λ   · max(0, axes_passed - 1)     # consensus boost
```

Defaults: `w_S = w_F = w_L = 0.30`, `λ = 0.10`. A hit clearing 2 axes earns
+0.10, all 3 earns +0.20 — equivalent to a sizeable bump in any single axis.

### Shortlist output

`shortlist.json` keeps the top-K hits (K = 25 `balanced`, 50 `quality`):

```json
{
  "target_id": "L1000",
  "pass": 2,
  "hits": [
    {
      "pdb_id": "1ABC", "chain_id": "A",
      "seq_id": 0.42, "struct_lddt": 0.81, "mcs_ratio": 0.72,
      "axes_passed": ["S","F","L"], "hit_score": 0.86,
      "bound_ccd": "STI", "resolution": 1.9, "r_free": 0.21,
      "mcs_atom_indices": {"target_lig": [0,1,2,...], "template_lig": [3,5,4,...]}
    }
  ]
}
```

Downstream contract:
- Lane B uses any hit with `mcs_ratio ≥ 0.4`.
- Stage 3c uses any hit with `mcs_ratio ≥ 0.4` (template-derived pocket source).
- Cofolding lane uses the top-N hits (N from preset) as template channel inputs
  for Boltz-2/2x and AF3 (only models that accept templates natively).

### Failure-mode guards (search-specific)

| Symptom                              | Cause                              | Action                          |
|--------------------------------------|------------------------------------|---------------------------------|
| `axes_passed = ["S"]` only, low seq_id | distant homolog, novel chemistry  | accept; Lane B silent, lean on A+C |
| `axes_passed = ["L"]` only           | novel receptor, known chemotype    | high-value hit; promote in 3c   |
| Pass 2 axis-F empty                  | cheap fold pLDDT < 50               | re-run Pass 2 after full Lane A; |
|                                      |                                    | if still empty, accept           |
| All hits same SCOP family + same lig | over-clustered DB                  | rebuild DB at 50% (not 30%)     |

## Stage 3 — fold (Lane A)

**Input:** receptor FASTA, ligand SMILES, MSA from Stage 2.
**Output:** `runs/<id>/fold/<model>/seed_<k>/sample_<j>/{*.cif, confidence.json}`

Cofolding ensemble (run in parallel, one SLURM array per model):

| Model     | Seeds × samples | Notes                                                |
|-----------|-----------------|------------------------------------------------------|
| AF3       | 5 × 5 = 25      | gold standard; baseline beat all CASP16 entries      |
| Boltz-2   | 5 × 5 = 25      | native affinity; fast (RTX 6000 Ada ~3 min/sample)   |
| Boltz-2x  | 5 × 5 = 25      | with steering potentials (geometry-aware)            |
| Chai-1    | 5 × 5 = 25      | independent training data, adds diversity            |
| Protenix  | 5 × 5 = 25      | open AF3 reproduction; CCD ligand support            |

Total: 125 candidate complexes per target.

Each model returns `(structure_cif, plddt, ipTM, ranking_score, ligand_block_idx)`.
Confidence values are **not directly comparable across models** — they are calibrated
in Stage 6 against a held-out PDB set.

## Stage 3b — template lane (Lane B)

**Input:** Lane A cofolding draft + Stage 2 shortlist (mcs_ratio ≥ 0.4).
**Output:** `runs/<id>/dock/template_align/<pdb_id>/{aligned.sdf, fragment.sdf}`

Procedure:
1. Superpose template receptor onto cofolding draft (gemmi CA superposition,
   CE-align fallback for low-identity hits).
2. Compute MCS (RDKit `rdFMCS`) between template ligand and query ligand.
3. Copy MCS atom positions onto query ligand atoms; sample remaining atoms via
   constrained embedding (RDKit `EmbedMolecule(coordMap=…)`).
4. Local refinement: 200 steps of MMFF94 in the template pocket + 1 round of Vina
   `--score_only` to filter clashes.
5. Keep top-3 aligned poses per template; emit ≤ 15 poses across templates.

Why this lane wins on familiar chemistries: ClusPro LigTBM proved 0.69 lDDT-PLI
in CASP16 on this exact recipe. Template lane is silent when no template clears
the MCS bar; Lane A + C carry those targets.

## Stage 3c — pocket detection (multi-source consensus)

**Input:** Lane A best receptor + Lane B superposed templates.
**Output:** `runs/<id>/dock/pockets.json` (ranked list of `(center, radius, source, confidence)`)

Pocket sources, in order of trust:

1. **Manual override (`source: manual`)** — optional explicit pocket hints.
2. **Research (`source: research`)** — catalytic/functional residues from the
   research briefing, grounded on folded models by deterministic atom lookup.
3. **Template-derived (`source: template`)** — bound-ligand centroids from
   retained template poses, transformed to the canonical docking receptor frame.
4. **Co-folding (`source: cofolding`)** — ligand centroids collected from staged
   co-folding models and transformed to that same frame.
5. **P2Rank (`source: p2rank`)** — predicted pockets on the docking receptor,
   when the executable and a suitable receptor are available.

Selection rules feeding Lane C — **dock every surviving pocket**:
- Cluster candidates within each source by single linkage at 4 Å by default.
- Cross-source dedupe: any two centres within `cross_source_dedupe_a` (default 6 Å)
  are merged; the higher-trust source wins (manual > research > template > cofolding > p2rank).
- The dedup'd list is sorted by `(source_priority, confidence)` and capped at
  `max_pockets` (CLI default 8; YAML presets declare fast=3, quality=12, which
  must be passed to the caller to take effect) — a *safety* limit, not a quality
  filter. The retained count depends on available candidates.
- **No further pruning** before docking. Wrong pockets are filtered downstream:
  PoseBusters, consensus clustering and pose-quality ranking evaluate the resulting
  poses. Keeping alternative sites avoids discarding a correct pocket solely
  because a geometric detector ranks it below another cavity.
- `priority_rank` is stored in `pockets.json`; it controls pocket ordering and
  retention, not a separate term in the LSCORE formula.

Why we don't cut harder: CASP16 retrospectives show two competing failure modes
— (a) P2Rank/SwinSite picked the wrong cleft (one ClusPro report cites 37 Å
pocket-centre error), and (b) hand-tuned single-pocket pipelines missed cases
where the true pocket was the second-best ML hit. Docking every dedup'd pocket
sidesteps both. Template ligands observed in homologous PDB entries are the
strongest single prior we have, so they go first; cofolding fills in when
templates are silent; P2Rank is the safety net for novel-chemistry tail.

## Stage 3d — direct dock lane (Lane C)

**Input:** best receptor from Lane A + ranked pockets from Stage 3c.
**Output:** `runs/<id>/dock/{vina,diffdock}/pocket_<i>/seed_<k>/poses.sdf`

Two tools, run in parallel per surviving pocket:
- **AutoDock Vina** with 5 seeds. Box: 22.5 Å cube centred on pocket centroid,
  spacing 0.375 Å.
- **DiffDock-L** with 40 generated poses, re-ranked by `confidence_model_score`.
  DiffDock-L receives the pocket as a soft constraint (centre + radius), not a
  hard box.

Per-pocket outputs are merged in Stage 4; the pocket index travels with each pose
in the manifest so we can reason about disagreement downstream.

## Stage 4 — pose validity (PoseBusters)

**Input:** every pose from Lanes A, B, C.
**Output:** `runs/<id>/score/posebusters.json`

PoseBusters checks: chemistry (valences, bond lengths/angles), intermolecular
(no protein-ligand clash, plausible binding distance), intramolecular (no internal
clash, planar aromatics). Poses failing **structural** checks are dropped; poses
failing only **soft** checks (e.g. minor bond strain) are kept with a penalty.

Reduction target: 125+ raw poses → ~50 valid candidates.

## Stage 5 — consensus clustering

**Input:** valid poses from Stage 4.
**Output:** `runs/<id>/score/clusters.json`

Procedure:
- Pairwise symmetry-corrected RMSD (heavy atoms only, RDKit `GetBestRMS`).
- Hierarchical clustering (average linkage), cutoff = 2.0 Å.
- Initial cluster representatives are medoids. The scoring stage replaces each
  with the member maximizing pose quality plus pocket pLDDT before ranking.

Why this matters: CASP16's MULTICOM_ligand showed unsupervised consensus is the
strongest pose-ranking signal *when no labels exist*. Cluster size correlates with
pose correctness more reliably than any single-model confidence.

## Stage 6 — pose-quality and consensus ranking

**Input:** clustered valid poses and per-pose quality/confidence signals.
**Output:** `runs/<id>/score/ranked.json`

Pose quality blends GNINA CNN, PoseBusters validity, torsional strain and metal
coordination with weights 0.50/0.20/0.15/0.15. Without a GNINA value, the remaining
three signals use weights 0.45/0.30/0.25. `score/ranker.py` combines pose quality,
consensus and pocket pLDDT and applies a sigmoid transform; this is not by itself
evidence of a statistically calibrated probability of pose correctness.

`z = 0.6 · z_consensus + 0.3 · z_ranker + 0.1 · z_plddt_pocket`

`LSCORE = sigmoid(4 · (z - 0.5))`

These are the implemented weights, not a claim of retrospective optimization.

## Stage 7 — affinity ensemble

**Input:** valid poses + per-model affinity readouts.
**Output:** `runs/<id>/score/affinity.json`

Inputs that vote on Kd (nM):
- Boltz-2 native affinity head (per pose).
- Boltz-2x native affinity head (per pose).
- Vina docking score → Kd via empirical calibration.
- (Optional v2) trained affinity GNN on the top cluster.

Aggregation: log-space (geometric) mean across surviving poses, weighted by
`LSCORE`. Outliers > 2σ are dropped before averaging.

`AFFNTY <Kd_nM> aa` is written into MODEL 1 only. Models 2–5 omit AFFNTY.

## Stage 8 — submission writer

**Input:** top-5 poses (cluster reps, ranked by `LSCORE`).
**Output:** `submissions/<target>.lg` + `submissions/<target>.audit.json`

Each MODEL block contains:
- Receptor `ATOM` records (Lane A's top structure, B-factor = pLDDT × 100).
- `TER`.
- One `LIGAND <n> <NAME>` + `LSCORE <0..1>` + MDL block per ligand instance.
- MODEL 1 only: `AFFNTY <Kd_nM> aa`.
- `END` per MODEL.

Validator (`casp17 validate-submission`) before write:
- PFRMAT/TARGET/AUTHOR/METHOD lines well-formed.
- 1 ≤ MODEL count ≤ 5.
- Every `LIGAND` has a matching MDL block ending in `M  END`.
- Atom count in MDL counts line == bond block atom count.
- Every receptor chain matches input FASTA (length + first/last residues).
- LSCORE ∈ [0, 1]; AFFNTY positive and units in {aa, ra, lr}.

## Stage budgets (per target, RTX 6000 Ada × 4)

| Stage              | Wall-clock     | GPU-hours |
|--------------------|----------------|-----------|
| parse              | < 1 min        | 0         |
| search             | 5–15 min       | 0         |
| fold (A)           | ~90 min        | ~6        |
| template B         | 10–30 min      | 0         |
| pocket detect (3c) | < 5 min        | < 0.1     |
| direct C (~5 pockets) | 45–60 min   | ~3        |
| score              | 5 min          | < 0.5     |
| submit             | < 1 min        | 0         |
| **total**          | **~3 h**       | **~10**   |

All-pocket docking adds ~1 GPU-hr vs. single-pocket; budget still leaves headroom
for re-runs.

## Failure-mode index

| Symptom                              | Likely cause                          | First action                                  |
|--------------------------------------|---------------------------------------|-----------------------------------------------|
| Lane A: pLDDT < 50 at pocket         | poor MSA depth                        | re-run Stage 2 with relaxed E-value           |
| Lane B: zero templates pass MCS      | novel chemistry                       | accept; rely on A + C                         |
| Lane C: Vina poses all clash         | wrong pocket                          | promote secondary pocket from Stage 3c        |
| Stage 3c: only P2Rank pockets exist  | no usable templates                   | accept; flag target for manual review         |
| Template + cofolding pockets disagree| ambiguous binding site                | run Lane C on both (top-2)                    |
| Stage 4: > 80% poses fail PoseBusters| ligand 3D embedding bad               | re-run Stage 1 conformer with deeper sampling |
| Stage 5: 1 cluster, all poses similar| over-confident model collapse         | inject DiffDock-L with larger T-schedule      |
| Submission validator fails           | MDL atom/bond count drift             | regenerate from cluster rep, never hand-edit  |

## Open questions (tracked in `docs/decisions/`)

- ADR-001: do we run AF3 with custom MSAs or DeepMind-server MSAs?
- ADR-002: GNN ranker training set composition (CASP15+16 retro vs. PoseBusters-PDB).
- ADR-003: when to use Lane A's *predicted* ligand pose as a soft constraint into Lane C.
