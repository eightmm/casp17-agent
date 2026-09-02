# CASP17 L01/L02 structure-guided screening strategy

## Decision

Do **not** launch an immediate ligand-docking screen for either target. The
best next research task is to **specify L02 receptor calibration**, using
observed 8RBL (CSO268 + SAH) for a future SAH-redocking protocol and 8RAQ
(CYS268 + SAM) as an independent future sensitivity/redocking reference. Do
not execute or interpret calibration until receptor/cofactor preparation,
engine/version/settings/seeds, pose selection, and the heavy-atom RMSD success
threshold are frozen. Do not construct or interpret an unobserved CSO+SAM
hybrid receptor.

This is deliberately narrower than a 40-ligand screen. Retained SAH occupies
the observed cofactor state, so ligand docking is not justified until a
geometrically separate ligand site and cofactor-overlap rule are specified. If
SAH is removed, the resulting receptor must be described as a modeled state,
not as the observed 8RBL complex.

L01 is the second route. It has excellent experimental BFT1 coordinates, but
the catalytic zinc is central to the chemistry: raw AutoDock Vina energy is not
a metal-coordination-aware affinity proxy. Its smoke test therefore requires a
metal-aware or coordination-constrained pose criterion before any ranking claim.

## Evidence

- [8RBL](https://www.rcsb.org/structure/8RBL) is a 1.55 Å MmaA1 crystal
  structure containing `CSO 268` and SAH. The reproducible exact-sequence
  mapping in `l02_target_to_8rbl_mapping.tsv` maps CASP target C253 to this
  residue. The saved official L02 target snapshot explicitly specifies C253 as
  oxidized (CSO).
- [8RAQ](https://www.rcsb.org/structure/8RAQ) is a 1.40 Å MmaA1 structure
  containing SAM and `CYS 268`; it is retained only as an experimental
  CYS+SAM sensitivity state and a SAM-redocking control.
- [8WEM](https://www.rcsb.org/structure/8WEM) is a 1.80 Å BFT1 structure; its
  primary citation identifies catalytic zinc as the nanobody interaction site.
  The local 8WEM file contains Zn. [9XVH](https://www.rcsb.org/structure/9XVH)
  is an independent 1.94 Å mature BFT1 structure and also contains Zn.
- The accepted libraries are chemically small (median 14 heavy atoms, maximum
  22). L01 has 1,208 accepted entries and one deliberately quarantined sulfate
  form; L02 has 647 accepted entries. The full `screening.accepted.yaml` panel
  records carry no task code, even though the representative target YAML has
  `PA`; this artifact cannot make an LG submission from the full panels.
- The release audit verifies that 8WEM (2024-09-25), 9XVH (2026-01-07), 8RAQ
  (2024-12-11), and 8RBL (2024-12-11) all predate the saved 2026-07-07 CASP
  target-entry snapshots.

## Prepared future panels and current gates

| Target | Prepared panel | Current gate | Interpretation boundary |
|---|---|---|---|---|
| L02 | 20 supplied-formally-cationic fragments plus 20 MW/heavy-atom/hetero-atom-matched non-cationic comparators | Before any redocking, freeze receptor/cofactor preparation, engine/version/settings/seeds, pose selection, and heavy-atom RMSD threshold. Before ligand docking, additionally fix the site, retained/removed cofactor decision, protonation, grid, clustering/RMSD, overlap rule, and arm-level statistical test. | The panel is a future heterogeneous supplied-microstate comparator, not evidence for a causal charge effect or affinity enrichment. No calibration result can drive a screen decision before these rules are frozen. |
| L01 | 20 carboxyl-bearing fragments plus 20 property-matched non-carboxyl controls | Establish a metal-aware/coordination-constrained method and cross-template pose criterion. | Raw Vina energy alone must not rank metal-binding candidates. |

The deterministic panels are in `candidate_panels.tsv`. They are a diversified
testing set, **not** a predicted affinity ranking. Carboxyl for L01 and supplied
positive formal charge for L02 are chemistry priors that may be falsified.

## Blockers before execution

1. Select an L02 ligand site and explicitly decide whether SAH remains. If it
   remains, document a geometrically separate site and ligand–SAH overlap rule;
   if removed, validate and label the resulting modeled receptor state.
2. Before a ligand run, freeze the chain/model, protonation, grid center and
   dimensions, Vina version/exhaustiveness/seeds, pose clustering/RMSD, the
   arm-level estimand, and its exact/CI decision rule.
3. Confirm the CASP ligand-series task codes and upload protocol. The current
   pipeline's series rank/LG components are not yet wired to the CLI.
4. Confirm the L01 catalytic-Zn box in both 8WEM and 9XVH, then choose a
   metal-aware protocol; using standard Vina without a coordination criterion
   is an interpretation-changing method error.

No GPU/Slurm work, docking, cofolding, affinity prediction, or CASP submission
was run for this artifact.
