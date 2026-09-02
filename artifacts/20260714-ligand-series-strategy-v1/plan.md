# Structure-guided strategy selection for CASP17 L01/L02

## Question

Which target should receive the first small, structure-guided docking smoke
test, and what ligand panel could falsify the chemistry-based prior before a
full library screen?

## Evidence boundary

This run uses only the recovered CASP ligand libraries, their generated
provenance sidecars, and local/public experimental structures released before
the CASP targets. It does not run docking, cofolding, or an affinity model and
does not claim experimental binding, potency, or a CASP rank.

## Registered research hypotheses

1. **H-L02 (receptor-calibration planning route):** The observed 8RBL MmaA1
   state (CSO268 + SAH) is a valid oxidation-state-compliant reference for a
   future SAH-redocking protocol. This artifact does not register or execute
   that protocol: receptor/cofactor preparation, engine/version/settings/seeds,
   pose selection, and heavy-atom RMSD threshold remain a required next
   specification. No calibration result may support a downstream decision until
   those rules are frozen. It is not a ligand-docking hypothesis because
   retained SAH occupies the observed cofactor state and no ligand site or
   alternative state has been justified.
2. **H-L01 (secondary route):** A carboxyl-bearing fragment panel is a
   chemistry prior for a future metal-aware BFT1 study, not an exhaustive ZBG
   set. It cannot be tested with unconstrained Vina scoring alone.

## Prediction, baseline, and smallest falsifying run

| Route | Prediction | Baseline | Current gate | Stop / revise condition |
|---|---|---|---|---|
| L02 | SAH redocking preserves the deposited 8RBL cofactor pose; 8RAQ SAM redocking is an independent sensitivity check. | Deposited cofactor coordinates, not the ligand panel. | Define the selected ligand site, receptor state, chain/model, protonation, grid center and dimensions, docking version/settings, pose clustering/RMSD, and cofactor overlap rule before proposing ligand docking. | Do not dock the 40 ligands while SAH is retained unless the chosen site is geometrically separate and the overlap rule is documented. If SAH is removed, label the receptor as a modeled, not observed-complex, state. |
| L01 | A future carboxyl-prior panel could produce plausible Zn-approach geometries across 8WEM/9XVH. | 20 property-matched non-carboxyl controls. | A metal-aware/geometry-constrained method, not raw Vina energy, must be available. | No validated Zn treatment or poor cross-template pose agreement. |

No ligand-docking effect size, statistical test, or rank rule is registered in
this artifact. Those depend on the prospective ligand-site and receptor-state
choice above. The 8RAQ CYS+SAM and 8RBL CSO+SAH states must not be combined
into an unobserved CSO+SAM hybrid receptor.
No full-library run is authorized by this plan.

## Approved local scope

- Read local inputs and PDB coordinates already present in the workspace.
- Run a small RDKit/gemmi analysis in the existing `uv` environment.
- Write this artifact bundle only.

## Blocked scope

- No package installation, coordinate downloads, GPU/Slurm allocation, external
  submission, account login, or full docking screen.
