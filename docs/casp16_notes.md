# CASP16 Lessons (what to copy, what to avoid)

These notes are the empirical foundation behind `pipeline.md`. They were compiled
from CASP16 assessment papers and group method papers (links at bottom). Update
when CASP17 papers land.

## Top-line numbers

| Group / method            | Mean lDDT-PLI | Notes |
|---------------------------|---------------|-------|
| **AlphaFold3 (baseline)** | **0.80**      | Beat every CASP16 entry. Bar to clear. |
| ClusPro / Kozakov–Vajda   | 0.69          | LigTBM (template-based) + ML rescoring + diffusion local resampling |
| CoDock                    | ~0.65         | Template-based docking + GNINA scoring |
| Huang-HUST                | ~0.62         | Template-aware physics + ML hybrid |
| MULTICOM_ligand           | 0.58 (median) | DiffDock-L + DynamicBind + RFAA + NeuralPLexer + FlowDock; 5th place |
| Boltz-1 (reference)       | 0.52          | Lone-cofolder reference run |
| RoseTTAFold-AllAtoms      | 0.37          | Lone-cofolder reference run |

Affinity (Kendall's τ in Stage 1): MULTICOM_ligand 0.32, also 5th.

## Key takeaways

### 1. AlphaFold3 is the floor, not the ceiling

The CASP16 baseline running AF3 alone outperformed every submission. **Any
pipeline that does not include AF3-class cofolding is starting in the negatives.**
The winning strategy in our pipeline is to *complement* AF3 with template-based
docking on targets where templates exist, and direct docking on novel chemistries.

### 2. Templates still win on familiar chemistries

ClusPro LigTBM scored 0.69 by aggressively exploiting PDB templates: superpose →
copy MCS atoms → local refine → ML rescore. Our **Lane B (template alignment)**
implements exactly this, with the explicit guard that it is *silent* when no
template clears the MCS bar (so it never hurts novel-chemistry targets).

### 3. Pose ranking is the bottleneck

Multiple groups generated good poses but ranked them poorly. MULTICOM_ligand's
ranking was *unsupervised consensus* (pairwise RMSD across DL methods) — that
single trick was worth more than any single-model confidence. We bake this in
as **Stage 5 (consensus clustering)** before any learned ranker.

### 4. PoseBusters filtering is non-optional

Several groups submitted physically impossible poses (broken valences, ring
strain, intra-clashes). Assessors penalize these even when geometry-to-target is
close. **Stage 4 PoseBusters is a hard filter, not advisory.**

### 5. Ensembling > any single model

No single model wins on all targets. AF3 dominates means; on specific targets
(membrane proteins, novel ligand chemistry) it badly underperforms. We run
4–5 cofolders × 5 seeds × 5 samples = 100–125 candidates per target, and let the
ranker pick. The marginal cost is GPU-hours; the marginal benefit is robustness
on the hard tail.

### 6. Membrane proteins are still broken

MULTICOM_ligand explicitly noted "deep learning-based docking methods trained on
common subsets of the PDB" struggle here. Plan a manual review hook for any
target whose UniProt annotation includes "transmembrane" — drop direct lane,
double-weight template lane on close homologs.

### 7. Affinity is harder than pose

Best Kendall's τ in CASP16 affinity was 0.32. Translation: even the winners barely
beat random on individual ranking. We hedge by:
- Reporting AFFNTY only on MODEL 1 (the highest-confidence pose).
- Using a log-space ensemble (not arithmetic mean) over Boltz-2 / 2x heads.
- Falling back to relative ranking (`ra` or `lr`) if the target spec asks.

### 8. Pocket detection failures cascade

CASP16 retrospectives show that several pose failures trace to pocket
mis-identification (P2Rank picked the wrong cleft → docking confined to wrong
box → all poses wrong). Our pipeline keeps the **top-2 pockets** for direct lane
and uses Lane A's predicted ligand centroid as a third candidate.

### 9. Speed enables iteration

Boltz-2 ~3 min/sample on RTX 6000 Ada. AF3 ~10 min/sample. Plan one full pass
per target inside 3 hours so we can re-run on flagged failures before deadline.
That's the budget calculation in `pipeline.md`.

## Concrete decisions inherited from CASP16

| Decision                                                     | Rationale                |
|--------------------------------------------------------------|--------------------------|
| Use 4 cofolders, not 1                                       | takeaway #5              |
| Template lane is gated on `mcs_ratio ≥ 0.4`                  | LigTBM thresholding      |
| Consensus clustering before learned ranker                   | takeaway #3              |
| PoseBusters as hard filter                                   | takeaway #4              |
| Log-space Kd ensemble over Boltz heads                       | takeaway #7              |
| Dock every dedup'd pocket (template + cofolding + P2Rank), no quality cut | takeaway #8 — wrong pocket cascades; downstream filters absorb the cost |
| AFFNTY on MODEL 1 only                                       | CASP16 community norm    |

## Things we explicitly avoid

- **Hand-tuning per target.** Reproducibility matters; pipeline must be deterministic
  given a config + seed.
- **Single-source confidence.** Calibrate every score on a held-out CASP15+16 set.
- **Aggressive minimization on the receptor.** Drift from AF3's predicted backbone
  hurts more than it helps; only ligand atoms are minimized in Stage 3b.
- **Submitting > 5 MODELs.** Spec caps it at 5; MODEL 1 is the high-conviction pose,
  2–5 cover divergent clusters.

## Sources

- *Assessment of Pharmaceutical Protein-Ligand Pose and Affinity Predictions in CASP16* — authorea/Wiley
- *Protein-ligand structure and affinity prediction in CASP16 using a geometric deep learning ensemble and flow matching* — PMC PMC12353915 (MULTICOM_ligand)
- *Modeling Protein–Protein and Protein–Ligand Interactions by the ClusPro Team in CASP16* — Wiley 10.1002/prot.70066
- *Ligand Binding Prediction on Pharmaceutical and Nucleic Acid Targets by the CoDock Group in CASP16* — Wiley 10.1002/prot.70032
- *Practical outcomes from CASP16 for users in need of protein-ligand prediction* — preprint
