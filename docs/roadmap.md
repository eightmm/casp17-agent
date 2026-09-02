# Roadmap

CASP17 timeline (UTC, converted to KST where useful).
Today's anchor: **2026-04-27 (KST)** — first day of CASP17 target release.

## Hard dates

| Date            | Event                                          |
|-----------------|------------------------------------------------|
| 2026-04-13      | Server connectivity testing window opened      |
| 2026-04-27 → 05-01 | First targets released                       |
| 2026-04-27 → 07-31 | Targets released continuously, 2–4 weeks each window |
| 2026-08-31      | Modeling season closes (final submissions)     |
| 2026-09-01      | Experimental coordinates due to CASP           |
| Early 2026-09   | Methods abstracts due (for conference recognition) |

Submission window per target: **2–4 weeks** from release.

## Build phases (this repo)

### Phase 0 — bootstrap (now → 2026-05-01)

- [x] Project skeleton + docs (this commit)
- [ ] `casp17 status` returns clean
- [ ] `casp17 parse` accepts a synthetic target.yaml
- [ ] Smoke fixture under `tests/fixtures/L_TEST/` (1 chain, 1 small ligand)
- [ ] CI on master (lint + non-GPU tests)

Exit gate: `make sync && make test` is green and `casp17 parse data/targets/example/target.yaml` writes a valid `runs/example/input/`.

### Phase 1 — Lane A (cofolding) end-to-end (2026-05-01 → 05-10)

- [ ] External tool venvs: AF3, Boltz-2, Boltz-2x (Chai-1, Protenix optional in this phase)
- [ ] `casp17 fold <target> --models boltz2` runs Boltz-2 with 1 seed × 1 sample on test partition
- [ ] CIF → manifest hookup; pLDDT extraction
- [ ] AF3 wrapper with custom MSA path

Exit gate: end-to-end Lane A on a real released target with one MODEL extracted.

### Phase 2 — search + lane B (template) (2026-05-10 → 05-20)

- [ ] MMseqs2 + Foldseek wrappers; reuse existing PDB DBs if available, else build
- [ ] rcsb ligand index (sqlite) for ligand-aware filtering
- [ ] Template alignment + MCS pose copy + local refinement
- [ ] Lane A + B merge into a single pose set

Exit gate: ≥ 1 template-derived pose lands in submission for a target with PDB homologs.

### Phase 3 — lane C (direct docking) (2026-05-20 → 05-25)

- [ ] Vina wrapper with 5-seed ensemble
- [ ] DiffDock-L wrapper
- [ ] Pocket detection (P2Rank + cofolding-centroid fallback)

Exit gate: docking against the cofolding receptor produces 5+ valid poses.

### Phase 4 — scoring + submission (2026-05-25 → 06-05)

- [ ] PoseBusters filter (Stage 4)
- [ ] Consensus clustering (Stage 5)
- [ ] GNN re-ranker v1 = GNINA (Stage 6)
- [ ] Affinity ensemble (Stage 7)
- [ ] LG writer + validator (Stage 8)

Exit gate: full pipeline on the smoke target produces a validator-clean LG file.

### Phase 5 — calibration + harden (2026-06-05 → 06-30)

- [ ] CASP15+16 retrospective eval; weight tuning for `LSCORE`
- [ ] Per-stage timing and reliability metrics into `runs/<id>/manifest.json`
- [ ] Submission audit script that diffs LG vs target spec
- [ ] Manual-review hook for membrane / unusual targets

Exit gate: lDDT-PLI ≥ 0.65 mean on CASP15+16 held-out targets.

### Phase 6 — competition (2026-06-30 → 08-31)

- Submit every released target within its window.
- Daily triage of in-flight targets (≤ 30 min/day).
- Weekly retrospective: which lane carried, where consensus disagreed, what to tune.
- Freeze pipeline 2026-08-15; only data fixes after that.

## Risks

| Risk                                              | Mitigation                                         |
|---------------------------------------------------|----------------------------------------------------|
| AF3 weights gated by request form                 | start with Boltz-2 + Chai-1; OpenFold-3 fallback   |
| GPU queue contention on the main GPU partition   | use a large-memory partition for AF3, a short one for smoke |
| Submission-format change vs CASP16                | re-fetch `predictioncenter.org/casp17/format` weekly until first submission |
| Single-target pipeline failure burns the window   | resilient stages; manual override path documented  |
| Membrane / novel chemistry targets                | flag list + manual lane-B-only mode                |

## Out of scope (intentionally)

- Custom-trained cofolding models (we are not GPU-rich enough; rely on open weights)
- Nucleic-acid–ligand category (different target subset)
- Affinity-only targets (we cover them as a side effect of the pose pipeline)
