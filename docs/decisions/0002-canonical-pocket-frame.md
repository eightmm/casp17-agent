# ADR-0002: One coordinate frame for pocket detection + docking

- **Date:** 2026-07-06
- **Status:** Accepted
- **Decider:** sjm (sjm0775@snu.ac.kr)
- **Stage:** dock (pocket detection → Lane C)

## Context

Lane C already docks every pocket against a SINGLE receptor —
`lane_c._pick_receptor_pdb(run_dir)` returns the first cofold receptor (e.g.
`dock/cofold/boltz2/boltz2_000_m0.receptor.pdb`). Call this the **docking frame**.

But the pocket centres handed to it come from several different frames:

| source | where the centre lives | frame |
| --- | --- | --- |
| template (Lane B) | superposed template ligand centroid | Lane B *draft* frame |
| cofolding | per-model `staged/model_*.cif` ligand centroid | each model's own frame |
| p2rank | run on the first cofold receptor | ~docking frame (by luck) |
| research (ADR-0001 prior) | catalytic residue on a reference cofold model | ~docking frame (by luck) |
| manual (`pocket_hint.yaml`) | operator-supplied | operator's frame |

Empirically on T2409: docking-frame `Ser157 OG = (2.4, -5.5, 5.2)`, but the top
`pockets.json` **template** centre is `(20.8, 42.5, 96.8)` — a completely
different frame. So Lane C docks the **strongest prior (template) at the wrong
place relative to its receptor**; those vina poses land in empty space and are
filtered downstream. The pipeline still produces good answers only because the
**cofold-native** poses (the co-folded ligand already in the model) carry it —
the template/vina lane is largely wasted, and cross-source pocket clustering is
noise. This also blocks the ADR-0001 research prior from being frame-correct in
general (it works today only because its reference model happens to equal the
docking receptor).

The full canonicalisation machinery already exists — `score/superpose.py`
(`superpose_receptors` Kabsch/CA, `transform_mol`, `transform_pdb_block`) and
`score/collect.py` uses it — but only at **scoring**, after docking. Too late.

## Decision

Establish ONE reference frame for the whole dock stage — the **Lane C docking
receptor** (`_pick_receptor_pdb`) — and express every pocket centre in it before
`detect_pockets`. Reuse the existing `superpose_receptors` + `RigidTransform`.

Concretely, in `_detect_pockets_for_run`:

1. Resolve `canonical = _pick_receptor_pdb(run_dir)` once (shared with Lane C so
   the receptor the boxes are defined against is the receptor docked against).
2. **template centres — superpose with a strict homology gate.** `align_for_target`
   places the query ligand in each template's own *crystal* frame. We superpose
   the template receptor onto `canonical` (`superpose_receptors(min_run=20)`) and
   transform the centroid. A **true structural homolog** shares a long contiguous
   residue run and frames correctly; a **ligand-similarity hit** (axis-L) in an
   unrelated protein shares only 3–5 residues by chance — below `min_run=20` it is
   dropped, so it can no longer inject a wrong-frame pocket. Measured on T2409:
   same-protein cofold run = 472; all 7 ligand-similarity templates run = 3–5
   (dropped, incl. a 1UR9/calmodulin false-positive that a `min_run=5` gate would
   have wrongly accepted at rmsd 0.19 over coincidental residues).

   Note: this correctly frames pocket *centres*. The template *pose itself* (its
   ligand coordinates, used as a MODEL candidate) is still in the template crystal
   frame for unrelated hits — a separate concern tracked for a future ADR
   (search-alignment-based pose transfer).
3. **cofold centres** — superpose each `staged/model_*.cif` onto `canonical`,
   apply to that model's ligand centroid.
4. **p2rank** — run on `canonical` (already does, made explicit).
5. **research** — ground on `canonical` directly (already ~there; make the
   reference the docking receptor, not an arbitrary `model_0`).
6. **manual** — leave as-is; document that `pocket_hint.yaml` must be in the
   predicted-receptor frame.

Superposition that fails (no CA correspondence — e.g. a template too divergent)
drops that single centre with a log, never the whole run (fail-soft).

## Alternatives considered

- **A — Full early canonicalisation stage** (superpose ALL models + templates to
  one reference right after fold; run the entire dock stage in it). Cleanest
  conceptually, and would also de-noise multi-model consensus, but larger blast
  radius (new stage, rewire fold→dock, touch collect.py). Deferred; ADR-0002 is
  the minimal subset that fixes the actual docking-frame mismatch.
- **B (chosen) — Transform pocket centres into the existing docking frame.**
  Docking is already single-receptor, so only the centres are wrong. Contained to
  `_detect_pockets_for_run`; reuses `superpose_receptors`. Low risk, high value.
- **C — Do nothing / keep research on its lucky frame.** Rejected: leaves the
  template prior mis-framed for every target and the research prior fragile.

## Consequences

- Positive: the template prior (strongest single pocket signal) is finally docked
  in the right place → better poses, less wasted vina compute. Cross-source
  pocket clustering becomes meaningful. Research prior is frame-correct by
  construction, not by luck.
- Positive: no new stage; scoring-time `collect.py` alignment is unaffected
  (still runs as the final safety net).
- Negative / risk: superposing a divergent template onto the target receptor can
  be ill-conditioned (different sequences). Mitigated by CA-subset Kabsch +
  fail-soft drop; Lane B already superposes template→draft, so the operation is
  known-viable. Needs a GPU smoke re-run to confirm pose quality.
- Neutral: `manual` hints remain the operator's responsibility to supply in the
  predicted-receptor frame (documented).

## Scope / work items

1. `dock/pocket.py`: no signature change (already has `research_centers`); ensure
   sources are frame-consistent by construction.
2. `cli._detect_pockets_for_run`: resolve `canonical` via `_pick_receptor_pdb`;
   transform template + cofold centres into it; point p2rank + research at it.
3. `research/pocket_prior.py`: accept an explicit reference receptor (the
   canonical) instead of `_reference_cif`'s `model_0` guess.
4. A small `_transform_centre(receptor_src, canonical, centre)` helper (superpose
   + `RigidTransform.apply`), fail-soft.
5. Tests: a synthetic two-frame case (same structure translated) → centres
   converge after transform; fail-soft when superposition raises.
6. Verify on T2409 (no GPU): after the fix, template + cofold + research centres
   for the catalytic site cluster together near the docking-frame catalytic
   coordinate `(≈2–3, −4…−6, 5)`, instead of scattering across frames.

## References

- `dock/lane_c.py::_pick_receptor_pdb`, `run_lane_c`
- `cli._detect_pockets_for_run`, `dock/pocket.py::detect_pockets`
- `score/superpose.py` (`superpose_receptors`, `RigidTransform`, `transform_*`)
- ADR-0001 (research prior), `runs/T2409/dock/pockets.json` (frame-mismatch evidence)
