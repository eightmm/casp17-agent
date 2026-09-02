# ADR-0001: Post-fold research (2nd pass) as a validate-results extension

- **Date:** 2026-07-06
- **Status:** Accepted
- **Decider:** sjm (sjm0775@snu.ac.kr)
- **Stage:** cross-cutting (reconcile / research + score)

## Context

Phase-1 target research (`casp17 research`, ADR-less feature, see
`src/casp17/research/agent.py`) runs pre-fold and writes `runs/<t>/research/`:
`report.md`, `slack.md`, `research.json`. `research.json` carries functional
hints the structural pipeline does not have — the homolog UniProt/PDB, the
**catalytic residues in target numbering**, and a `covalent_suspicion` flag.

But phase-1 has no receptor coordinates (pre-fold), so it cannot ground those
hints in 3D. The idea of a "2nd pass" is to use the hints once the fold exists.

Two hard facts constrain the design:

1. **Pose/binding-site validation already exists.** `casp17 validate-results`
   (`src/casp17/research/validate.py`, prompt `prompts/result_validation.md`) is
   a mature headless-agent feature: reconcile spawns it
   (`watch/runner.py:199`), it compares the predicted pose against known holo
   structures + literature, writes `runs/<t>/validation/verdict.json`, and
   Slack-posts the verdict once (`rec.sci_verdict`). The "pose verdict" half of
   a 2nd-pass research is therefore **already built**.
2. **Reconcile is advisory and post-run.** By the time reconcile runs, dock and
   score are finished and the LG is built. A pocket-ranking prior produced here
   **cannot re-rank the completed run** — it can only advise a re-run.

Chosen constraints (owner decisions, 2026-07-06): run at **reconcile on the
master** (network + `~/.claude` auth available; compute nodes may lack
internet), grounding by **LLM agent**, deliver **both** a pocket-ranking prior
and a pose verdict.

## Decision

Do **not** build a parallel feature. **Extend `validate-results`** to consume
`research.json` and add two functional checks that only phase-1 knowledge makes
possible, keeping everything advisory (never mutates the finished run).

Concretely, the reconcile-time validation agent additionally:

1. **Ingests `research.json`** as prior context (catalytic residues, homolog
   PDBs, `covalent_suspicion`) so it does not re-discover them and can be sharper
   + cheaper.
2. **Catalytic-proximity check** — grounds the catalytic residues on the folded
   receptor and measures distance from the top submitted pose's reactive/anchor
   atom to those residues. Reports pass/fail + the distance.
3. **Covalent-geometry check** — only if `covalent_suspicion.suspected`: does the
   pose place the warhead within bonding distance of the proposed residue? If so,
   emit an actionable **re-run recommendation** (enable reactive docking by
   adding a `covalent` block to `target.yaml`).
4. **Pocket recommendation (advisory)** — states which detected pocket contains
   the catalytic residue and whether the top pose sits there vs off-site; if
   off-site, recommends a re-run with a `pocket_hint.yaml` (coordinates the agent
   grounded this pass).

New `verdict.json` fields (additive, back-compatible): `catalytic_proximity`,
`covalent_geometry`, `pocket_recommendation`, `rerun_recommendation`
(`{should_rerun: bool, actions: [...]}`). Existing `verdict` enum unchanged.

Reconcile's existing one-shot Slack post is extended to surface
`rerun_recommendation` when `should_rerun` is true.

## Alternatives considered

- **A — In-pipeline stage (fold→research2→dock).** Would let the pocket prior
  actually re-rank the same run. Rejected: requires the LLM agent + DB/network +
  `~/.claude` auth on a compute node (likely no internet), and inserts a
  multi-minute non-deterministic call inside the GPU job. High blast radius.
- **B — New standalone `research2` feature.** Rejected: duplicates
  `validate-results` (pose verdict, reconcile spawn, verdict.json, Slack). Would
  fork two overlapping headless-agent flows.
- **C (chosen) — Extend `validate-results`, advisory at reconcile.** Safe,
  reuses the built flow, adds only the functional checks phase-1 enables.
- **Deterministic gemmi grounding** (instead of LLM) was considered for the
  coordinate math; owner chose LLM agent. A deterministic distance helper may
  still back the agent for the numeric checks (cheaper, reproducible) — optional.

## Consequences

- Positive: one validation flow, not two; verdict gains high-signal functional
  checks (catalytic proximity, covalent geometry) that geometry-only scoring
  cannot produce; covalent false-negatives get a concrete re-run path.
- Positive: nothing auto-mutates the pipeline — covalent/pocket stay human-gated
  (matches the global "ask before changing pipeline data flow" rule).
- Negative: the pocket-ranking prior is **advisory only** for the current run; to
  improve *this* run's ranking it must move in-pipeline (Alternative A) — out of
  scope, flagged as a future decision.
- Negative: adds `research.json` as a soft dependency of validation; validation
  must degrade gracefully when it is absent (phase-1 skipped/failed).
- Follow-up: a `casp17 apply-covalent <t>` / `apply-pocket <t>` helper could
  promote a re-run recommendation into `target.yaml` / `pocket_hint.yaml` as a
  gated one-command action (separate small ADR).

## Scope / work items (if accepted)

1. `prompts/result_validation.md`: add `%%RESEARCH_JSON%%` sentinel + the three
   new checks + the new `verdict.json` fields with a strict "advisory, never
   claim as fact" framing.
2. `research/validate.py`: pass `research.json` path into `build_prompt`;
   tolerate its absence; widen `read_verdict` to accept the new fields.
3. `watch/notify.py` + `runner.py` reconcile post: surface
   `rerun_recommendation`.
4. Optional deterministic distance helper (`research/geometry.py`) the agent may
   call for catalytic/covalent distances.
5. Tests: `read_verdict` back-compat (old verdict.json still parses), graceful
   no-`research.json` path, and a fixture verdict exercising the new fields.

## Verification plan

- Unit: `read_verdict` parses both old and new `verdict.json`; validation runs
  and skips cleanly when `research.json` is missing.
- E2E on T2409 (covalent_suspicion=true, catalytic Ser157/Lys82, templates
  4YJI/8XTC already in `research.json`): verdict includes non-null
  `catalytic_proximity` + `covalent_geometry`, and — because the ligand is a
  carbamate on a Ser-hydrolase — a `rerun_recommendation` to enable reactive
  docking. Confirm Slack surfaces it once.

## References

- Phase-1: `src/casp17/research/agent.py`, `prompts/target_research.md`,
  `runs/T2409/research/research.json`
- Existing validation: `src/casp17/research/validate.py`,
  `prompts/result_validation.md`, `watch/runner.py` (reconcile spawn + post)
- Dock/score contracts: `dock/pocket.py` (`manual_hints`, `pocket_hint.yaml`),
  `dock/reactive.py` (`CovalentLink` trigger), `io/manifest.py` (`append_stage`)
