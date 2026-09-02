# AGENTS.md

Agent orchestration map for this repository, layered on top of the global
oh-my-claudecode (OMC) catalog.

## Routing table (this project)

| Task class                                      | First-pick agent            | Model  | Notes |
|-------------------------------------------------|-----------------------------|--------|-------|
| Multi-file refactor across stages               | `executor`                  | sonnet | escalate to opus for cross-cutting |
| New external tool wrapper (Boltz, AF3, …)       | `document-specialist` → `executor` | sonnet | docs first, then code |
| Pipeline stage authoring                        | `executor`                  | sonnet | scoped to one stage subtree |
| Architecture decisions / ADRs                   | `architect`                 | opus   | read-only, writes to `docs/decisions/` via me |
| Cause analysis when a stage misbehaves          | `tracer` or `debugger`      | sonnet | tracer for evidence collection, debugger for fixes |
| Pre-submission verification                     | `verifier`                  | sonnet | must be a separate pass from authoring |
| LG file / PDB / SDF output review               | `code-reviewer`             | opus   | independent reviewer, never the writer |
| Test scaffolding (unit + smoke)                 | `test-engineer`             | sonnet | GPU-marked tests for compute nodes |
| Slurm batch / shell scripts                     | `executor`                  | sonnet | keep CPU flags out unless asked |
| Codebase exploration questions                  | `explore`                   | haiku  | quick lookups |
| External docs lookup (CASP, AF3, RDKit, …)      | `document-specialist`       | sonnet | cite URLs in commit/PR |
| Heavy data analysis (CASP16 stats, eval runs)   | `scientist`                 | sonnet | wandb-aware |
| Strategy / planning                             | `planner`                   | opus   | interview first when scope unclear |
| Cleanup of AI-slop drift                        | `code-simplifier`           | opus   | run before any release tag |

## Authoring vs reviewing

Always two passes for anything that goes out the door (LG file, PR, release):
1. **Author pass** — `executor` writes
2. **Review pass** — `verifier` or `code-reviewer` evaluates

Never self-approve in the same context. The review pass must run with a clean prompt
that does not see the author's reasoning.

## Parallelism rules

- 2+ independent stages → spawn agents in parallel (one tool call, multiple Agent blocks).
- Long-running SLURM-style jobs (template DB build, full cofolding) → `run_in_background`.
- Tracer hypotheses → `/oh-my-claudecode:trace` for evidence-driven causal investigation.

## Escalation triggers

| Trigger                                  | Action                            |
|------------------------------------------|-----------------------------------|
| `verifier` fails twice on the same lane  | escalate to `architect`           |
| Tool wrapper fails on real input         | `tracer` before patching          |
| Submission deadline < 48h                | use `fast` mode + skip non-critical reviewers |
| Unknown SMILES / ligand chemistry        | `document-specialist` (RDKit/CCD docs) |

## What lives where (so agents can find it)

- Architecture decisions: `docs/decisions/NNNN-slug.md` (ADR template inside `docs/decisions/template.md`)
- Per-tool wiring notes: `docs/methods/<tool>.md`
- Run-level provenance: `runs/<target>/manifest.json`
- Submission audit: `submissions/<target>.lg` + `submissions/<target>.audit.json`

## Project-specific OMC skills

- `/oh-my-claudecode:plan` for stage planning (use when adding a new lane).
- `/oh-my-claudecode:verify` before any submission write.
- `/oh-my-claudecode:trace` when a stage produces empty/invalid output mid-pipeline.

Avoid `autopilot` / `ralph` until the pipeline has end-to-end smoke coverage.
