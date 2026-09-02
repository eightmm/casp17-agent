# CASP17 L01/L02 readiness result

The code now materializes audited experimental references without silently
changing the scientific state:

- L01: 8WEM chain A + Zn401 and 9XVH chain A + Zn201. Both are marked
  `metal_aware_required`; they do not authorize standard Vina ranking.
- L02: 8RBL chain A + CSO268 + SAH301 is an observed calibration reference;
  8RAQ chain A + CYS268 + SAM301 is sensitivity-only. Neither authorizes
  ligand docking before a separate pocket/protocol decision.

Submission preflight is intentionally blocked:

| Target | Full accepted ligands | Blocking conditions |
|---|---:|---|
| L01 | 1208 | 1208 missing task codes; 1 quarantined source row; no complete rank; gateway contract unknown; per-ligand LG bundle writer not wired |
| L02 | 647 | 647 missing task codes; no complete rank; gateway contract unknown; per-ligand LG bundle writer not wired |

The code refuses to infer `PA` from the representative target YAML and refuses
to treat an incomplete series as submit-ready. No affinity, binding, or CASP
submission claim follows from this run.
