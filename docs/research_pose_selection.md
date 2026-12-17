# Research-driven pose selection

Geometry alone does not know which pocket matters. A co-folding model will happily
place a ligand in the largest cavity, and a pocket detector will rank cavities by
shape. Neither knows that residue 157 is the catalytic serine, that the ligand is a
covalent warhead, or that every known holo structure of this family binds on the
other face of the protein.

This pipeline closes that gap with two agent passes — one **before** folding, one
**after** the run — plus a deterministic bridge that turns the first pass into
coordinates the docking stage actually uses.

```
  target.yaml
      │
      ▼
 ┌──────────────────────┐
 │ PASS 1 (pre-fold)    │  casp17 research <target>
 │ headless agent       │  → runs/<t>/research/{report.md, slack.md, research.json}
 └──────────┬───────────┘
            │  research.json: homolog UniProt/PDB, catalytic residues
            │  (target numbering), covalent_suspicion
            ▼
 ┌──────────────────────┐
 │ pocket_prior.py      │  deterministic: no LLM, no network
 │ ground residues → 3D │  → PocketCandidate centres in the docking frame
 └──────────┬───────────┘
            │
            ▼
      detect_pockets(template, cofold, p2rank, manual, research)
            │
            ▼
      Lane C docking → consensus clustering → LSCORE ranking → gates → LG
            │
            ▼
 ┌──────────────────────┐
 │ PASS 2 (post-run)    │  casp17 validate-results <target>
 │ headless agent       │  → runs/<t>/validation/verdict.json   (advisory)
 └──────────────────────┘
```

## Pass 1 — pre-fold target research

`casp17 research <target>` (`src/casp17/research/agent.py`) drives the vendored
science-skills through a non-interactive `claude -p` run. It gathers protein
identity, function and known structures, plus the ligand's profile and
bioactivity, from public databases, and writes a Markdown briefing, a Slack
summary, and a machine-readable `research.json`.

Three fields in `research.json` are what the structural pipeline cannot derive for
itself:

- **homolog UniProt / PDB** — which experimental structures are the real prior
- **catalytic residues, in target numbering** — the functional centre of the protein
- **`covalent_suspicion`** — whether the ligand looks like a covalent binder, and against which residue

The watcher fires this automatically for every newly detected target
(`watch/runner.py::_spawn_research`), so the briefing exists before folding
finishes.

## The bridge — research becomes a pocket, not a note

`src/casp17/research/pocket_prior.py` is the part that makes the research change
the prediction instead of sitting in a report nobody reads.

It reads the catalytic residue tokens from `research.json` (accepting `Ser157`,
`S157`, or bare `157`), locates them on the folded models, and emits a
`PocketCandidate` centred on the **chemically relevant atom** of each residue
rather than its centroid:

| Residue | Centre atom | Residue | Centre atom |
|---------|-------------|---------|-------------|
| SER | OG | HIS | NE2 |
| THR | OG1 | ASP | OD1 |
| TYR | OH  | GLU | OE1 |
| CYS | SG  | ASN | ND2 |
| LYS | NZ  | GLN | NE2 |

(falls back to CA for anything unlisted)

Two properties matter:

- **Deterministic.** gemmi residue lookup only — no LLM call, no network. The
  agent's judgment enters once, in pass 1; the grounding step is reproducible.
- **Fail-open.** A missing briefing, an absent hint, or an unparseable residue
  yields zero candidates and never breaks the run.

The candidates are grounded on the same `staged/model_*.cif` files the co-folding
pocket source uses, so they share a coordinate frame with it.

## One coordinate frame (ADR-0002)

The research prior is only useful if its centres are in the frame Lane C docks in.
Before this was fixed, pocket centres arrived from five sources in four different
frames — template centres came from each template's own crystal frame, co-folding
centres from each model's frame, p2rank and the research prior happened to be
right only by luck.

Measured on T2409: the docking-frame `Ser157 OG` sits at `(2.4, -5.5, 5.2)` while
the top **template** pocket centre was `(20.8, 42.5, 96.8)` — a different frame
entirely. Vina was docking the strongest prior into empty space, and cross-source
pocket clustering was noise.

Every pocket centre is now expressed in the **Lane C docking receptor** frame
(`lane_c._pick_receptor_pdb`) before `detect_pockets` runs, reusing the Kabsch/CA
superposition in `score/superpose.py`. See `docs/decisions/0002-canonical-pocket-frame.md`.

## Ranking the surviving poses

`score/ranker.py` combines three calibrated signals into the `LSCORE` written to
the LG file:

```
z = 0.60 · consensus + 0.30 · ranker + 0.10 · pocket_pLDDT
LSCORE = sigmoid(4 · (z - 0.5))
```

- **consensus** — 70 % cluster size normalized by the largest cluster, 30 %
  *lane diversity*. A cluster whose
  members all come from one lane scores 0 on diversity; two distinct lanes score
  0.5; three or more (Lane A co-fold + Lane B template + Lane C dock agreeing on
  the same pose) score 1.0. Agreement across independent methods is the strongest
  evidence available without an experimental structure.
- **ranker** — a blend of available GNINA CNN, PoseBusters, strain and metal
  coordination signals. Without GNINA, the other signals are reweighted. The
  ranker defaults to a neutral 0.5 only when no pose-quality input is supplied. In that case
  `z = 0.6·consensus + 0.1·pLDDT + 0.15`, still followed by the sigmoid transform.
- **pocket pLDDT** — the co-folder's own confidence *inside the binding pocket*,
  not the global average.

## Gates a pose must clear

Ranking decides order; these decide eligibility.

| Gate | Module | What it catches |
|------|--------|-----------------|
| PoseBusters | `score/posebusters.py` | chemistry/geometry violations, clashes |
| **Stereo gate** | `score/stereo.py` | co-folders emitting the *mirror image* of a chiral ligand |
| Strain | `score/strain.py` | internal energy far above a relaxed conformer |
| Metal sentinel | `score/metal_sentinel.py` | coordination geometry around metal cofactors |
| PLIP contacts | `score/plip.py` | poses making no plausible interaction at all |

The stereo gate deserves its own note. Co-folders regularly return a pose that is
in the right pocket with the right 2D graph but with one or more stereocentres
inverted — chemically a *different compound* than the target spec asked for.
Nothing else notices: PoseBusters runs in `dock` mode with no reference molecule,
and the LG writer derives its MDL block straight from the pose coordinates. The
gate re-derives stereo from the pose's own 3D coordinates and compares it to the
target SMILES. Only a genuine stereo disagreement on an otherwise identical graph
is a mismatch; a graph difference (protonation, tautomer, ligand mix-up) is
reported separately and never silently drops a pose.

## Pass 2 — post-run scientific validation

`casp17 validate-results <target>` (`src/casp17/research/validate.py`, ADR-0001)
spawns a second headless agent once the run is finished. It ingests
`research.json` as prior context — so it does not re-discover the homologs — and
judges the *submitted* pose:

1. **Catalytic proximity** — grounds the catalytic residues on the folded receptor
   and measures the distance from the top pose's reactive/anchor atom. Reports
   pass/fail plus the distance.
2. **Covalent geometry** — only when `covalent_suspicion.suspected`: is the warhead
   within bonding distance of the proposed residue? If so, it emits an actionable
   re-run recommendation (add a `covalent` block to `target.yaml` to enable
   reactive docking).
3. **Pocket recommendation** — states which detected pocket contains the catalytic
   residue and whether the top pose sits there or off-site; if off-site, it
   recommends a re-run with a grounded `pocket_hint.yaml`.

This pass is **advisory by construction**. By the time it runs, dock and score are
finished and the LG is built, so it cannot re-rank a completed run — it writes
`runs/<t>/validation/verdict.json`, posts a Slack verdict, and can only recommend
a re-run. It never mutates the finished run and never gates the submission. The
watcher does, however, refuse auto-submission when the verdict is `fail`.

## Reproducing it

```bash
uv run casp17 research <target>          # pass 1 — writes runs/<t>/research/
uv run casp17 run data/targets/<t>/target.yaml --enable-lane-c
uv run casp17 validate-results <target>  # pass 2 — writes runs/<t>/validation/
```

Both agent passes need network access and a working `claude` CLI; they are
skipped cleanly when either is missing, and the structural pipeline runs
unchanged without them.
