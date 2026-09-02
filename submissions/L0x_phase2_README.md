# CASP17 ligand-series phase-2 — submission-ready artifacts

Rebuilt and gate-verified 2026-08-14 against the message-board #582 format
rewrite. **Not submitted** — the phase-2 gateway
(`predictions_submission_LG.cgi`) is login-walled, so these tarballs go up by
hand.

## Artifacts

| file | members | supertarget | deadline (human) |
|---|---|---|---|
| `L01LG172.tgz` | 80 | BFT1 | 2026-09-11 |
| `L02LG172.tgz` | 29 | MmaA1 | 2026-09-10 |

Staged model files live under `L0X_phase2/L0X/`. Tar layout is
`./L0X/<casp_id>LG172_1`, which is what the gateway asks for
(`tar -czf L01LG172.tgz ./L01`).

The earlier `.super.tgz` variants are gone. News #582 settled the question the
old README left open: `TARGET` carries the **complex id** (`L010016`), not the
supertarget, and each `LIGAND <ID> <Name>` line uses the id from that complex's
own published SMILES file.

## Provenance

Every complex was **re-folded whole** with Boltz-2 rather than assembled from
stage-1 poses, for three reasons: stage-1 ran `msa: empty`; the N copies have to
be in the input together or they land on the same site; and the active site is
only holo when the cofactor is present.

- inputs `runs/L0X/fold/boltz2/phase2_inputs/<casp_id>.yaml`
- outputs `runs/L0X/fold/boltz2/phase2_jobs/<casp_id>/`
- SLURM arrays 52231 (L01, 8 shards) and 52232 (L02, 4 shards), all COMPLETED
- receptor MSA `data/targets/L0X/receptor_A.msa.csv`, shared across complexes
- cofactors ride as CCD entities (`ZN`, `SFG`), binders as SMILES from the
  published stage-2 CSV

`LSCORE` is the Boltz-2 per-ligand interface ipTM, read from
`pair_chains_iptm[<chain index>]["0"]`. Boltz keys that table by **positional**
chain index, and the phase-2 YAML emits the receptor first followed by ligand
chains in `mdl_id` order, so chain index == `mdl_id`. Verified to hold for all
109 complexes (no complex repeats a ligand name non-contiguously).

## Rebuild

```bash
uv run casp17 series-stage2 L01 \
  --specs external/cache/casp17_20260811/L01.smiles.stage2.csv \
  --smiles-dir external/cache/casp17_20260811/smiles_l01
uv run casp17 series-stage2-verify L01 \
  --specs external/cache/casp17_20260811/L01.smiles.stage2.csv \
  --smiles-dir external/cache/casp17_20260811/smiles_l01
```

`series-stage2-verify` re-derives every expectation from the published CSV
rather than from the build, so it catches an id/molecule mis-pairing that the
writer would happily emit.

## Verification (2026-08-14)

```
L01: 80/80 complexes, 0 unresolved, 0 invalid — checked 80/80 members, 0 issues
L02: 29/29 complexes, 0 unresolved, 0 invalid — checked 29/29 members, 0 issues
```

- per-copy molecular formula matches the CSV row it claims, for all 212 (L01)
  and 63 (L02) ligand blocks
- `LIGAND` ids are the SMILES file's own 1..N, in order
- ligands per file: L01 {2:37, 3:35, 4:7, 5:1}, L02 {2:24, 3:5}
- LSCORE — L01 min 0.67 / median 0.94, L02 min 0.86 / median 0.97
- closest organic-ligand heavy atom to protein: L01 2.30 Å, L02 2.39 Å (no
  clashes; the ~1.96 Å contacts present in every L01 file are Zn coordination)

21 complexes fell back off the top-ranked Boltz sample because rank 1 tripped
the stereo, copy-separation, cofactor-clash, or PoseBusters gate. One residual
flag: `L011110` ligand 3 keeps a `minimum_distance_to_protein` complaint that no
sample avoided — its heavy-atom contact is 2.44 Å, so the complaint is about a
hydrogen and it was kept.

## Agreement with the target research

Both supertargets were checked against the binding-site conclusions on record,
measuring inside each model's own frame (receptor coordinates differ per
complex, so a single transform gives nonsense distances).

**L01 — the catalytic site is self-blocked, and the poses respect that.** The
briefing recommended docking at the catalytic Zn; the 2026-07-31 sweep showed
that site is latent (pro-BFT1 aspartate switch) and the fragments bind P2Rank
pocket 2 instead. Now that Zn is in the fold input, that could have dragged the
fragments in. It did not:

- `Asp161 OD → Zn` is 2.13–2.32 Å in **80/80** models (8WEM measures 2.0 Å), so
  every model reproduces the self-blocked zymogen
- **0/132** fragment copies come within 5 Å of Zn; the closest is 16.0 Å
- assigned to the P2Rank pockets of 8WEM: pocket2 111, pocket1 2, pocket4 1,
  and 18 sitting 7.1–8.0 Å off pocket3
- by copy: **copy 1 is in pocket2 for 76/80 complexes**. The extra
  stoichiometric copies are the weaker ones (pocket2 35, pocket3 rim 16)
- the two copy-1 exceptions are `L010993` and `L010621`, both in the pocket3
  region. `L010993` was already recorded as pocket3 in the earlier sweep

**L02 — fragments sit alongside the cofactor, in the substrate channel.** The
briefing expected small amines near the SAM pocket rather than in it:

- **29/29** primary binders are in the cofactor region: 24 SFG-adjacent
  (≤4.5 Å), 4 in the Cys253 channel, 1 in the SAM site proper
- **23/34** copies contact Cys253, the conserved active-site cysteine the
  briefing singled out; Tyr17 is the next most frequent lining residue
- the 5 secondary copies mostly go elsewhere, as expected for a second site

That audit found the gate gap fixed below.

## Cofactor-clash gate

Nothing was checking a binder against the cofactor: PoseBusters runs against the
receptor only, and the copy-separation check compares copies of the same
fragment. Two L02 complexes had a fragment 2.01 Å and 2.47 Å from SFG — clashes,
since hydrogen-bonded heavy atoms sit at 2.7–3.1 Å — while other diffusion
samples of the same complex placed them at 2.7–3.2 Å for a confidence difference
of 0.003. `_cofactor_clash_flags` now enforces 2.6 Å, exempting single-atom
metal cofactors because a coordinated Zn is *supposed* to be at 2.0 Å.

After the rebuild the closest fragment–SFG contact is 2.60 Å (0 under the cut),
with SFG-adjacency and Cys253 contact unchanged at 25/34 and 23/34.

## Stereo gate fix that this rebuild depends on

The first build of this bundle rejected `L011207`'s binder
(`NC(=Nc1ccccc1)N1CCCCC1`) for a `stereo_mismatch` on a molecule with no
stereocentre. Two defects in `casp17.score.stereo`, both now fixed:

1. `_unspecified` looked for `BondStereo.STEREOANY` to find double bonds the
   spec leaves open. RDKit only sets that when the input marks the bond
   *explicitly* unknown; a SMILES that simply omits the geometry leaves
   `STEREONONE`. Now uses `FindPotentialStereo`.
2. `_clear_unspecified` cleared the bond's stereo tag but not the neighbouring
   single bonds' `BondDir` flags — and the canonical SMILES is written from
   those, so the `/` and `\` survived and the comparison failed anyway. This
   made the pre-existing `STEREOANY` branch a no-op too.

Regression tests: `tests/unit/test_stereo.py::test_unspecified_double_bond_accepts_either_geometry`
and `::test_specified_double_bond_geometry_is_still_enforced`.

## Submit

Upload by hand at `https://predictioncenter.org/casp17/predictions_submission_LG.cgi`
(login required). Acceptance arrives by email from `casp@predictioncenter.org`.

```
md5  98e3ba345d2514a8af178ea17cd704b2  L01LG172.tgz  (4188299 bytes)
md5  2c3a89a5ad19ea17dde9447caa17811c  L02LG172.tgz  (1182506 bytes)
```
