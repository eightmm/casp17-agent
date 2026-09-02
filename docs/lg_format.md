# CASP17 LG Submission Format

Spec snapshot for the **Organic Ligand-Protein Complexes** category. Authoritative
source: `predictioncenter.org/casp17/index.cgi?page=format` (LG section). Update
this file when CASP17 publishes deltas vs CASP16.

## Header (mandatory, 4 lines)

```
PFRMAT LG
TARGET <target_id>
AUTHOR <registration_code>
METHOD <one-line method description>
METHOD <continuation lines, optional>
```

- `PFRMAT LG` — fixed literal, identifies the format.
- `TARGET` — exactly the id assigned by CASP (e.g. `L1000`).
- `AUTHOR` — group registration code (e.g. `0123-4567-8901`); never the human name.
- `METHOD` — repeatable; brief enough to be cited in assessment papers.

## Body — repeating MODEL blocks (1 ≤ N ≤ 5)

```
MODEL 1
REMARK <optional free-form notes>
PARENT <pdb_id>      # optional, parent template
ATOM      1  N   GLU A   1      10.982  -9.774   1.377  1.00 90.00
...                                                      ↑      ↑
...                                          occupancy   B-factor (= confidence × 100)
TER
LIGAND <ligand_index> <ligand_name>
LSCORE <0.00..1.00>
<ligand_name>
     RDKit          3D                       # MDL header line 2 (program/source)
                                              # MDL header line 3 (comment, may be empty)
 <atoms> <bonds>  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    ... (one line per atom: x y z element flags) ...
  1  2  1  0
  ... (one line per bond: atom1 atom2 order flag) ...
M  END
LIGAND 2 LIG2     # optional second ligand for the same MODEL
LSCORE 0.74
LIG2
     RDKit          3D
 ...
M  END
AFFNTY <value> <aa|ra|lr>     # optional, MODEL 1 only by convention
END
```

## Field semantics

### Receptor block (PDB TS subset)

- Standard PDB `ATOM`/`HETATM` columns (positions 1–6 record name, 7–11 serial,
  13–16 atom name, 18–20 residue, 22 chain, 23–26 resseq, 31–38 x, 39–46 y,
  47–54 z, 55–60 occupancy, 61–66 B-factor).
- Place per-atom or per-residue **confidence × 100** in the B-factor column
  (range 0–100). Use pLDDT from Lane A's chosen receptor.
- Always emit `TER` after the last protein chain in the MODEL.

### LIGAND record

- `LIGAND <n> <NAME>` where:
  - `<n>` is the **1-based ligand index from the SMILES file** the organizers shipped.
  - `<NAME>` is a 1–10 char identifier (use the CCD code if known; otherwise `LIG`,
    `LIG2`, …). Must match the third line of the MDL block exactly.
- One `LIGAND` per ligand instance in the target. **All ligands of the target must
  appear in every MODEL.**

### LSCORE record

- Optional but **strongly recommended** for the Pose category.
- `LSCORE <float>` in `[0.0, 1.0]`; higher = more confident the pose is correct.
- Must appear immediately after `LIGAND` and before the MDL block.

### MDL block (V2000)

- Lines 1–3: header (line 1 = ligand name, line 2 = program/date, line 3 = comment).
- Counts line: 3-char `atoms`, 3-char `bonds`, then `0 0 0 0 0 0 0 0999 V2000`.
- Atom block: x, y, z, element, then 12 zero flags. Coordinates **must be in the
  same frame as the receptor** (same MODEL).
- Bond block: `atom1 atom2 order flag`.
- Termination: `M  END` on its own line.

### AFFNTY record

- Optional. One per MODEL. Convention is to write it on MODEL 1 only.
- `AFFNTY <value> <unit>` where unit is one of:
  - `aa` — absolute affinity, Kd in nM
  - `ra` — relative affinity (Kd ratio against a reference)
  - `lr` — ligand rank (integer rank in a series)
- Use `aa` for single-target submissions; switch to `lr` for affinity-ranking targets.

## End-of-file

- Each `MODEL` ends with `END` on its own line.
- The file may end after the last `END`; no trailing blank lines required.

## Multi-ligand example sketch

```
PFRMAT LG
TARGET L1000
AUTHOR 1234-5678-9012
METHOD Ensemble cofolding (AF3 + Boltz-2/2x + Chai-1 + Protenix) with
METHOD template-aware ligand alignment, PoseBusters validity filter,
METHOD consensus clustering, GNN re-ranking, log-space Kd ensembling.
MODEL 1
REMARK pose ranked by LSCORE; AFFNTY = log-space mean over Boltz-2/2x heads
ATOM      1  N   ALA A   1       3.215   8.114   1.221  1.00 92.00
...
TER
LIGAND 1 LG1
LSCORE 0.86
LG1
     RDKit          3D
                                
 22 23  0  0  0  0  0  0  0  0999 V2000
    1.234   5.678   9.012 N   0  0  0  0  0  0  0  0  0  0  0  0
    ...
  1  2  1  0
    ...
M  END
AFFNTY 87.4 aa
END
MODEL 2
...
END
```

## Validator checklist (`casp17 validate-submission`)

- [ ] First line is exactly `PFRMAT LG`.
- [ ] `TARGET`, `AUTHOR`, at least one `METHOD` line.
- [ ] `MODEL n` numbers are 1, 2, …, ≤ 5, contiguous.
- [ ] Each MODEL has receptor `ATOM` lines + `TER` before the first `LIGAND`.
- [ ] Receptor chain count and chain ids match the target spec.
- [ ] Per ligand: `LIGAND` → optional `LSCORE` → MDL header → counts → atoms →
      bonds → `M  END`.
- [ ] MDL counts line atom/bond counts match actual block sizes.
- [ ] `LSCORE` ∈ `[0, 1]`.
- [ ] `AFFNTY` (if present) value > 0, unit in `{aa, ra, lr}`.
- [ ] Each MODEL ends with `END`.
- [ ] Receptor and ligand coordinates are in the same Cartesian frame
      (sanity: ligand centroid within 25 Å of nearest CA).

## What we *don't* emit

- `EXPDTA`, `REMARK 350`, `MASTER` — none of these appear in the LG spec.
- Hydrogens on the receptor (CASP assessors strip them; saves filesize).
- Multiple conformers in the same MODEL (use separate MODEL blocks).

## Sources

- CASP16 format page (LG section) — fields, ranges, MDL requirement.
- CASP15 protein-ligand assessment paper — examples and edge cases.
- ClusPro LigTBM (CASP16) submissions — empirical reference for MODEL count and
  AFFNTY usage.
