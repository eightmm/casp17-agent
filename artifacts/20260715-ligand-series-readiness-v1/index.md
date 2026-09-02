# Scientific run: 20260715-ligand-series-readiness-v1

**Question:** Can CASP17 L01/L02 advance safely through receptor preparation and ligand-series submission preparation without guessing missing CASP requirements?
**Review:** passed

## Plan

- **completed:** Materialize configured experimental receptor references.
- **completed:** Evaluate task/rank/quarantine/gateway readiness without inferring missing data.
- **completed:** Record the unresolved protocol and gateway gates; do not dock or upload.
- **completed:** Independently review scientific state and fail-closed submission logic.

## Claims

- **C1-receptor-state:** Configured L01 Zn and L02 CSO/SAH or CYS/SAM reference states materialize with source hashes and do not authorize docking. — evidence: receptor-preparation.json, report.md
- **C2-submission-blocked:** Both full libraries are not submission-ready because explicit task codes, a complete ranking, and verified gateway semantics are unavailable; L01 additionally has one quarantined source row. — evidence: l01-preflight.json, l02-preflight.json, report.md

## Visual results

No raster image artifacts recorded.

## Files

- [plan.md](plan.md) — plan; SHA-256 `77a2b51162e77e6bf5f223c27610ec37feda6dc4ab2e36b9241fb7b55abffc1d`
- [report.md](report.md) — report; SHA-256 `cc0f06f63f5a9a25d8eb3b5092c3564e199b89ab23eabd0b3aa1f3c721c74687`
- [commands.md](commands.md) — execution-record; SHA-256 `d05b36a730ca42d0dbe9bc44684c80b8c5d89ca6045bfde5e6c27a3953ad136a`
- [receptor-preparation.json](receptor-preparation.json) — reference-state-output; SHA-256 `285645909e11516287bbb150d87aaa78c6bf35ca679fc786ee4bfffebe2172c6`
- [review.science.json](review.science.json) — independent-review; SHA-256 `ebd057adff54e3a03bd704fe9ee37840ed80a631cc629b663a14a192943bac6e`
- [l01-preflight.json](l01-preflight.json) — submission-preflight; SHA-256 `42e938efc3134a49866ed6f5633376b9e0f3c36472abdc3240e510221b8af09f`
- [l02-preflight.json](l02-preflight.json) — submission-preflight; SHA-256 `ac1078fdf35b37780c1eadfff27d5fac15ac4fe331ea34fa9558e04d78325c6f`

_Generated from `manifest.json`; this index is a derived view, not evidence._
