# L01/L02 execution and submission readiness

## Question

Can the locally recovered CASP17 L01/L02 libraries be safely advanced through
receptor preparation, ranking, and LG submission without guessing missing CASP
requirements?

## Decision boundary

This run materializes experimental receptor references and performs submission
preflight only. It does not run Vina, a cofolder, a full-library ranking, an
LG upload, or any GPU/Slurm job.

## Acceptance conditions

1. Receptor references retain the configured Zn, CSO, SAM, or SAH components
   and record source checksums, chain, model, and observed/modelled status.
2. A series submission is ready only if every ligand has an explicit P/A/PA
   task, a complete 1..N rank, no unresolved quarantine, and a verified gateway
   contract covering file topology, ligand ordinals, and A-only MDL handling.
3. No standard Vina PDBQT conversion is represented as a Zn-coordination model
   or an observed CSO+SAH ligand-docking receptor.
