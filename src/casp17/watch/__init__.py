"""Automated CASP target watcher.

Polls the CASP17 target list, intakes new ligand-bearing targets (sequence +
SMILES + template), dispatches the pipeline to SLURM, and — once jobs finish —
validates the LG and stages a one-command submission for human approval. The
watcher never POSTs to the submission endpoint itself; that step stays gated.
"""
