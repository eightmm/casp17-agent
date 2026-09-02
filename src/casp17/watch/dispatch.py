"""SLURM dispatch and pipeline-recipe selection for the watcher.

The watcher never runs GPU code on the master node — it shells out to ``sbatch``
with the site-local batch script named by ``sbatch_script`` in the watcher
config (not shipped with this repo). Recipe selection follows the project rule:
RNA/DNA-only targets skip the search/dock stages (mmseqs ORF extraction segfaults
on nucleic-acid queries), everything else runs the full pipeline.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from casp17.io.target import Target

_JOB_RE = re.compile(r"Submitted batch job (\d+)")

# RNA recipe: cofold-only stages (see project memory `rna_pipeline_recipe`).
_NUCLEIC_ONLY_STAGES = "parse,fold,score,submit"
# Ligand-series recipe: affinity fan-out, no template search/dock by default.
_LIGAND_SERIES_STAGES = "parse,fold,score,submit"


def is_nucleic_only(target: Target) -> bool:
    """True when every receptor chain is RNA or DNA."""
    return all(ch.molecule_type in {"rna", "dna"} for ch in target.chains)


def is_ligand_series(target: Target) -> bool:
    """True when the target is a ligand-series (L-prefix) virtual-screening job."""
    return target.experiment == "ligand_series"


def build_sbatch_cmd(
    target: Target,
    yaml_path: Path,
    *,
    sbatch_script: Path,
    preset: str = "quality",
) -> list[str]:
    """Construct the ``sbatch`` argv for a target, applying the recipe rule."""
    cmd = ["sbatch", str(sbatch_script), str(yaml_path), "--preset", preset]
    if is_nucleic_only(target):
        # Nucleic-only branch: skip search and dock; MSA segfaults on nucleic queries.
        cmd += ["--only", _NUCLEIC_ONLY_STAGES]
    elif is_ligand_series(target):
        # Ligand-series branch: fan-out one Boltz job per ligand; skip dock/template.
        cmd += ["--only", _LIGAND_SERIES_STAGES, "--ligand-series"]
    return cmd


def submit_lg_series_gateway(lg_path: Path) -> None:
    """Submit a ligand-series LG file via the dedicated CASP gateway.

    STUB — not implemented.

    The CASP17 ligand-series endpoint ``predictions_submission_LG.cgi`` is
    login-walled and the exact upload protocol (form fields, one-vs-per-ligand
    files, stage-1/2 endpoints) is unknown until Prediction Center credentials
    and instructions are obtained.

    See docs/ligand_series.md "Open blockers" for the required information.
    """
    raise NotImplementedError(
        "Ligand-series gateway submission is not yet implemented. "
        "See docs/ligand_series.md 'Open blockers': "
        "predictions_submission_LG.cgi protocol is unknown (login-walled)."
    )


def dispatch(
    target: Target,
    yaml_path: Path,
    *,
    sbatch_script: Path,
    preset: str = "quality",
    dry_run: bool = False,
) -> tuple[str | None, list[str]]:
    """Submit the pipeline job. Returns ``(job_id, cmd)``; job_id is None on dry-run."""
    cmd = build_sbatch_cmd(
        target, yaml_path, sbatch_script=sbatch_script, preset=preset
    )
    if dry_run:
        return None, cmd
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    match = _JOB_RE.search(result.stdout)
    if not match:
        raise RuntimeError(f"could not parse job id from sbatch output: {result.stdout!r}")
    return match.group(1), cmd
