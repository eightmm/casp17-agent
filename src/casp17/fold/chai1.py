"""Chai-1 cofolding wrapper (Lane A).

Mirrors :mod:`casp17.fold.boltz2`. Chai-1's CLI takes a single multi-FASTA
input that mixes protein chains and ligand SMILES blocks, and writes mmCIF
output samples plus a per-sample ``scores.npz`` confidence file.

We construct the FASTA from the validated :class:`Target`, invoke
``chai-lab fold`` from the project venv, and parse the output tree into
:class:`Chai1Sample` rows for downstream scoring.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from casp17.io.target import Target
from casp17.runtime.env import external_dir, repo_root, venv_python


@dataclass(frozen=True)
class Chai1Config:
    num_trunk_recycles: int = 3
    num_diffn_timesteps: int = 200
    seed: int = 0xC457
    num_diffn_samples: int = 5
    use_msa_server: bool = True  # Chai-1 supports the ColabFold MSA server out of the box
    extra_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class Chai1Sample:
    sample_index: int
    cif_path: Path
    confidence_score: float | None  # aggregate_score from scores.npz
    iptm: float | None
    ptm: float | None
    plddt: float | None
    scores_path: Path | None = None
    raw: dict[str, object] = field(default_factory=dict)


def prepare_input(target: Target, out_fasta: Path) -> Path:
    """Write a Chai-1 multi-FASTA: one record per protein chain plus per ligand."""
    out_fasta.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for chain in target.chains:
        # Chai-1 multi-FASTA tags: protein|rna|dna|ligand|glycan.
        lines.append(f">{chain.molecule_type}|name=chain_{chain.chain_id}")
        for i in range(0, len(chain.sequence), 60):
            lines.append(chain.sequence[i : i + 60])
    for lig in target.ligands:
        lines.append(f">ligand|name=L{lig.index}")
        lines.append(lig.smiles)
    out_fasta.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_fasta


def build_predict_cmd(
    *,
    venv_py: Path,
    fasta_path: Path,
    out_dir: Path,
    config: Chai1Config,
) -> list[str]:
    """Compose ``chai-lab fold ...`` argv. Pure.

    Uses the ``chai-lab`` entry point in the venv's ``bin/`` since
    ``python -m chai_lab`` is not a runnable module.
    """
    chai_bin = venv_py.parent / "chai-lab"
    cmd: list[str] = [
        str(chai_bin),
        "fold",
        str(fasta_path),
        str(out_dir),
        "--num-trunk-recycles",
        str(config.num_trunk_recycles),
        "--num-diffn-timesteps",
        str(config.num_diffn_timesteps),
        "--num-diffn-samples",
        str(config.num_diffn_samples),
        "--seed",
        str(config.seed),
    ]
    if config.use_msa_server:
        cmd.append("--use-msa-server")
    cmd += list(config.extra_args)
    return cmd


def parse_outputs(out_dir: Path) -> list[Chai1Sample]:
    """Walk Chai-1's output tree (``out_dir/pred.model_idx_*.cif``)."""
    if not out_dir.is_dir():
        raise FileNotFoundError(f"chai output dir missing: {out_dir}")
    samples: list[Chai1Sample] = []
    cifs = sorted(out_dir.glob("pred.model_idx_*.cif"))
    if not cifs:  # alternate naming: chai_lab also writes plain pred.{idx}.cif
        cifs = sorted(out_dir.glob("pred.*.cif"))
    for cif in cifs:
        # Extract numeric index from the filename's last underscore-separated chunk.
        try:
            stem = cif.stem
            idx = int(stem.rsplit("_", 1)[-1].split(".")[-1])
        except (IndexError, ValueError):
            idx = len(samples)
        scores_path = out_dir / f"scores.{cif.stem.split('.', 1)[1]}.json"
        scores: dict[str, object] = {}
        if scores_path.is_file():
            try:
                scores = json.loads(scores_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                scores = {}
        samples.append(
            Chai1Sample(
                sample_index=idx,
                cif_path=cif,
                confidence_score=_get_float(scores, "aggregate_score"),
                iptm=_get_float(scores, "iptm"),
                ptm=_get_float(scores, "ptm"),
                plddt=_get_float(scores, "plddt"),
                scores_path=scores_path if scores_path.is_file() else None,
                raw=scores,
            )
        )
    samples.sort(key=lambda s: s.sample_index)
    return samples


def run_chai1(
    *,
    target: Target,
    out_dir: Path,
    config: Chai1Config = Chai1Config(),
    venv_py: Path | None = None,
    env: dict[str, str] | None = None,
) -> list[Chai1Sample]:
    """End-to-end runner. **Must be invoked on a GPU node.**

    Chai-1 asserts its output directory is empty. We keep the input FASTA in
    ``out_dir/input.fasta`` (so manifest paths line up with other cofolders)
    and pass ``out_dir/predictions/`` as the model's output directory.
    """
    venv_py = venv_py or venv_python("chai1")
    if not venv_py.is_file():
        raise FileNotFoundError(
            f"Chai-1 venv python missing: {venv_py}. Run scripts/install/chai1.sh."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    fasta_path = prepare_input(target, out_dir / "input.fasta")
    predictions_dir = out_dir / "predictions"
    if predictions_dir.is_dir():
        # Chai aborts when the output dir is non-empty; clear stale runs.
        for child in predictions_dir.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    else:
        predictions_dir.mkdir(parents=True)

    cmd = build_predict_cmd(
        venv_py=venv_py,
        fasta_path=fasta_path,
        out_dir=predictions_dir,
        config=config,
    )
    cache_dir = (external_dir() / "cache" / "chai1").resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    merged_env = os.environ.copy()
    merged_env.setdefault("CHAI_DOWNLOADS_DIR", str(cache_dir))
    # Prepend the venv bin so any tool spawned by chai_lab (ninja for JIT
    # extensions, etc.) resolves against the in-tree install.
    venv_bin = str(venv_py.parent)
    merged_env["PATH"] = venv_bin + os.pathsep + merged_env.get("PATH", "")
    if env:
        merged_env.update(env)

    started = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=merged_env, check=False)
    elapsed = time.time() - started
    if proc.returncode != 0:
        raise RuntimeError(
            f"chai_lab fold failed (exit {proc.returncode}, {elapsed:.1f}s)\n"
            f"cmd: {' '.join(cmd)}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return parse_outputs(predictions_dir)


def stage_outputs(samples: Sequence[Chai1Sample], staging_dir: Path) -> list[Path]:
    """Copy CIFs into a flat staging dir (matches Boltz convention)."""
    staging_dir.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    for sample in samples:
        dst = staging_dir / f"model_{sample.sample_index}.cif"
        shutil.copy2(sample.cif_path, dst)
        out.append(dst)
    return out


def _get_float(blob: dict[str, object], key: str) -> float | None:
    val = blob.get(key)
    if val is None:
        return None
    try:
        return float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


__all__ = [
    "Chai1Config",
    "Chai1Sample",
    "build_predict_cmd",
    "parse_outputs",
    "prepare_input",
    "repo_root",
    "run_chai1",
    "stage_outputs",
]
