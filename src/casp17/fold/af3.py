"""AlphaFold 3 wrapper (Lane A).

AF3 weights are gated behind DeepMind's non-commercial licence; this wrapper
is intentionally a thin adapter that mirrors the Boltz / Chai / Protenix
shape so we can flip a switch the moment the licence clears. Every entry
point degrades gracefully when the venv or weights are absent — calling
``run_af3`` raises ``FileNotFoundError`` early with a pointer to the install
script rather than half-running with a missing model.

When the AF3 inference repository (https://github.com/google-deepmind/alphafold3)
is cloned into ``external/src/af3``, the wrapper invokes
``alphafold3.run_alphafold`` in the project venv and parses the output
``predictions/*.cif`` + ``ranking_scores.csv`` files into :class:`Af3Sample`
rows that the dispatcher consumes uniformly.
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
class Af3Config:
    """AlphaFold 3 inference knobs.

    Mirrors ``alphafold3/run_alphafold.py`` flags. ``num_diffusion_samples``
    is the published default; ``num_recycles`` is per-cycle iteration.
    """

    num_diffusion_samples: int = 5
    num_recycles: int = 10
    num_seeds: int = 1
    seed: int = 0xC457
    use_msa: bool = True
    extra_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class Af3Sample:
    sample_index: int
    cif_path: Path
    confidence_score: float | None  # ranking_score from AF3 ranking_scores.csv
    plddt: float | None
    iptm: float | None
    ptm: float | None
    confidence_path: Path | None = None
    raw: dict[str, object] = field(default_factory=dict)


def prepare_input(target: Target, out_json: Path) -> Path:
    """Write an AF3 input JSON for ``target``.

    AF3 expects a flat JSON with ``name``, ``sequences`` (one entry per
    polymer + ligand), and ``modelSeeds``. Ligand entries can use either
    SMILES or CCD codes — we prefer CCD when available for parity with the
    other cofolders.
    """
    out_json.parent.mkdir(parents=True, exist_ok=True)
    sequences: list[dict[str, object]] = []
    for chain in target.chains:
        polymer_entry: dict[str, object] = {
            "id": chain.chain_id,
            "sequence": chain.sequence,
        }
        if chain.molecule_type == "protein":
            polymer_entry["modifications"] = []
        sequences.append({chain.molecule_type: polymer_entry})
    for lig in target.ligands:
        ligand_entry: dict[str, object] = {"id": f"L{lig.index}"}
        if lig.ccd_code:
            ligand_entry["ccdCodes"] = [lig.ccd_code]
        else:
            ligand_entry["smiles"] = lig.smiles
        sequences.append({"ligand": ligand_entry})
    body = {
        "name": target.target_id,
        "modelSeeds": [0xC457],
        "sequences": sequences,
        "dialect": "alphafold3",
        "version": 1,
    }
    out_json.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    return out_json


def build_predict_cmd(
    *,
    venv_py: Path,
    src_dir: Path,
    input_json: Path,
    out_dir: Path,
    config: Af3Config,
) -> list[str]:
    """Compose ``python run_alphafold.py`` argv. Pure."""
    cmd: list[str] = [
        str(venv_py),
        str(src_dir / "run_alphafold.py"),
        f"--json_path={input_json}",
        f"--output_dir={out_dir}",
        f"--num_diffusion_samples={config.num_diffusion_samples}",
        f"--num_recycles={config.num_recycles}",
        f"--num_seeds={config.num_seeds}",
    ]
    if not config.use_msa:
        cmd.append("--no_msa_search")
    cmd += list(config.extra_args)
    return cmd


def parse_outputs(out_dir: Path, *, target_id: str) -> list[Af3Sample]:
    """Walk ``out_dir/<target>/`` and pair each CIF with its ranking score."""
    if not out_dir.is_dir():
        raise FileNotFoundError(f"af3 output dir missing: {out_dir}")
    pred_dir = out_dir / target_id.lower()
    if not pred_dir.is_dir():
        pred_dir = out_dir
    cifs = sorted(pred_dir.rglob("*model*.cif"))
    if not cifs:
        cifs = sorted(pred_dir.rglob("*.cif"))
    rankings: dict[int, dict[str, float]] = {}
    ranking_csv = pred_dir / "ranking_scores.csv"
    if ranking_csv.is_file():
        rankings = _parse_ranking_csv(ranking_csv)

    samples: list[Af3Sample] = []
    for cif in cifs:
        try:
            idx = int(cif.stem.rsplit("_", 1)[-1])
        except (IndexError, ValueError):
            idx = len(samples)
        scores = rankings.get(idx, {})
        samples.append(
            Af3Sample(
                sample_index=idx,
                cif_path=cif,
                confidence_score=scores.get("ranking_score"),
                plddt=scores.get("plddt"),
                iptm=scores.get("iptm"),
                ptm=scores.get("ptm"),
                confidence_path=ranking_csv if ranking_csv.is_file() else None,
                raw=dict(scores),
            )
        )
    samples.sort(key=lambda s: s.sample_index)
    return samples


def _parse_ranking_csv(path: Path) -> dict[int, dict[str, float]]:
    """Parse AF3's ``ranking_scores.csv`` (header + per-sample rows)."""
    rows = path.read_text(encoding="utf-8").splitlines()
    if len(rows) < 2:
        return {}
    header = [c.strip() for c in rows[0].split(",")]
    out: dict[int, dict[str, float]] = {}
    for raw in rows[1:]:
        cols = [c.strip() for c in raw.split(",")]
        if len(cols) != len(header):
            continue
        record: dict[str, float] = {}
        idx_value: int | None = None
        for k, v in zip(header, cols, strict=True):
            try:
                fv = float(v)
            except ValueError:
                continue
            if k.lower() in {"sample_idx", "sample_index", "sample"}:
                idx_value = int(fv)
            else:
                record[k] = fv
        if idx_value is not None:
            out[idx_value] = record
    return out


def run_af3(
    *,
    target: Target,
    out_dir: Path,
    config: Af3Config | None = None,
    venv_py: Path | None = None,
    src_dir: Path | None = None,
    env: dict[str, str] | None = None,
) -> list[Af3Sample]:
    """End-to-end runner. **Must be invoked on a GPU node.**

    Raises ``FileNotFoundError`` early when the AF3 venv or weights are
    missing so SLURM jobs fail fast with an actionable message.
    """
    cfg = config or Af3Config()
    venv_py = venv_py or venv_python("af3")
    if not venv_py.is_file():
        raise FileNotFoundError(
            f"AlphaFold3 venv python missing: {venv_py}. Run scripts/install/af3.sh "
            "after the licence clears."
        )
    src_dir = src_dir or (external_dir() / "src" / "af3")
    if not (src_dir / "run_alphafold.py").is_file():
        raise FileNotFoundError(
            f"AlphaFold3 source missing at {src_dir}. Run scripts/install/af3.sh."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    input_json = prepare_input(target, out_dir / "input.json")

    cmd = build_predict_cmd(
        venv_py=venv_py,
        src_dir=src_dir,
        input_json=input_json,
        out_dir=out_dir,
        config=cfg,
    )

    cache_dir = (external_dir() / "cache" / "af3").resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = (external_dir() / "weights" / "af3").resolve()
    merged_env = os.environ.copy()
    merged_env.setdefault("AF3_DB_DIR", str(cache_dir))
    merged_env.setdefault("AF3_MODEL_PARAMETERS_DIR", str(weights_dir))
    venv_bin = str(venv_py.parent)
    merged_env["PATH"] = venv_bin + os.pathsep + merged_env.get("PATH", "")
    if env:
        merged_env.update(env)

    started = time.time()
    proc = subprocess.run(
        cmd, capture_output=True, text=True, env=merged_env, cwd=str(src_dir), check=False
    )
    elapsed = time.time() - started
    if proc.returncode != 0:
        raise RuntimeError(
            f"alphafold3 inference failed (exit {proc.returncode}, {elapsed:.1f}s)\n"
            f"cmd: {' '.join(cmd)}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return parse_outputs(out_dir, target_id=target.target_id)


def stage_outputs(samples: Sequence[Af3Sample], staging_dir: Path) -> list[Path]:
    """Copy CIFs into a flat staging dir using the cofold-canonical naming."""
    staging_dir.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    for sample in samples:
        dst = staging_dir / f"model_{sample.sample_index}.cif"
        shutil.copy2(sample.cif_path, dst)
        out.append(dst)
    return out


__all__ = [
    "Af3Config",
    "Af3Sample",
    "build_predict_cmd",
    "parse_outputs",
    "prepare_input",
    "repo_root",
    "run_af3",
    "stage_outputs",
]
