"""Protenix cofolding wrapper (Lane A).

Protenix uses an AF3-style JSON input describing protein chains plus ligand
SMILES / CCD codes. The CLI is ``protenix predict --input <input.json>
--out_dir <dir>`` which writes mmCIF samples + a per-sample confidence file.

Same shape as :mod:`casp17.fold.boltz2` and :mod:`casp17.fold.chai1`: prepare
input, build the predict argv, parse the output tree.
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
class ProtenixConfig:
    n_sample: int = 5
    n_cycle: int = 10
    n_step: int = 200
    seed: int = 0xC457
    use_msa_server: bool = True  # Protenix supports the ColabFold MSA server out of the box
    extra_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProtenixSample:
    sample_index: int
    cif_path: Path
    confidence_score: float | None
    iptm: float | None
    ptm: float | None
    plddt: float | None
    confidence_path: Path | None = None
    raw: dict[str, object] = field(default_factory=dict)


def prepare_input(target: Target, out_json: Path) -> Path:
    """Write a Protenix-style input JSON for ``target``."""
    out_json.parent.mkdir(parents=True, exist_ok=True)
    sequences: list[dict[str, object]] = []
    for chain in target.chains:
        # AF3-style block names: proteinChain, rnaSequence, dnaSequence.
        block_key = {
            "protein": "proteinChain",
            "rna": "rnaSequence",
            "dna": "dnaSequence",
        }[chain.molecule_type]
        sequences.append(
            {
                block_key: {
                    "sequence": chain.sequence,
                    "count": chain.copies,
                    "name": f"chain_{chain.chain_id}",
                }
            }
        )
    for lig in target.ligands:
        if lig.ccd_code:
            sequences.append(
                {"ligand": {"ligand": f"CCD_{lig.ccd_code}", "count": 1, "name": lig.name}}
            )
        else:
            sequences.append(
                {"ligand": {"ligand": lig.smiles, "count": 1, "name": lig.name}}
            )
    body = [
        {
            "name": target.target_id,
            "sequences": sequences,
            "modelSeeds": [0xC457],
            "covalent_bonds": [],
        }
    ]
    out_json.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    return out_json


def build_predict_cmd(
    *,
    venv_py: Path,
    input_json: Path,
    out_dir: Path,
    config: ProtenixConfig,
    use_msa: bool = True,
    use_rna_msa: bool = False,
) -> list[str]:
    """Compose ``protenix pred ...`` argv. Pure.

    Targets Protenix CLI v0.5+ (``pred`` subcommand). The earlier ``predict``
    subcommand and ``--input_json_path``/``--dump_dir``/``--n_*``/``--seed``
    options were renamed in upstream's CLI revamp.
    """
    protenix_bin = venv_py.parent / "protenix"
    cmd: list[str] = [
        str(protenix_bin),
        "pred",
        "--input",
        str(input_json),
        "--out_dir",
        str(out_dir),
        "--seeds",
        str(config.seed),
        "--cycle",
        str(config.n_cycle),
        "--step",
        str(config.n_step),
        "--sample",
        str(config.n_sample),
        "--use_msa",
        "True" if use_msa else "False",
        "--use_rna_msa",
        "True" if use_rna_msa else "False",
    ]
    cmd += list(config.extra_args)
    return cmd


def parse_outputs(out_dir: Path) -> list[ProtenixSample]:
    """Walk Protenix's output tree (``out_dir/<target>/predictions/sample_*.cif``)."""
    if not out_dir.is_dir():
        raise FileNotFoundError(f"protenix output dir missing: {out_dir}")
    samples: list[ProtenixSample] = []
    candidates = list(out_dir.rglob("*sample_*.cif"))
    if not candidates:
        candidates = list(out_dir.rglob("*.cif"))
    candidates.sort()
    for cif in candidates:
        try:
            idx = int(cif.stem.rsplit("_", 1)[-1])
        except (IndexError, ValueError):
            idx = len(samples)
        confidence_path: Path | None = None
        for cand in (
            cif.with_suffix(".json"),
            cif.parent / f"confidence_{idx}.json",
            cif.parent / "summary_confidences.json",
        ):
            if cand.is_file():
                confidence_path = cand
                break
        scores: dict[str, object] = {}
        if confidence_path is not None:
            try:
                scores = json.loads(confidence_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                scores = {}
        samples.append(
            ProtenixSample(
                sample_index=idx,
                cif_path=cif,
                confidence_score=_get_float(scores, "ranking_confidence")
                or _get_float(scores, "confidence_score"),
                iptm=_get_float(scores, "iptm"),
                ptm=_get_float(scores, "ptm"),
                plddt=_get_float(scores, "plddt"),
                confidence_path=confidence_path,
                raw=scores,
            )
        )
    samples.sort(key=lambda s: s.sample_index)
    return samples


def run_protenix(
    *,
    target: Target,
    out_dir: Path,
    config: ProtenixConfig = ProtenixConfig(),
    venv_py: Path | None = None,
    env: dict[str, str] | None = None,
) -> list[ProtenixSample]:
    """End-to-end runner. **Must be invoked on a GPU node.**"""
    venv_py = venv_py or venv_python("protenix")
    if not venv_py.is_file():
        raise FileNotFoundError(
            f"Protenix venv python missing: {venv_py}. Run scripts/install/protenix.sh."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    input_json = prepare_input(target, out_dir / "input.json")

    has_protein = any(ch.molecule_type == "protein" for ch in target.chains)
    cmd = build_predict_cmd(
        venv_py=venv_py,
        input_json=input_json,
        out_dir=out_dir,
        config=config,
        use_msa=config.use_msa_server and has_protein,
        use_rna_msa=False,  # RNA MSA requires Rfam/RNAcentral DBs we don't ship.
    )
    cache_dir = (external_dir() / "cache" / "protenix").resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    merged_env = os.environ.copy()
    # Protenix JIT-compiles a CUDA C++ extension via torch.utils.cpp_extension,
    # which shells out to `ninja`. The ninja binary ships in the venv but isn't
    # on the inherited PATH, so prepend the venv's bin/ here.
    venv_bin = str(venv_py.parent)
    merged_env["PATH"] = venv_bin + os.pathsep + merged_env.get("PATH", "")
    merged_env.setdefault("PROTENIX_CACHE_DIR", str(cache_dir))
    if env:
        merged_env.update(env)

    started = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=merged_env, check=False)
    elapsed = time.time() - started
    if proc.returncode != 0:
        raise RuntimeError(
            f"protenix predict failed (exit {proc.returncode}, {elapsed:.1f}s)\n"
            f"cmd: {' '.join(cmd)}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return parse_outputs(out_dir)


def stage_outputs(samples: Sequence[ProtenixSample], staging_dir: Path) -> list[Path]:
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
    "ProtenixConfig",
    "ProtenixSample",
    "build_predict_cmd",
    "parse_outputs",
    "prepare_input",
    "repo_root",
    "run_protenix",
    "stage_outputs",
]
