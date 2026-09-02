"""Boltz-2 / Boltz-2x cofolding wrapper.

The wrapper has three responsibilities:

1. ``prepare_input(...)`` — translate a :class:`Target` into Boltz's input YAML
   (``version: 1`` schema with ``sequences`` + optional ``properties.affinity``).
2. ``build_predict_cmd(...)`` — assemble the ``boltz predict`` argv (pure).
3. ``parse_outputs(...)`` — read the predictions tree back into
   :class:`Boltz2Sample` rows including pLDDT, ipTM, and affinity readouts.

GPU work runs inside ``external/.venvs/boltz/`` via SLURM; this module never
touches CUDA itself. The runner uses :mod:`casp17.runtime.env` so the venv
python and weights cache always resolve under ``external/``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import string
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml

from casp17.io.series_spec import ComplexSpec
from casp17.io.target import Target
from casp17.runtime.env import external_dir, repo_root, venv_python

MsaMode = Literal["empty", "server", "file"]


@dataclass(frozen=True)
class Boltz2Config:
    """Boltz-2 inference knobs.

    ``variant`` selects the weight set: ``boltz2`` is the plain head, ``boltz2x``
    runs with steered potentials (``--use_potentials``).
    """

    variant: Literal["boltz2", "boltz2x"] = "boltz2"
    diffusion_samples: int = 5
    recycling_steps: int = 3
    sampling_steps: int = 200
    msa_mode: MsaMode = "server"  # "file" requires per-chain a3m paths; "empty" disables MSA entirely
    enable_affinity: bool = True
    seed: int | None = None
    extra_args: tuple[str, ...] = ()

    @property
    def use_potentials(self) -> bool:
        return self.variant == "boltz2x"


@dataclass(frozen=True)
class Boltz2Sample:
    """One Boltz prediction sample (per-seed x per-diffusion combination)."""

    model_index: int
    cif_path: Path
    confidence_score: float | None
    ptm: float | None
    iptm: float | None
    complex_plddt: float | None
    chains_ptm: dict[str, float]
    pair_chains_iptm: dict[str, float]
    affinity_pred_value: float | None  # log10(IC50)  — None if not requested
    affinity_probability_binary: float | None
    raw_confidence: dict[str, object] = field(default_factory=dict)


def prepare_input(
    target: Target,
    *,
    out_yaml: Path,
    msa_paths: dict[str, Path] | None = None,
    msa_mode: MsaMode = "empty",
    affinity_ligand_id: str | None = None,
) -> Path:
    """Write a Boltz-2 input YAML for ``target``. Returns the YAML path."""
    sequences: list[dict[str, object]] = []
    chain_ids = _expand_chain_ids(target)
    for chain in target.chains:
        ids = chain_ids[chain.chain_id]
        entry: dict[str, object] = {
            # Boltz encodes identical subunits as a list of ids on one record;
            # a bare string here would silently model an oligomer as a monomer.
            "id": ids[0] if len(ids) == 1 else ids,
            "sequence": chain.sequence,
        }
        if chain.molecule_type == "protein":
            if msa_mode == "empty":
                entry["msa"] = "empty"
            elif msa_mode == "file":
                if not msa_paths or chain.chain_id not in msa_paths:
                    raise ValueError(
                        f"msa_mode='file' requires msa_paths[{chain.chain_id}]; missing"
                    )
                entry["msa"] = str(msa_paths[chain.chain_id].resolve())
            # msa_mode == "server" -> omit the msa key; CLI sets --use_msa_server
            sequences.append({"protein": entry})
        else:
            # RNA/DNA: Boltz has no MSA pipeline for nucleic acids; just emit the
            # bare sequence under the corresponding block type.
            sequences.append({chain.molecule_type: entry})

    for lig in target.ligands:
        ligand_chain_id = _ligand_chain_id(lig.index)
        ligand_entry: dict[str, object] = {"id": ligand_chain_id}
        if lig.ccd_code:
            ligand_entry["ccd"] = lig.ccd_code
        else:
            ligand_entry["smiles"] = _strip_isotopes(lig.smiles)
        sequences.append({"ligand": ligand_entry})

    body: dict[str, object] = {"version": 1, "sequences": sequences}

    affinity_chain = _resolve_affinity_chain(target, affinity_ligand_id)
    if affinity_chain is not None:
        body["properties"] = [{"affinity": {"binder": affinity_chain}}]

    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    with out_yaml.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(body, fh, sort_keys=False)
    return out_yaml


def prepare_series_inputs(
    target: Target,
    out_dir: Path,
    *,
    msa_paths: dict[str, Path] | None = None,
    msa_mode: MsaMode = "empty",
    cofactor_ccds: tuple[str, ...] = (),
) -> list[Path]:
    """Emit one Boltz YAML per ligand for a ligand-series target.

    Each YAML contains the receptor chains plus ONE screening ligand with
    affinity.binder pointing at that ligand's chain. ``cofactor_ccds`` (e.g.
    ``("ZN",)`` for a metalloprotease, ``("SAM",)`` for a methyltransferase) are
    added to EVERY YAML as extra CCD ligands so the holo active site is modeled;
    they are NOT set as the affinity binder. Without them the apo active site is
    under-attractive and fragments dock elsewhere (see L01 BFT1 catalytic Zn).

    Returns the list of written YAML paths (one per ``target.ligands`` entry).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for lig in target.ligands:
        sequences: list[dict[str, object]] = []
        # Receptor chains (shared across all series jobs)
        for chain in target.chains:
            entry: dict[str, object] = {
                "id": chain.chain_id,
                "sequence": chain.sequence,
            }
            if chain.molecule_type == "protein":
                if msa_mode == "empty":
                    entry["msa"] = "empty"
                elif msa_mode == "file":
                    if not msa_paths or chain.chain_id not in msa_paths:
                        raise ValueError(
                            f"msa_mode='file' requires msa_paths[{chain.chain_id}]; missing"
                        )
                    entry["msa"] = str(msa_paths[chain.chain_id].resolve())
                sequences.append({"protein": entry})
            else:
                sequences.append({chain.molecule_type: entry})
        # Single ligand for this job
        ligand_chain_id = _ligand_chain_id(lig.index)
        ligand_entry: dict[str, object] = {"id": ligand_chain_id}
        if lig.ccd_code:
            ligand_entry["ccd"] = lig.ccd_code
        else:
            ligand_entry["smiles"] = _strip_isotopes(lig.smiles)
        sequences.append({"ligand": ligand_entry})

        # Non-binder cofactors (metal ion / SAM etc.) modeled in every job so the
        # holo active site forms. Distinct chain ids; never the affinity binder.
        for cof_i, ccd in enumerate(cofactor_ccds):
            sequences.append({"ligand": {"id": f"COF{cof_i}", "ccd": ccd}})

        body: dict[str, object] = {"version": 1, "sequences": sequences}
        # Affinity binder = the screening ligand's chain (series job: one binder per YAML)
        body["properties"] = [{"affinity": {"binder": ligand_chain_id}}]

        out_yaml = out_dir / f"series_L{lig.index}.yaml"
        with out_yaml.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(body, fh, sort_keys=False)
        paths.append(out_yaml)
    return paths


def prepare_phase2_inputs(
    specs: Sequence[ComplexSpec],
    out_dir: Path,
    *,
    receptor_sequence: str,
    receptor_chain_id: str = "A",
    msa_path: Path | None = None,
) -> list[Path]:
    """Emit one Boltz YAML per phase-2 complex, named ``<casp_id>.yaml``.

    Unlike the stage-1 screening fan-out this folds the *whole* complex the
    experimentalists report: every stoichiometric copy of the fragment plus the
    constitutive cofactor (catalytic Zn for BFT1, SFG for MmaA1). Both matter —
    an apo active site under-attracts fragments, and a second copy that is not
    in the input cannot be placed afterwards without inventing its site.

    Ligand chains are named ``L<mdl_id>`` so the chain id and the ``LIGAND``
    record id of the submission are the same number; the assembler relies on it.

    ``msa_path`` is a Boltz MSA file (``.csv``/``.a3m``) for the receptor. It is
    required in practice: the stage-1 screen ran ``msa: empty`` for throughput,
    which is not good enough for a pose submission.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for spec in specs:
        protein: dict[str, object] = {"id": receptor_chain_id, "sequence": receptor_sequence}
        protein["msa"] = str(msa_path.resolve()) if msa_path is not None else "empty"
        sequences: list[dict[str, object]] = [{"protein": protein}]

        # Copies of one entity share a YAML entry with a list of chain ids; that
        # is Boltz's own idiom for stoichiometry and keeps the featurization shared.
        for name in dict.fromkeys(e.name for e in spec.entries):
            group = [e for e in spec.entries if e.name == name]
            ids = [_ligand_chain_id(e.mdl_id) for e in group]
            entry: dict[str, object] = {"id": ids[0] if len(ids) == 1 else ids}
            ccd = group[0].ccd_code
            if ccd:
                entry["ccd"] = ccd
            else:
                entry["smiles"] = _strip_isotopes(group[0].smiles)
            sequences.append({"ligand": entry})

        out_yaml = out_dir / f"{spec.casp_id}.yaml"
        with out_yaml.open("w", encoding="utf-8") as fh:
            yaml.safe_dump({"version": 1, "sequences": sequences}, fh, sort_keys=False)
        paths.append(out_yaml)
    return paths


def _expand_chain_ids(target: Target) -> dict[str, list[str]]:
    """Allocate one Boltz chain id per copy, keyed by the target's chain id.

    The first copy keeps the target's own id so existing single-copy behaviour
    and downstream chain matching are unchanged; extra copies take the next
    unused uppercase letters. Ligand ids are ``L<n>`` so they never collide.
    """
    taken = {chain.chain_id for chain in target.chains}
    spare = [c for c in string.ascii_uppercase if c not in taken]
    out: dict[str, list[str]] = {}
    for chain in target.chains:
        ids = [chain.chain_id]
        for _ in range(max(1, chain.copies) - 1):
            if not spare:
                raise ValueError(
                    f"{target.target_id}: ran out of chain ids expanding "
                    f"{chain.chain_id} to {chain.copies} copies"
                )
            ids.append(spare.pop(0))
        out[chain.chain_id] = ids
    return out


def _ligand_chain_id(index: int) -> str:
    """Map the 1-based CASP ligand index to a Boltz-friendly chain id (L1, L2, ...)."""
    return f"L{index}"


def _strip_isotopes(smiles: str) -> str:
    """Drop isotope labels from a SMILES (e.g. ``[2H]O[2H]`` -> ``[H]O[H]``).

    Isotopes never change binding geometry, but Boltz-2 mishandles isotope
    notation (deuterated water collapsed to a degenerate 1-atom output), so we
    fold the chemically-equivalent unlabelled molecule. An isotope is the only
    thing that puts a digit immediately after ``[`` in SMILES (H-counts/charges
    follow the element), so removing leading in-bracket digits is safe.
    """
    return re.sub(r"\[(\d+)", "[", smiles)


def _resolve_affinity_chain(target: Target, override: str | None) -> str | None:
    """Pick the (single) ligand chain that gets affinity treatment.

    Boltz limits affinity to one ligand and at most 128 heavy atoms. We pick the
    largest organic ligand that's neither an ion nor a cofactor, unless the
    caller has overridden via ``affinity_ligand_id``.
    """
    if override is not None:
        return override
    candidates = [lig for lig in target.ligands if not lig.is_ion and not lig.is_cofactor]
    if not candidates:
        return None
    primary = max(candidates, key=lambda lig: -lig.index)  # lowest index wins on ties
    return _ligand_chain_id(primary.index)


def build_predict_cmd(
    *,
    venv_py: Path,
    input_yaml: Path,
    out_dir: Path,
    config: Boltz2Config,
    cache_dir: Path | None = None,
) -> list[str]:
    """Compose ``boltz predict ...`` argv. Pure.

    Uses the ``boltz`` entry-point script in the venv's ``bin/`` rather than
    ``python -m boltz``: Boltz's ``__main__`` is not a runnable module.
    """
    boltz_bin = venv_py.parent / "boltz"
    cmd: list[str] = [
        str(boltz_bin),
        "predict",
        str(input_yaml),
        "--out_dir",
        str(out_dir),
        "--diffusion_samples",
        str(config.diffusion_samples),
        "--recycling_steps",
        str(config.recycling_steps),
        "--sampling_steps",
        str(config.sampling_steps),
    ]
    if cache_dir is not None:
        cmd += ["--cache", str(cache_dir)]
    if config.msa_mode == "server":
        cmd.append("--use_msa_server")
    if config.use_potentials:
        cmd.append("--use_potentials")
    if config.seed is not None:
        cmd += ["--seed", str(config.seed)]
    cmd += list(config.extra_args)
    return cmd


def predictions_subdir(out_dir: Path, input_yaml: Path) -> Path:
    """Locate Boltz's prediction directory.

    Boltz 2.x writes to ``<out_dir>/boltz_results_<stem>/predictions/<stem>/``;
    older builds dropped them in ``<out_dir>/predictions/<stem>/``. We try both
    so the wrapper survives upstream layout changes without needing a version
    pin.
    """
    stem = input_yaml.stem
    candidates = [
        out_dir / f"boltz_results_{stem}" / "predictions" / stem,
        out_dir / f"boltz_results_{stem}" / stem,
        out_dir / "predictions" / stem,
    ]
    for cand in candidates:
        if cand.is_dir():
            return cand
    return candidates[0]  # default to the 2.x layout for the post-run check


def parse_outputs(predictions_dir: Path) -> list[Boltz2Sample]:
    """Walk a ``predictions/<job>/`` directory and return one row per CIF model."""
    if not predictions_dir.is_dir():
        raise FileNotFoundError(f"predictions dir missing: {predictions_dir}")

    job = predictions_dir.name
    cifs = sorted(predictions_dir.glob(f"{job}_model_*.cif"))
    affinity_path = predictions_dir / f"affinity_{job}.json"
    affinity_blob: dict[str, object] = {}
    if affinity_path.is_file():
        affinity_blob = json.loads(affinity_path.read_text(encoding="utf-8"))

    samples: list[Boltz2Sample] = []
    for cif in cifs:
        # ``..._model_<n>.cif`` -> n
        try:
            idx = int(cif.stem.rsplit("_", 1)[1])
        except (IndexError, ValueError):
            continue
        confidence_path = predictions_dir / f"confidence_{job}_model_{idx}.json"
        conf: dict[str, object] = {}
        if confidence_path.is_file():
            conf = json.loads(confidence_path.read_text(encoding="utf-8"))
        samples.append(
            Boltz2Sample(
                model_index=idx,
                cif_path=cif,
                confidence_score=_get_float(conf, "confidence_score"),
                ptm=_get_float(conf, "ptm"),
                iptm=_get_float(conf, "iptm"),
                complex_plddt=_get_float(conf, "complex_plddt"),
                chains_ptm=_get_str_float_dict(conf, "chains_ptm"),
                pair_chains_iptm=_get_str_float_dict(conf, "pair_chains_iptm"),
                affinity_pred_value=_get_float(affinity_blob, "affinity_pred_value"),
                affinity_probability_binary=_get_float(
                    affinity_blob, "affinity_probability_binary"
                ),
                raw_confidence=conf,
            )
        )
    samples.sort(key=lambda s: s.model_index)
    return samples


def _get_float(blob: dict[str, object], key: str) -> float | None:
    val = blob.get(key)
    if val is None:
        return None
    try:
        return float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _get_str_float_dict(blob: dict[str, object], key: str) -> dict[str, float]:
    val = blob.get(key)
    if not isinstance(val, dict):
        return {}
    out: dict[str, float] = {}
    for k, v in val.items():
        try:
            out[str(k)] = float(v)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
    return out


def run_boltz(
    *,
    input_yaml: Path,
    out_dir: Path,
    config: Boltz2Config = Boltz2Config(),
    venv_py: Path | None = None,
    cache_dir: Path | None = None,
    env: dict[str, str] | None = None,
) -> list[Boltz2Sample]:
    """End-to-end runner. **Must be invoked on a GPU node.**

    ``venv_py`` defaults to ``external/.venvs/boltz/bin/python``. The wrapper
    raises ``FileNotFoundError`` early if the venv is missing so SLURM jobs fail
    fast instead of hanging on a GPU node.
    """
    venv_py = venv_py or venv_python("boltz")
    if not venv_py.is_file():
        raise FileNotFoundError(
            f"Boltz venv python missing: {venv_py}. Run scripts/install/boltz.sh."
        )

    cache_dir = (cache_dir or external_dir() / "cache" / "boltz").resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Boltz keys its output directory off the input yaml stem and *re-uses*
    # an existing predictions tree if found. That makes a re-run with a
    # different `--diffusion_samples` silently keep the previous sample count.
    # Wipe the previous predictions so each call honours the new sample knob.
    stale = out_dir / f"boltz_results_{input_yaml.stem}"
    if stale.is_dir():
        shutil.rmtree(stale)

    cmd = build_predict_cmd(
        venv_py=venv_py,
        input_yaml=input_yaml,
        out_dir=out_dir,
        config=config,
        cache_dir=cache_dir,
    )

    merged_env = os.environ.copy()
    venv_bin = str(venv_py.parent)
    merged_env["PATH"] = venv_bin + os.pathsep + merged_env.get("PATH", "")
    # NVRTC-compiled kernels (cuequivariance, torch.compile) dlopen
    # libnvrtc-builtins.so via LD_LIBRARY_PATH; the wheels ship those under
    # nvidia/cu13/lib and nvidia/cuda_nvrtc/lib but neither is on the inherited
    # path. Prepend every venv-bundled nvidia lib dir so JIT compilation finds
    # its runtime helpers regardless of the host CUDA install.
    site_pkgs = venv_py.parent.parent / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    nvidia_lib_dirs = sorted(
        {str(p) for p in site_pkgs.glob("nvidia/*/lib") if p.is_dir()}
    )
    if nvidia_lib_dirs:
        merged_env["LD_LIBRARY_PATH"] = (
            os.pathsep.join(nvidia_lib_dirs)
            + os.pathsep
            + merged_env.get("LD_LIBRARY_PATH", "")
        )
    if env:
        merged_env.update(env)
    started = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=merged_env, check=False)
    elapsed = time.time() - started
    if proc.returncode != 0:
        raise RuntimeError(
            f"boltz predict failed (exit {proc.returncode}, {elapsed:.1f}s)\n"
            f"cmd: {' '.join(cmd)}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )

    pred_dir = predictions_subdir(out_dir, input_yaml)
    if not pred_dir.is_dir():
        raise RuntimeError(
            f"boltz exited 0 but predictions dir missing: {pred_dir}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return parse_outputs(pred_dir)


def stage_outputs(samples: Sequence[Boltz2Sample], staging_dir: Path) -> list[Path]:
    """Copy CIFs into a per-stage staging dir; return their new paths.

    The pipeline keeps the canonical Boltz output tree intact for re-runs and
    materializes a flat copy under ``runs/<id>/fold/boltz2/staged/`` for
    downstream stages that prefer fixed-name access.
    """
    staging_dir.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    for sample in samples:
        dst = staging_dir / f"model_{sample.model_index}.cif"
        shutil.copy2(sample.cif_path, dst)
        out.append(dst)
    return out


__all__ = [
    "Boltz2Config",
    "Boltz2Sample",
    "build_predict_cmd",
    "parse_outputs",
    "predictions_subdir",
    "prepare_input",
    "prepare_phase2_inputs",
    "prepare_series_inputs",
    "repo_root",  # convenience re-export for SLURM scripts
    "run_boltz",
    "stage_outputs",
]
