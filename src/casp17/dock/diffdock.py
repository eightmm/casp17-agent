"""DiffDock-L wrapper (Lane C, ML docking).

DiffDock-L is a diffusion-based ligand pose generator. We use it as a second
Lane C source alongside Vina: where Vina samples local minima around a pocket
centre, DiffDock samples globally and learns geometric priors from the
training set.

The upstream CLI is ``inference.py`` invoked from the cloned source tree. We
build a small CSV ("complex_name,protein_path,ligand_description,..."),
invoke the model from ``external/.venvs/diffdock/``, and parse the output
SDFs back into our :class:`DiffDockPose` rows.
"""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from casp17.runtime.env import external_dir, repo_root, venv_python


@dataclass(frozen=True)
class DiffDockConfig:
    samples_per_complex: int = 10
    inference_steps: int = 20
    actual_steps: int = 18
    no_final_step_noise: bool = True
    extra_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class DiffDockPose:
    complex_name: str
    sdf_path: Path
    rank: int  # 1-indexed; 1 is the highest-confidence pose
    confidence: float | None
    aux: dict[str, object] = field(default_factory=dict)


def _diffdock_src_dir() -> Path:
    return external_dir() / "src" / "diffdock"


def write_input_csv(
    *,
    complex_name: str,
    receptor_pdb: Path,
    ligand_smiles: str,
    out_csv: Path,
) -> Path:
    """Build a one-row CSV that DiffDock's ``inference.py --protein_ligand_csv`` reads."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["complex_name", "protein_path", "ligand_description", "protein_sequence"])
        writer.writerow([complex_name, str(receptor_pdb.resolve()), ligand_smiles, ""])
    return out_csv


def build_inference_cmd(
    *,
    venv_py: Path,
    src_dir: Path,
    input_csv: Path,
    out_dir: Path,
    config: DiffDockConfig,
) -> list[str]:
    """Compose ``python inference.py`` argv. Pure."""
    cmd: list[str] = [
        str(venv_py),
        str(src_dir / "inference.py"),
        "--protein_ligand_csv",
        str(input_csv),
        "--out_dir",
        str(out_dir),
        "--samples_per_complex",
        str(config.samples_per_complex),
        "--inference_steps",
        str(config.inference_steps),
        "--actual_steps",
        str(config.actual_steps),
    ]
    if config.no_final_step_noise:
        cmd.append("--no_final_step_noise")
    cmd += list(config.extra_args)
    return cmd


def parse_outputs(out_dir: Path, *, complex_name: str) -> list[DiffDockPose]:
    """Walk DiffDock's per-complex output directory and rank the poses.

    DiffDock writes ``<out_dir>/<complex_name>/rank<N>_confidence<C>.sdf``
    (older versions name them ``rank<N>.sdf``). We parse rank/confidence
    out of the filename.
    """
    cdir = out_dir / complex_name
    if not cdir.is_dir():
        # Fall back: some configs put SDFs directly under out_dir.
        cdir = out_dir
    out: list[DiffDockPose] = []
    for sdf in sorted(cdir.glob("rank*.sdf")):
        stem = sdf.stem
        rank: int | None = None
        confidence: float | None = None
        # `rank1` or `rank1_confidence-1.23`
        try:
            head = stem.split("_", 1)[0]
            if head.startswith("rank"):
                rank = int(head[len("rank") :])
        except ValueError:
            rank = None
        if "_confidence" in stem:
            tail = stem.split("_confidence", 1)[1]
            try:
                confidence = float(tail)
            except ValueError:
                confidence = None
        out.append(
            DiffDockPose(
                complex_name=complex_name,
                sdf_path=sdf,
                rank=rank if rank is not None else len(out) + 1,
                confidence=confidence,
            )
        )
    out.sort(key=lambda p: p.rank)
    return out


def run_diffdock(
    *,
    complex_name: str,
    receptor_pdb: Path,
    ligand_smiles: str,
    out_dir: Path,
    config: DiffDockConfig = DiffDockConfig(),
    venv_py: Path | None = None,
    src_dir: Path | None = None,
    env: dict[str, str] | None = None,
) -> list[DiffDockPose]:
    """End-to-end runner. **Must be invoked on a GPU node.**"""
    venv_py = venv_py or venv_python("diffdock")
    if not venv_py.is_file():
        raise FileNotFoundError(
            f"DiffDock venv python missing: {venv_py}. Run scripts/install/diffdock.sh."
        )
    src_dir = src_dir or _diffdock_src_dir()
    if not (src_dir / "inference.py").is_file():
        raise FileNotFoundError(
            f"DiffDock source missing at {src_dir}. Run scripts/install/diffdock.sh."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    input_csv = write_input_csv(
        complex_name=complex_name,
        receptor_pdb=receptor_pdb,
        ligand_smiles=ligand_smiles,
        out_csv=out_dir / "input.csv",
    )

    cmd = build_inference_cmd(
        venv_py=venv_py,
        src_dir=src_dir,
        input_csv=input_csv,
        out_dir=out_dir,
        config=config,
    )

    cache_dir = (external_dir() / "cache" / "diffdock").resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    merged_env = os.environ.copy()
    merged_env.setdefault("DIFFDOCK_CACHE_DIR", str(cache_dir))
    if env:
        merged_env.update(env)

    started = time.time()
    proc = subprocess.run(
        cmd, capture_output=True, text=True, env=merged_env, cwd=str(src_dir), check=False
    )
    elapsed = time.time() - started
    if proc.returncode != 0:
        raise RuntimeError(
            f"DiffDock inference failed (exit {proc.returncode}, {elapsed:.1f}s)\n"
            f"cmd: {' '.join(cmd)}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return parse_outputs(out_dir, complex_name=complex_name)


@dataclass(frozen=True)
class DiffDockRecord:
    """Per-pose record the score collector reads from poses.json."""

    pose_id: str
    sdf_path: Path
    receptor_pdb_path: Path
    ligand_index: int
    ligand_name: str
    rank: int
    confidence: float | None


def run_diffdock_lane(
    *,
    target: object,
    out_dir: Path,
    run_dir: Path,
    config: DiffDockConfig | None = None,
    keep_top_k: int = 5,
) -> list[DiffDockRecord]:
    """Run DiffDock-L per ligand using the Lane A receptor frame.

    Mirrors :func:`casp17.dock.gnina_refine.run_gnina_refine_lane` so the
    score collector can pick up flat ``<pose_id>.sdf`` + ``<pose_id>.receptor.pdb``
    pairs from ``runs/<id>/dock/diffdock/``.
    """
    cfg = config or DiffDockConfig()
    out_dir.mkdir(parents=True, exist_ok=True)
    receptor_pdb = _pick_receptor_pdb(run_dir)
    if receptor_pdb is None:
        raise FileNotFoundError(
            "DiffDock-L lane needs a Lane A receptor PDB; none available."
        )
    ligands = getattr(target, "ligands", [])
    refined: list[DiffDockRecord] = []
    for lig in ligands:
        complex_name = f"{getattr(target, 'target_id', 'TGT')}_l{lig.index:03d}"
        per_lig = out_dir / complex_name
        per_lig.mkdir(parents=True, exist_ok=True)
        poses = run_diffdock(
            complex_name=complex_name,
            receptor_pdb=receptor_pdb,
            ligand_smiles=lig.smiles,
            out_dir=per_lig,
            config=cfg,
        )
        for pose in poses[: max(1, keep_top_k)]:
            pose_id = f"diffdock_{lig.index:03d}_r{pose.rank:02d}"
            sdf_dst = out_dir / f"{pose_id}.sdf"
            sdf_dst.write_bytes(pose.sdf_path.read_bytes())
            receptor_dst = out_dir / f"{pose_id}.receptor.pdb"
            receptor_dst.write_text(
                receptor_pdb.read_text(encoding="utf-8"), encoding="utf-8"
            )
            refined.append(
                DiffDockRecord(
                    pose_id=pose_id,
                    sdf_path=sdf_dst,
                    receptor_pdb_path=receptor_dst,
                    ligand_index=lig.index,
                    ligand_name=lig.name,
                    rank=pose.rank,
                    confidence=pose.confidence,
                )
            )
    return refined


def _pick_receptor_pdb(run_dir: Path) -> Path | None:
    """Use Lane A receptor as canonical; fall back to template_align."""
    cofold_dir = run_dir / "dock" / "cofold"
    if cofold_dir.is_dir():
        for receptor in sorted(cofold_dir.rglob("*.receptor.pdb")):
            if receptor.is_file():
                return receptor
    template_dir = run_dir / "dock" / "template_align"
    for receptor in sorted(template_dir.glob("*.receptor.pdb")):
        if receptor.is_file():
            return receptor
    return None


def write_diffdock_manifest(out_path: Path, poses: Iterable[DiffDockRecord]) -> Path:
    """Write the poses.json the score collector reads."""
    import json

    out_path.parent.mkdir(parents=True, exist_ok=True)
    body = {
        "poses": [
            {
                "pose_id": p.pose_id,
                "sdf": p.sdf_path.name,
                "receptor_pdb": p.receptor_pdb_path.name,
                "ligand_index": p.ligand_index,
                "ligand_name": p.ligand_name,
                "rank": p.rank,
                "confidence": p.confidence,
            }
            for p in poses
        ]
    }
    out_path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    return out_path


def stage_outputs(poses: Iterable[DiffDockPose], staging_dir: Path) -> list[Path]:
    """Copy each pose SDF into a flat staging dir keyed by rank."""
    staging_dir.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    for pose in poses:
        dst = staging_dir / f"rank_{pose.rank:02d}.sdf"
        shutil.copy2(pose.sdf_path, dst)
        out.append(dst)
    return out


__all__ = [
    "DiffDockConfig",
    "DiffDockPose",
    "DiffDockRecord",
    "build_inference_cmd",
    "parse_outputs",
    "repo_root",
    "run_diffdock",
    "run_diffdock_lane",
    "stage_outputs",
    "write_diffdock_manifest",
    "write_input_csv",
]
