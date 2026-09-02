"""GNINA rescoring of docked poses.

GNINA wraps AutoDock Vina + a CNN scorer. We use its ``--score_only`` mode to
take an existing pose (Vina output, Lane B alignment, etc.) and emit a CNN
``CNNscore`` (binding probability, [0, 1]) plus ``CNNaffinity`` (-log Kd) and
the classical Vina energy. These signals feed into ``ranker.RankerWeights``
where ``ranker_score`` was previously a 0.5 placeholder.
"""

from __future__ import annotations

import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from casp17.runtime.env import find_bin


@dataclass(frozen=True)
class GninaScore:
    """One GNINA --score_only readout."""

    pose_id: str
    affinity_kcal_mol: float | None  # classical Vina energy
    cnn_score: float | None  # CNN pose-quality probability, [0, 1]
    cnn_affinity: float | None  # CNN -log Kd
    cnn_variance: float | None
    raw_stdout: str = ""


_RE_AFFINITY = re.compile(r"^Affinity:\s+(-?\d+\.?\d*)\s+", re.MULTILINE)
_RE_CNN_SCORE = re.compile(r"^CNNscore:\s+(\d+\.?\d*)", re.MULTILINE)
_RE_CNN_AFFINITY = re.compile(r"^CNNaffinity:\s+(\d+\.?\d*)", re.MULTILINE)
_RE_CNN_VARIANCE = re.compile(r"^CNNvariance:\s+(\d+\.?\d*)", re.MULTILINE)


def parse_score_only(stdout: str, *, pose_id: str = "") -> GninaScore:
    """Parse the ``Affinity:`` / ``CNNscore:`` / ``CNNaffinity:`` lines."""
    aff = _match_float(_RE_AFFINITY, stdout)
    cnn = _match_float(_RE_CNN_SCORE, stdout)
    cnn_aff = _match_float(_RE_CNN_AFFINITY, stdout)
    cnn_var = _match_float(_RE_CNN_VARIANCE, stdout)
    return GninaScore(
        pose_id=pose_id,
        affinity_kcal_mol=aff,
        cnn_score=cnn,
        cnn_affinity=cnn_aff,
        cnn_variance=cnn_var,
        raw_stdout=stdout,
    )


def _match_float(pattern: re.Pattern[str], text: str) -> float | None:
    m = pattern.search(text)
    if m is None:
        return None
    try:
        return float(m.group(1))
    except (TypeError, ValueError):
        return None


def build_score_only_cmd(
    binary: Path,
    *,
    receptor_pdb: Path,
    ligand_path: Path,
    cnn: str | None = None,
    cpu: bool = False,
) -> list[str]:
    """Compose ``gnina --score_only`` argv. Pure.

    Pass ``cnn=None`` (default) to use gnina v1.3's built-in ensemble — the
    literal ``--cnn default`` flag was removed in v1.3 and now errors with
    ``Invalid model name``. Pass ``cpu=True`` to run without CUDA (master node):
    this gnina build uses ``--no_gpu`` to disable the GPU and ``--cpu`` takes a
    thread count, so we pin a single thread to keep parallel sweeps within a core
    budget (bare ``--cpu`` errors: "required argument for option '--cpu'").
    """
    cmd = [
        str(binary),
        "--score_only",
        "--receptor",
        str(receptor_pdb),
        "--ligand",
        str(ligand_path),
    ]
    if cnn:
        cmd += ["--cnn", cnn]
    if cpu:
        cmd += ["--no_gpu", "--cpu", "1"]
    return cmd


def score_pose(
    *,
    receptor_pdb: Path,
    ligand_path: Path,
    pose_id: str = "",
    cnn: str | None = None,
    cpu: bool = False,
    binary_path: Path | None = None,
    timeout: float | None = 120.0,
) -> GninaScore:
    """Run ``gnina --score_only`` and return parsed scores.

    ``ligand_path`` may be SDF, MOL2, or PDBQT; GNINA detects from the
    extension. ``cnn=None`` uses GNINA's built-in ensemble (recommended);
    set ``cpu=True`` when scoring on the master node without CUDA.
    """
    binary = binary_path or find_bin("gnina").path
    cmd = build_score_only_cmd(
        binary, receptor_pdb=receptor_pdb, ligand_path=ligand_path, cnn=cnn, cpu=cpu
    )
    started = time.time()
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    elapsed = time.time() - started
    if proc.returncode != 0:
        raise RuntimeError(
            f"gnina --score_only failed (exit {proc.returncode}, {elapsed:.1f}s)\n"
            f"cmd: {' '.join(cmd)}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return parse_score_only(proc.stdout, pose_id=pose_id)


def build_minimize_cmd(
    binary: Path,
    *,
    receptor_pdb: Path,
    ligand_path: Path,
    out_sdf: Path,
    cpu: bool = False,
) -> list[str]:
    """Compose ``gnina --minimize`` argv for a rigid-receptor local declash. Pure.

    ``--cnn_scoring none`` keeps this a pure force-field minimization: the CNN
    would re-rank the pose, and here we only want the clash pushed out without
    the pose being re-optimised against a different objective.
    """
    cmd = [
        str(binary),
        "--minimize",
        "--cnn_scoring",
        "none",
        "--receptor",
        str(receptor_pdb),
        "--ligand",
        str(ligand_path),
        "--out",
        str(out_sdf),
    ]
    if cpu:
        cmd += ["--no_gpu", "--cpu", "1"]
    return cmd


def minimize_pose(
    *,
    receptor_pdb: Path,
    ligand_path: Path,
    out_sdf: Path,
    cpu: bool = True,
    binary_path: Path | None = None,
    timeout: float | None = 300.0,
) -> Path:
    """Locally minimize one ligand in a rigid receptor; returns the written SDF."""
    binary = binary_path or find_bin("gnina").path
    cmd = build_minimize_cmd(
        binary, receptor_pdb=receptor_pdb, ligand_path=ligand_path, out_sdf=out_sdf, cpu=cpu
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout)
    if proc.returncode != 0 or not out_sdf.is_file():
        raise RuntimeError(
            f"gnina --minimize failed (exit {proc.returncode})\n"
            f"cmd: {' '.join(cmd)}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return out_sdf


__all__ = [
    "GninaScore",
    "build_minimize_cmd",
    "build_score_only_cmd",
    "minimize_pose",
    "parse_score_only",
    "score_pose",
]
