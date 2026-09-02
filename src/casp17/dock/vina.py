"""AutoDock Vina docking wrapper (Stage 3d, Lane C).

Operates per pocket: receptor PDBQT + ligand PDBQT + box (centre/size) + seed.
Vina writes its results as one PDBQT containing N modes; we parse those into
:class:`VinaPose` rows. Receptor/ligand prep (PDB -> PDBQT) lives separately;
this module assumes the caller has already produced PDBQTs.
"""

from __future__ import annotations

import re
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from casp17.runtime.env import find_bin


@dataclass(frozen=True)
class VinaConfig:
    """Subset of vina knobs we expose. Defaults match `configs/pipeline/balanced.yaml`."""

    exhaustiveness: int = 32
    num_modes: int = 9
    energy_range: float = 3.0
    seed: int | None = None
    extra_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class VinaPose:
    """One pose from a Vina run, parsed from the output PDBQT."""

    mode: int
    affinity_kcal_mol: float
    rmsd_lb: float | None
    rmsd_ub: float | None


def build_vina_cmd(
    binary: Path,
    *,
    receptor_pdbqt: Path,
    ligand_pdbqt: Path,
    out_pdbqt: Path,
    center: Sequence[float],
    size: Sequence[float],
    config: VinaConfig,
) -> list[str]:
    """Compose ``vina`` argv. Pure function — no side effects."""
    if len(center) != 3 or len(size) != 3:
        raise ValueError("center and size must be length-3 sequences")
    cmd: list[str] = [
        str(binary),
        "--receptor",
        str(receptor_pdbqt),
        "--ligand",
        str(ligand_pdbqt),
        "--out",
        str(out_pdbqt),
        "--center_x",
        f"{center[0]:.4f}",
        "--center_y",
        f"{center[1]:.4f}",
        "--center_z",
        f"{center[2]:.4f}",
        "--size_x",
        f"{size[0]:.4f}",
        "--size_y",
        f"{size[1]:.4f}",
        "--size_z",
        f"{size[2]:.4f}",
        "--exhaustiveness",
        str(config.exhaustiveness),
        "--num_modes",
        str(config.num_modes),
        "--energy_range",
        f"{config.energy_range:g}",
    ]
    if config.seed is not None:
        cmd += ["--seed", str(config.seed)]
    cmd += list(config.extra_args)
    return cmd


_RESULT_LINE_RE = re.compile(
    r"^REMARK\s+VINA\s+RESULT:\s+(?P<aff>-?\d+\.\d+)"
    r"(?:\s+(?P<lb>-?\d+\.\d+))?"
    r"(?:\s+(?P<ub>-?\d+\.\d+))?",
)


def parse_vina_pdbqt(out_pdbqt: Path) -> list[VinaPose]:
    """Parse a Vina output PDBQT (multi-MODEL) into :class:`VinaPose` rows."""
    if not out_pdbqt.is_file():
        raise FileNotFoundError(f"Vina output missing: {out_pdbqt}")
    poses: list[VinaPose] = []
    current_mode: int | None = None
    current_result: tuple[float, float | None, float | None] | None = None
    for raw in out_pdbqt.read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        if line.startswith("MODEL"):
            try:
                current_mode = int(line.split()[1])
            except (IndexError, ValueError):
                current_mode = None
            current_result = None
            continue
        if line.startswith("REMARK VINA RESULT") and current_mode is not None:
            m = _RESULT_LINE_RE.search(line)
            if m:
                aff = float(m.group("aff"))
                lb = float(m.group("lb")) if m.group("lb") else None
                ub = float(m.group("ub")) if m.group("ub") else None
                current_result = (aff, lb, ub)
            continue
        if line.startswith("ENDMDL") and current_mode is not None and current_result is not None:
            aff, lb, ub = current_result
            poses.append(VinaPose(mode=current_mode, affinity_kcal_mol=aff, rmsd_lb=lb, rmsd_ub=ub))
            current_mode = None
            current_result = None
    poses.sort(key=lambda p: p.mode)
    return poses


def affinity_to_kd_nm(affinity_kcal_mol: float, temperature_k: float = 298.15) -> float:
    """Convert Vina ΔG (kcal/mol) into a Kd estimate in nM using ΔG = RT ln(Kd).

    R = 1.987204e-3 kcal/(mol·K). The result is the empirical ranking-friendly
    Kd; absolute calibration against Kd-labelled benchmarks happens later in
    Stage 7 (affinity ensemble).
    """
    R = 1.987204e-3
    kd_M = pow(10.0, affinity_kcal_mol / (R * temperature_k * 2.302585))
    return kd_M * 1e9


def run_vina(
    *,
    receptor_pdbqt: Path,
    ligand_pdbqt: Path,
    out_pdbqt: Path,
    center: Sequence[float],
    size: Sequence[float],
    config: VinaConfig = VinaConfig(),
    binary_path: Path | None = None,
    cwd: Path | None = None,
) -> list[VinaPose]:
    """Run Vina once (single seed, single pocket). Returns parsed poses."""
    binp = binary_path or find_bin("vina").path
    out_pdbqt.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_vina_cmd(
        binp,
        receptor_pdbqt=receptor_pdbqt,
        ligand_pdbqt=ligand_pdbqt,
        out_pdbqt=out_pdbqt,
        center=center,
        size=size,
        config=config,
    )
    started = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd, check=False)
    elapsed = time.time() - started
    if proc.returncode != 0:
        raise RuntimeError(
            f"vina failed (exit {proc.returncode}, {elapsed:.1f}s)\n"
            f"cmd: {' '.join(cmd)}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return parse_vina_pdbqt(out_pdbqt)
