"""AutoDock-GPU wrapper (Lane C, alternative to Vina).

AutoDock-GPU samples on a precomputed grid and is dramatically faster than
Vina for many concurrent dockings on a single GPU. We use it as a parallel
Lane C source: same input (receptor PDBQT + ligand PDBQT + pocket centre +
box edge), different sampling strategy, different scoring function. The
extra diversity strengthens cross-source consensus.

Pipeline pieces this module covers:

1. ``build_grid_cmd`` — assemble the ``autogrid4 -p <gpf>`` argv.
2. ``build_dock_cmd`` — assemble the ``autodock_gpu --lfile <ligand.pdbqt>
   --ffile <receptor.maps.fld> --resnam <out>`` argv.
3. ``run_autodock_gpu`` — end-to-end: write GPF, run autogrid4, run
   autodock_gpu, parse the ``<resnam>.dlg`` for ranked docked poses.

Heavy lifting (CUDA / autogrid grid construction) requires the GPU node
SLURM dispatch. This module never calls torch / CUDA Python.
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
class AutodockGpuConfig:
    """Knobs the wrapper passes through to ``autodock_gpu``."""

    nrun: int = 20  # number of independent docking runs
    nev: int = 2_500_000  # number of energy evaluations per run
    seed: int | None = None
    extra_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReactiveSpec:
    """Reactive (covalent) docking spec for AutoDock-GPU's ``--xrayrec``-style mode.

    AutoDock's reactive docking adds a soft-bonding restraint between a
    receptor reactive atom (typically Cys SG) and the ligand's warhead atom,
    matching the geometry of common covalent bonds (1.8 Å C-S for acrylamide,
    1.4 Å C-O for epoxide, etc.). We pass it via two extra files:

    - a per-ligand ``.rxn`` file marking the warhead atom,
    - a per-receptor ``.rec_rxn`` file marking the reactive atom.

    The ``runtime_flags`` field carries the CLI tail that toggles reactive
    mode in ``autodock_gpu`` (e.g. ``--xrayrec ON --xraychain A --xrayres 123``).
    The wrapper splices these onto the standard dock argv.
    """

    receptor_chain: str
    receptor_resi: int
    receptor_atom: str = "SG"
    ligand_warhead_atom: str | None = None  # SDF atom name when disambiguation needed
    bond_length_a: float = 1.8
    runtime_flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class AutodockGpuPose:
    """One docked pose parsed from a DLG file."""

    run: int
    rank: int  # 1-indexed; lower = lower binding energy
    binding_energy_kcal_mol: float
    cluster_rmsd: float | None = None
    rank_in_cluster: int | None = None


def build_grid_cmd(autogrid_bin: Path, *, gpf_path: Path, log_path: Path) -> list[str]:
    """Compose ``autogrid4 -p <gpf> -l <log>`` argv. Pure."""
    return [str(autogrid_bin), "-p", str(gpf_path), "-l", str(log_path)]


def build_dock_cmd(
    binary: Path,
    *,
    receptor_maps_fld: Path,
    ligand_pdbqt: Path,
    out_basename: Path,
    config: AutodockGpuConfig,
    reactive: ReactiveSpec | None = None,
) -> list[str]:
    """Compose ``autodock_gpu`` argv. Pure.

    With ``reactive`` set, appends the AutoDock-GPU reactive-docking flags so
    the search constrains the ligand warhead into covalent bonding distance
    of the named receptor atom.
    """
    cmd: list[str] = [
        str(binary),
        "--ffile",
        str(receptor_maps_fld),
        "--lfile",
        str(ligand_pdbqt),
        "--resnam",
        str(out_basename),
        "--nrun",
        str(config.nrun),
        "--nev",
        str(config.nev),
    ]
    if config.seed is not None:
        cmd += ["--seed", str(config.seed)]
    if reactive is not None:
        cmd += [
            "--xraylig",
            "ON",
            "--xrayrec",
            "ON",
            "--xraychain",
            reactive.receptor_chain,
            "--xrayres",
            str(reactive.receptor_resi),
            "--xrayatom",
            reactive.receptor_atom,
            "--xraybond",
            f"{reactive.bond_length_a:.2f}",
        ]
        if reactive.ligand_warhead_atom is not None:
            cmd += ["--xrayligatom", reactive.ligand_warhead_atom]
        cmd += list(reactive.runtime_flags)
    cmd += list(config.extra_args)
    return cmd


def write_gpf(
    *,
    receptor_pdbqt: Path,
    out_gpf: Path,
    center: Sequence[float],
    npts: tuple[int, int, int] = (60, 60, 60),
    spacing: float = 0.375,
    ligand_atom_types: tuple[str, ...] = ("HD", "C", "A", "N", "OA", "SA", "P", "F", "Cl"),
) -> Path:
    """Emit a minimal AutoGrid parameter file (GPF) for the receptor + box."""
    if len(center) != 3:
        raise ValueError("center must be length-3")
    out_gpf.parent.mkdir(parents=True, exist_ok=True)
    rec = receptor_pdbqt.resolve()
    receptor_stem = rec.stem
    lines = [
        f"npts {npts[0]} {npts[1]} {npts[2]}",
        f"gridfld {receptor_stem}.maps.fld",
        f"spacing {spacing:g}",
        "receptor_types A C HD N NA OA SA",
        f"ligand_types {' '.join(ligand_atom_types)}",
        f"receptor {rec}",
        f"gridcenter {center[0]:.4f} {center[1]:.4f} {center[2]:.4f}",
        "smooth 0.5",
    ]
    for atype in ligand_atom_types:
        lines.append(f"map {receptor_stem}.{atype}.map")
    lines.append(f"elecmap {receptor_stem}.e.map")
    lines.append(f"dsolvmap {receptor_stem}.d.map")
    lines.append("dielectric -0.1465")
    out_gpf.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_gpf


def reactive_spec_from_covalent(covalent: object) -> ReactiveSpec:
    """Build a :class:`ReactiveSpec` from a :class:`casp17.io.target.CovalentLink`.

    Bond length defaults: acrylamide / Michael acceptor C-S = 1.8 Å, epoxide
    C-O = 1.43 Å, boronate B-O = 1.47 Å, aldehyde C-O = 1.43 Å. Other warhead
    classes use the default 1.8 Å (typical thiol bond) which is a safe ceiling
    for the ranker.
    """
    if not all(hasattr(covalent, a) for a in ("chain_id", "resi", "residue_name")):
        raise TypeError(f"reactive_spec_from_covalent expects CovalentLink, got {type(covalent)!r}")
    chain = str(covalent.chain_id)  # type: ignore[attr-defined]
    resi = int(covalent.resi)  # type: ignore[attr-defined]
    receptor_atom = str(getattr(covalent, "receptor_atom", "SG") or "SG")
    ligand_atom = getattr(covalent, "ligand_atom", None)
    warhead = getattr(covalent, "warhead_class", None)
    bond_length = _bond_length_for_warhead(warhead)
    return ReactiveSpec(
        receptor_chain=chain,
        receptor_resi=resi,
        receptor_atom=receptor_atom,
        ligand_warhead_atom=ligand_atom,
        bond_length_a=bond_length,
    )


_WARHEAD_BOND_LENGTH_A: dict[str, float] = {
    "acrylamide": 1.8,
    "michael": 1.8,
    "vinyl_sulfone": 1.8,
    "chloroacetamide": 1.8,
    "epoxide": 1.43,
    "aziridine": 1.5,
    "aldehyde": 1.43,
    "ketone": 1.43,
    "boronate": 1.47,
    "boronic_acid": 1.47,
    "nitrile": 1.6,
}


def _bond_length_for_warhead(warhead: str | None) -> float:
    if warhead is None:
        return 1.8
    return _WARHEAD_BOND_LENGTH_A.get(warhead.lower(), 1.8)


_RUN_RE = re.compile(r"DOCKED:\s+MODEL\s+(\d+)")
_BENERGY_RE = re.compile(
    r"^DOCKED:\s+USER\s+Estimated Free Energy of Binding\s+=\s+(-?\d+\.\d+)",
    re.MULTILINE,
)
_RANK_RE = re.compile(
    r"^\s*(\d+)\s+\d+\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)?", re.MULTILINE
)


def extract_dlg_mode_pdbqt(dlg_path: Path, mode_run: int) -> str:
    """Extract a single DOCKED MODEL block from a DLG file as a clean PDBQT string.

    AutoDock-GPU's DLG prefixes every coordinate line with ``DOCKED: ``. We
    strip the prefix and emit PDBQT that ``pdbqt_to_sdf`` can consume.
    """
    if not dlg_path.is_file():
        raise FileNotFoundError(f"DLG missing: {dlg_path}")
    text = dlg_path.read_text(encoding="utf-8", errors="replace")
    selected: list[str] = []
    in_mode = False
    for raw in text.splitlines():
        if raw.startswith("DOCKED: "):
            line = raw[len("DOCKED: ") :]
        else:
            continue
        if line.startswith("MODEL"):
            try:
                n = int(line.split()[1])
            except (IndexError, ValueError):
                in_mode = False
                continue
            in_mode = n == mode_run
            if in_mode:
                selected.append(line)
            continue
        if line.startswith("ENDMDL") and in_mode:
            selected.append(line)
            break
        if in_mode:
            selected.append(line)
    if not selected:
        raise ValueError(f"mode {mode_run} not present in {dlg_path}")
    return "\n".join(selected) + "\n"


def parse_dlg(dlg_path: Path) -> list[AutodockGpuPose]:
    """Parse the DLG: ranked clusters at the bottom + per-run binding energies."""
    if not dlg_path.is_file():
        raise FileNotFoundError(f"AutoDock-GPU DLG missing: {dlg_path}")
    text = dlg_path.read_text(encoding="utf-8", errors="replace")

    # First-pass: all DOCKED MODELs and their binding energies, in run order.
    runs: list[float] = []
    for m in _BENERGY_RE.finditer(text):
        runs.append(float(m.group(1)))

    out: list[AutodockGpuPose] = []
    for i, energy in enumerate(runs, start=1):
        out.append(
            AutodockGpuPose(
                run=i,
                rank=i,  # default rank == run order; refined below
                binding_energy_kcal_mol=energy,
            )
        )

    # Second-pass: cluster table near the end re-ranks runs by best energy.
    # Format roughly: <rank> <subrank> <energy> <cluster_rmsd> <ref_rmsd> ...
    cluster_table_start = text.rfind("Number of conformations")
    if cluster_table_start != -1:
        tail = text[cluster_table_start:]
        ranked: list[tuple[int, int, float | None]] = []
        for line in tail.splitlines():
            stripped = line.strip()
            if not stripped or not stripped[0].isdigit():
                continue
            cols = stripped.split()
            if len(cols) < 3:
                continue
            try:
                rank = int(cols[0])
                run_id = int(cols[1])
                rmsd = float(cols[2]) if len(cols) >= 3 else None
                ranked.append((run_id, rank, rmsd))
            except ValueError:
                continue
        if ranked:
            # Reapply ranks based on the cluster table.
            energy_by_run = {p.run: p.binding_energy_kcal_mol for p in out}
            out = []
            for r_run, r_rank, r_rmsd in ranked:
                r_energy = energy_by_run.get(r_run)
                if r_energy is None:
                    continue
                out.append(
                    AutodockGpuPose(
                        run=r_run,
                        rank=r_rank,
                        binding_energy_kcal_mol=r_energy,
                        cluster_rmsd=r_rmsd,
                    )
                )
    out.sort(key=lambda p: p.rank)
    return out


def run_autodock_gpu(
    *,
    receptor_pdbqt: Path,
    ligand_pdbqt: Path,
    center: Sequence[float],
    out_basename: Path,
    config: AutodockGpuConfig | None = None,
    binary_path: Path | None = None,
    autogrid_bin: Path | None = None,
    box_npts: tuple[int, int, int] = (60, 60, 60),
    spacing: float = 0.375,
    reactive: ReactiveSpec | None = None,
) -> list[AutodockGpuPose]:
    """End-to-end: write GPF -> autogrid4 -> autodock_gpu -> parse DLG."""
    cfg = config or AutodockGpuConfig()
    binary = binary_path or find_bin("autodock_gpu").path
    autogrid_bin = autogrid_bin or find_bin("autogrid4").path

    out_basename.parent.mkdir(parents=True, exist_ok=True)
    work_dir = out_basename.parent
    gpf = write_gpf(
        receptor_pdbqt=receptor_pdbqt,
        out_gpf=work_dir / f"{receptor_pdbqt.stem}.gpf",
        center=center,
        npts=box_npts,
        spacing=spacing,
    )
    glog = work_dir / f"{receptor_pdbqt.stem}.glg"
    grid_cmd = build_grid_cmd(autogrid_bin, gpf_path=gpf, log_path=glog)

    started = time.time()
    proc = subprocess.run(grid_cmd, capture_output=True, text=True, cwd=work_dir, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"autogrid4 failed (exit {proc.returncode})\n"
            f"cmd: {' '.join(grid_cmd)}\nstderr:\n{proc.stderr}"
        )

    receptor_fld = work_dir / f"{receptor_pdbqt.stem}.maps.fld"
    if not receptor_fld.is_file():
        raise FileNotFoundError(
            f"autogrid4 did not write {receptor_fld} — check {glog}"
        )

    dock_cmd = build_dock_cmd(
        binary,
        receptor_maps_fld=receptor_fld,
        ligand_pdbqt=ligand_pdbqt,
        out_basename=out_basename,
        config=cfg,
        reactive=reactive,
    )
    proc = subprocess.run(dock_cmd, capture_output=True, text=True, cwd=work_dir, check=False)
    elapsed = time.time() - started
    if proc.returncode != 0:
        raise RuntimeError(
            f"autodock_gpu failed (exit {proc.returncode}, {elapsed:.1f}s)\n"
            f"cmd: {' '.join(dock_cmd)}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )

    dlg = out_basename.with_suffix(".dlg")
    return parse_dlg(dlg)


__all__ = [
    "AutodockGpuConfig",
    "AutodockGpuPose",
    "ReactiveSpec",
    "build_dock_cmd",
    "build_grid_cmd",
    "extract_dlg_mode_pdbqt",
    "parse_dlg",
    "reactive_spec_from_covalent",
    "run_autodock_gpu",
    "write_gpf",
]
