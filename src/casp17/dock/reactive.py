"""Reactive (covalent) docking orchestrator.

Wires the Round 3.5 building blocks (``CovalentLink``, ``ReactiveSpec``,
``run_autodock_gpu(reactive=...)``) into a Lane-C-shaped pipeline so any
ligand with a non-empty ``target.ligand.covalent`` field gets reactive
docking automatically.

Outputs land under ``runs/<id>/dock/reactive/`` with the same SDF + receptor
PDB convention as Vina, so :func:`casp17.score.collect.collect_lane_c` picks
them up via the standard ``poses.json`` reader after we copy them across or
wire a sibling collector.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from casp17.dock.autodock_gpu import (
    AutodockGpuConfig,
    extract_dlg_mode_pdbqt,
    reactive_spec_from_covalent,
    run_autodock_gpu,
)
from casp17.dock.lane_c import VinaPoseRecord, _box_edge_for_ligand, _pick_receptor_pdb
from casp17.dock.pdbqt import ligand_to_pdbqt, pdbqt_to_sdf, receptor_to_pdbqt
from casp17.dock.pocket import Pocket
from casp17.dock.vina import affinity_to_kd_nm
from casp17.io.target import Target


def run_reactive_dock(
    *,
    target: Target,
    pockets: list[Pocket],
    out_dir: Path,
    run_dir: Path,
    nrun: int = 20,
    nev: int = 2_500_000,
    seed: int | None = 0xC457,
    keep_top_modes: int = 3,
) -> list[VinaPoseRecord]:
    """Run AutoDock-GPU reactive docking for every ligand with a covalent link.

    Returns one :class:`VinaPoseRecord` per kept mode so the existing Lane C
    collector + ranker treat reactive poses uniformly with Vina's output.
    """
    if not pockets:
        return []
    covalent_ligands = [lig for lig in target.ligands if lig.covalent is not None]
    if not covalent_ligands:
        return []

    out_dir.mkdir(parents=True, exist_ok=True)

    receptor_pdb = _pick_receptor_pdb(run_dir)
    if receptor_pdb is None:
        raise FileNotFoundError(
            "Reactive Lane needs a receptor PDB; neither Lane A nor Lane B produced one."
        )
    receptor_pdbqt = out_dir / "receptor.pdbqt"
    receptor_to_pdbqt(receptor_pdb, receptor_pdbqt)

    input_dir = run_dir / "input"
    poses: list[VinaPoseRecord] = []
    for pkt_idx, pocket in enumerate(pockets):
        for lig in covalent_ligands:
            assert lig.covalent is not None  # narrowed above
            base_sdf = input_dir / f"ligand_{lig.index:03d}.sdf"
            if not base_sdf.is_file():
                continue
            ligand_pdbqt = out_dir / f"ligand_{lig.index:03d}.pdbqt"
            try:
                ligand_to_pdbqt(base_sdf, ligand_pdbqt)
            except RuntimeError as exc:
                raise RuntimeError(
                    f"reactive ligand PDBQT prep failed for ligand {lig.index} "
                    f"({lig.name}): {exc}"
                ) from exc

            edge = _box_edge_for_ligand(base_sdf)
            tag = f"reactive_p{pkt_idx:02d}_{lig.index:03d}"
            out_basename = out_dir / tag
            try:
                docked = run_autodock_gpu(
                    receptor_pdbqt=receptor_pdbqt,
                    ligand_pdbqt=ligand_pdbqt,
                    center=pocket.center,
                    out_basename=out_basename,
                    config=AutodockGpuConfig(nrun=nrun, nev=nev, seed=seed),
                    box_npts=(int(edge / 0.375),) * 3,
                    spacing=0.375,
                    reactive=reactive_spec_from_covalent(lig.covalent),
                )
            except (FileNotFoundError, RuntimeError):
                # AutoDock-GPU/autogrid4 not installed → skip this lane silently.
                continue

            dlg_path = out_basename.with_suffix(".dlg")
            for ad_pose in docked[: max(1, keep_top_modes)]:
                pose_id = f"{tag}_r{ad_pose.run:02d}"
                sdf_path = out_dir / f"{pose_id}.sdf"
                tmp_pdbqt = out_dir / f"{pose_id}.pdbqt"
                try:
                    tmp_pdbqt.write_text(
                        extract_dlg_mode_pdbqt(dlg_path, ad_pose.run),
                        encoding="utf-8",
                    )
                    pdbqt_to_sdf(tmp_pdbqt, sdf_path, mode_index=1)
                except (RuntimeError, ValueError):
                    continue
                receptor_copy = out_dir / f"{pose_id}.receptor.pdb"
                receptor_copy.write_text(
                    receptor_pdb.read_text(encoding="utf-8"), encoding="utf-8"
                )
                poses.append(
                    VinaPoseRecord(
                        pose_id=pose_id,
                        sdf_path=sdf_path,
                        receptor_pdb_path=receptor_copy,
                        ligand_index=lig.index,
                        ligand_name=lig.name,
                        pocket_rank=pkt_idx,
                        affinity_kcal_mol=ad_pose.binding_energy_kcal_mol,
                        kd_nm=affinity_to_kd_nm(ad_pose.binding_energy_kcal_mol),
                        mode=ad_pose.run,
                        microstate_label="reactive",
                    )
                )
    return poses


def write_reactive_manifest(out_path: Path, poses: Iterable[VinaPoseRecord]) -> Path:
    """Mirror Lane C's poses.json schema so collect_lane_c is reusable."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    body = {
        "poses": [
            {
                "pose_id": p.pose_id,
                "sdf": p.sdf_path.name,
                "receptor_pdb": p.receptor_pdb_path.name,
                "ligand_index": p.ligand_index,
                "ligand_name": p.ligand_name,
                "pocket_rank": p.pocket_rank,
                "mode": p.mode,
                "affinity_kcal_mol": round(p.affinity_kcal_mol, 4),
                "kd_nm": round(p.kd_nm, 4),
                "microstate_label": p.microstate_label,
            }
            for p in poses
        ]
    }
    out_path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    return out_path


__all__ = ["run_reactive_dock", "write_reactive_manifest"]
