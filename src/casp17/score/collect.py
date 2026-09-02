"""Stage 4-6 input gathering: walk the run tree, build PoseEntry rows.

The score command consumes whatever lanes have written into the run tree:

- Lane A (cofold): ``runs/<id>/fold/<model>/staged/model_*.cif`` -> per-sample
  receptor + ligand pair via :mod:`casp17.fold.extract`.
- Lane B (template align): ``runs/<id>/dock/template_align/poses.json``.
- Lane C (vina): ``runs/<id>/dock/vina/poses.json`` (when wired).

This module is the only place that knows the on-disk layout per lane; the
ranker / clustering / writer downstream all consume :class:`PoseRecord` rows.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from rdkit import Chem

from casp17.fold.extract import extract_cofolded_pose
from casp17.io.target import Target


@dataclass(frozen=True)
class PoseRecord:
    """One ligand pose available to Stages 4-6, regardless of source lane."""

    pose_id: str
    source: str  # "boltz2" | "boltz2x" | "template_align" | "vina" | ...
    ligand_index: int
    ligand_name: str
    sdf_path: Path
    receptor_pdb_path: Path
    plddt_pocket: float | None = None
    affinity_kd_nm: float | None = None
    aux: dict[str, object] = field(default_factory=dict)


def _read_first_mol(sdf_path: Path) -> Chem.Mol:
    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False)
    for mol in suppl:
        if mol is not None:
            return mol
    raise ValueError(f"could not parse a Mol from {sdf_path}")


def _ligand_centroid_from_sdf(sdf_path: Path) -> tuple[float, float, float] | None:
    if not sdf_path.is_file():
        return None
    try:
        mol = _read_first_mol(sdf_path)
    except (OSError, ValueError):
        return None
    if mol.GetNumConformers() == 0:
        return None
    conf = mol.GetConformer(0)
    cx = cy = cz = 0.0
    n = 0
    for atom in mol.GetAtoms():  # type: ignore[no-untyped-call]
        if atom.GetAtomicNum() == 1:
            continue
        pos = conf.GetAtomPosition(atom.GetIdx())
        cx += pos.x
        cy += pos.y
        cz += pos.z
        n += 1
    if n == 0:
        return None
    return (cx / n, cy / n, cz / n)


def _load_pose_mols(records: list[PoseRecord]) -> dict[str, Chem.Mol]:
    """Materialize Mols on demand; cached by pose_id for downstream callers."""
    out: dict[str, Chem.Mol] = {}
    for rec in records:
        out[rec.pose_id] = _read_first_mol(rec.sdf_path)
    return out


def collect_lane_b(run_dir: Path, *, target: Target) -> list[PoseRecord]:
    poses_json = run_dir / "dock" / "template_align" / "poses.json"
    if not poses_json.is_file():
        return []
    body = json.loads(poses_json.read_text(encoding="utf-8"))
    base = poses_json.parent
    out: list[PoseRecord] = []
    ligand_names = {lig.index: lig.name for lig in target.ligands}
    for entry in body.get("poses", []):
        sdf = base / entry["sdf"]
        receptor = base / entry["receptor_pdb"]
        if not sdf.is_file() or not receptor.is_file():
            continue
        out.append(
            PoseRecord(
                pose_id=entry["pose_id"],
                source="template_align",
                ligand_index=entry["ligand_index"],
                ligand_name=ligand_names.get(entry["ligand_index"], entry["ligand_name"]),
                sdf_path=sdf,
                receptor_pdb_path=receptor,
                aux={
                    "pdb_id": entry.get("pdb_id"),
                    "chain_id": entry.get("chain_id"),
                    "bound_ccd": entry.get("bound_ccd"),
                    "anchor_rmsd": entry.get("anchor_rmsd"),
                    "mcs_n_atoms": entry.get("mcs_n_atoms"),
                },
            )
        )
    return out


def collect_lane_a(run_dir: Path, *, target: Target) -> list[PoseRecord]:
    """Each cofolder writes staged CIFs; split them into per-ligand SDF + receptor."""
    fold_dir = run_dir / "fold"
    if not fold_dir.is_dir():
        return []
    out_root = run_dir / "dock" / "cofold"
    out_root.mkdir(parents=True, exist_ok=True)
    records: list[PoseRecord] = []
    for variant_dir in sorted(fold_dir.iterdir()):
        if not variant_dir.is_dir():
            continue
        staged = variant_dir / "staged"
        if not staged.is_dir():
            continue
        variant = variant_dir.name
        variant_out = out_root / variant
        variant_out.mkdir(parents=True, exist_ok=True)
        for cif in sorted(staged.glob("model_*.cif")):
            try:
                model_idx = int(cif.stem.rsplit("_", 1)[1])
            except (IndexError, ValueError):
                continue
            for lig in target.ligands:
                pose_id = f"{variant}_{lig.index:03d}_m{model_idx}"
                try:
                    pose = extract_cofolded_pose(
                        cif,
                        ligand_index=lig.index,
                        ligand_name=lig.name,
                        ligand_smiles=lig.smiles,
                        out_dir=variant_out,
                        pose_id=pose_id,
                        model_index=model_idx,
                    )
                except (LookupError, ValueError):
                    continue
                from casp17.score.pocket_plddt import compute_pocket_plddt

                pp = compute_pocket_plddt(pose.receptor_pdb_path, pose.sdf_path)
                aux: dict[str, object] = {
                    "source_cif": str(cif),
                    "model_index": model_idx,
                    "pocket_plddt_n_residues": pp.n_residues if pp else 0,
                }
                if pp is not None and pp.residues:
                    aux["pocket_residue_plddt"] = [
                        {"chain": r.chain_id, "resi": r.resi, "plddt": round(r.plddt, 4)}
                        for r in pp.residues
                    ]
                records.append(
                    PoseRecord(
                        pose_id=pose.pose_id,
                        source=variant,
                        ligand_index=lig.index,
                        ligand_name=lig.name,
                        sdf_path=pose.sdf_path,
                        receptor_pdb_path=pose.receptor_pdb_path,
                        plddt_pocket=pp.mean_plddt if pp is not None else None,
                        aux=aux,
                    )
                )
    return records


def collect_lane_c(run_dir: Path, *, target: Target) -> list[PoseRecord]:
    """Lane C (Vina) wiring placeholder. Returns [] until receptor PDBQT prep lands."""
    poses_json = run_dir / "dock" / "vina" / "poses.json"
    if not poses_json.is_file():
        return []
    body = json.loads(poses_json.read_text(encoding="utf-8"))
    base = poses_json.parent
    ligand_names = {lig.index: lig.name for lig in target.ligands}
    out: list[PoseRecord] = []
    for entry in body.get("poses", []):
        sdf = base / entry["sdf"]
        receptor = base / entry["receptor_pdb"]
        if not sdf.is_file() or not receptor.is_file():
            continue
        out.append(
            PoseRecord(
                pose_id=entry["pose_id"],
                source="vina",
                ligand_index=entry["ligand_index"],
                ligand_name=ligand_names.get(entry["ligand_index"], entry["ligand_name"]),
                sdf_path=sdf,
                receptor_pdb_path=receptor,
                affinity_kd_nm=entry.get("kd_nm"),
                aux={"affinity_kcal_mol": entry.get("affinity_kcal_mol")},
            )
        )
    return out


def collect_reactive(run_dir: Path, *, target: Target) -> list[PoseRecord]:
    """Reactive (AutoDock-GPU covalent) poses. Mirrors :func:`collect_lane_c`."""
    poses_json = run_dir / "dock" / "reactive" / "poses.json"
    if not poses_json.is_file():
        return []
    body = json.loads(poses_json.read_text(encoding="utf-8"))
    base = poses_json.parent
    ligand_names = {lig.index: lig.name for lig in target.ligands}
    out: list[PoseRecord] = []
    for entry in body.get("poses", []):
        sdf = base / entry["sdf"]
        receptor = base / entry["receptor_pdb"]
        if not sdf.is_file() or not receptor.is_file():
            continue
        out.append(
            PoseRecord(
                pose_id=entry["pose_id"],
                source="autodock_reactive",
                ligand_index=entry["ligand_index"],
                ligand_name=ligand_names.get(entry["ligand_index"], entry["ligand_name"]),
                sdf_path=sdf,
                receptor_pdb_path=receptor,
                affinity_kd_nm=entry.get("kd_nm"),
                aux={
                    "affinity_kcal_mol": entry.get("affinity_kcal_mol"),
                    "microstate_label": entry.get("microstate_label", "reactive"),
                },
            )
        )
    return out


def collect_diffdock(run_dir: Path, *, target: Target) -> list[PoseRecord]:
    """DiffDock-L poses (ML-based global sampling). Source label `diffdock`."""
    poses_json = run_dir / "dock" / "diffdock" / "poses.json"
    if not poses_json.is_file():
        return []
    body = json.loads(poses_json.read_text(encoding="utf-8"))
    base = poses_json.parent
    ligand_names = {lig.index: lig.name for lig in target.ligands}
    out: list[PoseRecord] = []
    for entry in body.get("poses", []):
        sdf = base / entry["sdf"]
        receptor = base / entry["receptor_pdb"]
        if not sdf.is_file() or not receptor.is_file():
            continue
        out.append(
            PoseRecord(
                pose_id=entry["pose_id"],
                source="diffdock",
                ligand_index=entry["ligand_index"],
                ligand_name=ligand_names.get(entry["ligand_index"], entry["ligand_name"]),
                sdf_path=sdf,
                receptor_pdb_path=receptor,
                aux={
                    "rank": entry.get("rank"),
                    "confidence": entry.get("confidence"),
                },
            )
        )
    return out


def collect_gnina_refine(run_dir: Path, *, target: Target) -> list[PoseRecord]:
    """GNINA flex-residue refined poses (induced-fit). Source label `gnina_flex`."""
    poses_json = run_dir / "dock" / "gnina_refine" / "poses.json"
    if not poses_json.is_file():
        return []
    body = json.loads(poses_json.read_text(encoding="utf-8"))
    base = poses_json.parent
    ligand_names = {lig.index: lig.name for lig in target.ligands}
    out: list[PoseRecord] = []
    for entry in body.get("poses", []):
        sdf = base / entry["sdf"]
        receptor = base / entry["receptor_pdb"]
        if not sdf.is_file() or not receptor.is_file():
            continue
        out.append(
            PoseRecord(
                pose_id=entry["pose_id"],
                source="gnina_flex",
                ligand_index=entry["ligand_index"],
                ligand_name=ligand_names.get(entry["ligand_index"], entry["ligand_name"]),
                sdf_path=sdf,
                receptor_pdb_path=receptor,
                aux={
                    "seed_pose_id": entry.get("seed_pose_id"),
                    "cnn_score": entry.get("cnn_score"),
                    "cnn_affinity": entry.get("cnn_affinity"),
                    "affinity_kcal_mol": entry.get("affinity_kcal_mol"),
                },
            )
        )
    return out


def collect_all(
    run_dir: Path, *, target: Target, align_to_canonical: bool = True
) -> list[PoseRecord]:
    """Collect every available pose. With ``align_to_canonical=True`` (the
    default) every Lane B / Lane C / Lane D pose is rigidly transformed onto
    the Lane A receptor frame so consensus clustering can compare across
    sources.
    """
    lane_a = collect_lane_a(run_dir, target=target)
    lane_b = collect_lane_b(run_dir, target=target)
    lane_c = collect_lane_c(run_dir, target=target)
    reactive = collect_reactive(run_dir, target=target)
    diffdock = collect_diffdock(run_dir, target=target)
    gnina_flex = collect_gnina_refine(run_dir, target=target)
    if not align_to_canonical or not lane_a:
        return lane_a + lane_b + lane_c + reactive + diffdock + gnina_flex

    # Each cofolder emits its receptor in its own absolute frame even when
    # the receptor sequence is identical, so cross-cofolder ligand RMSD without
    # alignment is meaningless and explodes the cluster count. Align every
    # non-first-cofolder pose onto the first cofolder's frame before clustering.
    first_variant = lane_a[0].source
    canonical_a = [r for r in lane_a if r.source == first_variant]
    mover_a = [r for r in lane_a if r.source != first_variant]
    aligned_a = canonical_a + _align_to_canonical(canonical_a, mover_a, run_dir)
    aligned_others = _align_to_canonical(
        canonical_a, lane_b + lane_c + reactive + diffdock + gnina_flex, run_dir
    )
    return aligned_a + aligned_others


def _align_to_canonical(
    canonical: list[PoseRecord], movers: list[PoseRecord], run_dir: Path
) -> list[PoseRecord]:
    """Superpose each mover's receptor onto the canonical frame; transform pose.

    Uses pocket-local CA Kabsch when a canonical pose for the same ligand index
    is available (the canonical ligand centroid anchors the pocket residues),
    falling back to the global longest-common-substring Kabsch otherwise.
    """
    if not canonical or not movers:
        return movers
    from rdkit import Chem

    from casp17.score.superpose import (
        superpose_receptors,
        superpose_receptors_pocket,
        transform_mol,
        transform_pdb_block,
    )

    # Use the first canonical receptor as the reference frame. We only need a
    # single reference; cofold receptor copies should all share the predicted
    # frame.
    canonical_pdb = canonical[0].receptor_pdb_path
    aligned_root = run_dir / "dock" / "_aligned"
    aligned_root.mkdir(parents=True, exist_ok=True)
    out: list[PoseRecord] = []
    cache: dict[tuple[Path, int], object] = {}

    canonical_centroid_by_ligand: dict[int, tuple[float, float, float]] = {}
    for rec in canonical:
        if rec.ligand_index in canonical_centroid_by_ligand:
            continue
        centroid = _ligand_centroid_from_sdf(rec.sdf_path)
        if centroid is not None:
            canonical_centroid_by_ligand[rec.ligand_index] = centroid

    for rec in movers:
        try:
            cache_key = (rec.receptor_pdb_path, rec.ligand_index)
            transform = cache.get(cache_key)
            if transform is None:
                centroid = canonical_centroid_by_ligand.get(rec.ligand_index)
                if centroid is not None:
                    transform = superpose_receptors_pocket(
                        rec.receptor_pdb_path,
                        canonical_pdb,
                        pocket_centroid_dst=centroid,
                    )
                else:
                    transform = superpose_receptors(rec.receptor_pdb_path, canonical_pdb)
                cache[cache_key] = transform
        except (ValueError, FileNotFoundError):
            # Couldn't superpose — keep the pose in its original frame so the
            # per-source consensus still uses it.
            out.append(rec)
            continue

        suppl = Chem.SDMolSupplier(str(rec.sdf_path), removeHs=False)
        mol = next((m for m in suppl if m is not None), None)
        if mol is None:
            out.append(rec)
            continue
        moved = transform_mol(mol, transform)  # type: ignore[arg-type]
        new_sdf = aligned_root / f"{rec.pose_id}.sdf"
        writer = Chem.SDWriter(str(new_sdf))
        try:
            writer.write(moved)
        finally:
            writer.close()

        receptor_text = rec.receptor_pdb_path.read_text(encoding="utf-8")
        new_receptor = aligned_root / f"{rec.pose_id}.receptor.pdb"
        new_receptor.write_text(
            transform_pdb_block(receptor_text, transform),  # type: ignore[arg-type]
            encoding="utf-8",
        )
        out.append(
            PoseRecord(
                pose_id=rec.pose_id,
                source=rec.source,
                ligand_index=rec.ligand_index,
                ligand_name=rec.ligand_name,
                sdf_path=new_sdf,
                receptor_pdb_path=new_receptor,
                plddt_pocket=rec.plddt_pocket,
                affinity_kd_nm=rec.affinity_kd_nm,
                aux={**rec.aux, "aligned_from": str(rec.receptor_pdb_path)},
            )
        )
    return out


__all__ = [
    "PoseRecord",
    "collect_all",
    "collect_diffdock",
    "collect_gnina_refine",
    "collect_lane_a",
    "collect_lane_b",
    "collect_lane_c",
]
