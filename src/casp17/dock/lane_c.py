"""Lane C orchestration: pocket x ligand -> Vina docking poses.

Inputs come from the Lane B + cofold + manual sources via ``dock.pocket``. For
every pocket, every target ligand, we:

1. Pick a receptor PDB (Lane A's predicted receptor when available, else the
   Lane B template's receptor).
2. Convert receptor + ligand to PDBQT via :mod:`casp17.dock.pdbqt`.
3. Run :func:`casp17.dock.vina.run_vina` with the pocket centre as the box centre.
4. Convert the top mode back to SDF, copy the receptor PDB next to it.

Outputs land under ``runs/<id>/dock/vina/`` with the same naming convention as
Lane B so the score collector picks them up automatically.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from casp17.dock.microstate import LigandMicrostate, enumerate_ligand_states
from casp17.dock.pdbqt import ligand_to_pdbqt, pdbqt_to_sdf, receptor_to_pdbqt
from casp17.dock.pocket import Pocket
from casp17.dock.vina import VinaConfig, affinity_to_kd_nm, run_vina
from casp17.io.target import Target


@dataclass(frozen=True)
class VinaPoseRecord:
    pose_id: str
    sdf_path: Path
    receptor_pdb_path: Path
    ligand_index: int
    ligand_name: str
    pocket_rank: int
    affinity_kcal_mol: float
    kd_nm: float
    mode: int
    microstate_label: str = "original"


def _box_edge_for_ligand(
    ligand_sdf: Path,
    *,
    buffer_a: float = 6.0,
    min_edge: float = 16.0,
    max_edge: float = 32.0,
) -> float:
    """Pick a Vina box edge from the ligand's heavy-atom span + buffer.

    Heuristic: edge = max heavy-atom-span axis + 2 * buffer (3 A on each side
    plus a margin), clamped to [min_edge, max_edge]. Fully analytical — no
    learning involved.
    """
    from rdkit import Chem

    suppl = Chem.SDMolSupplier(str(ligand_sdf), removeHs=False)
    mol = next((m for m in suppl if m is not None), None)
    if mol is None or mol.GetNumConformers() == 0:
        return max(min_edge, min(max_edge, 22.0))
    conf = mol.GetConformer(0)
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    for idx in range(mol.GetNumAtoms()):
        atom = mol.GetAtomWithIdx(idx)
        if atom.GetAtomicNum() == 1:
            continue
        pos = conf.GetAtomPosition(idx)
        xs.append(pos.x)
        ys.append(pos.y)
        zs.append(pos.z)
    if not xs:
        return max(min_edge, min(max_edge, 22.0))
    span = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))
    return max(min_edge, min(max_edge, span + 2 * buffer_a))


def _pick_receptor_pdb(run_dir: Path) -> Path | None:
    """Use Lane A receptor as canonical; fall back to first Lane B receptor."""
    fold_dir = run_dir / "dock" / "cofold"
    if fold_dir.is_dir():
        for receptor in sorted(fold_dir.rglob("*.receptor.pdb")):
            if receptor.is_file():
                return receptor
    template_dir = run_dir / "dock" / "template_align"
    for receptor in sorted(template_dir.glob("*.receptor.pdb")):
        if receptor.is_file():
            return receptor
    return None


def run_lane_c(
    *,
    target: Target,
    pockets: list[Pocket],
    template_poses: Sequence[object],
    out_dir: Path,
    run_dir: Path | None = None,
    box_size: float | None = None,
    exhaustiveness: int = 32,
    num_modes: int = 9,
    seed: int | None = 0xC457,
    keep_top_modes: int = 3,
    enumerate_microstates: bool = False,
    max_microstates: int = 3,
    ph: float = 7.4,
) -> list[VinaPoseRecord]:
    """Run Vina for every (pocket, ligand) pair. Returns one record per top mode.

    With ``enumerate_microstates=True`` we generate up to ``max_microstates``
    plausible chemical states per ligand (protomers + tautomers around ``ph``)
    and dock each one. Pose ids are tagged with the state label so the ranker
    can pick the best across states.
    """
    if not pockets:
        return []

    out_dir.mkdir(parents=True, exist_ok=True)

    # Receptor PDB: prefer Lane A; otherwise the first template_pose receptor.
    receptor_pdb: Path | None = None
    if run_dir is not None:
        receptor_pdb = _pick_receptor_pdb(run_dir)
    if receptor_pdb is None and template_poses:
        first = template_poses[0]
        receptor_pdb = getattr(first, "receptor_pdb_path", None)
    if receptor_pdb is None:
        raise FileNotFoundError(
            "Lane C needs a receptor PDB; neither Lane A nor Lane B produced one."
        )

    receptor_pdbqt = out_dir / "receptor.pdbqt"
    receptor_to_pdbqt(receptor_pdb, receptor_pdbqt)

    # Ligand SDF source: prefer the parsed input/<lig>.sdf; embed already done.
    if run_dir is None:
        raise FileNotFoundError("Lane C needs run_dir to locate input ligand SDFs.")
    input_dir = run_dir / "input"

    poses: list[VinaPoseRecord] = []
    for pkt_idx, pocket in enumerate(pockets):
        for lig in target.ligands:
            base_sdf = input_dir / f"ligand_{lig.index:03d}.sdf"
            if not base_sdf.is_file():
                continue

            states = (
                enumerate_ligand_states(lig.smiles, ph=ph, max_states=max_microstates)
                if enumerate_microstates
                else [LigandMicrostate(lig.smiles, "original", "original")]
            )

            for state_idx, state in enumerate(states):
                state_tag = "" if state.label == "original" else f"_{state.label}"
                ligand_sdf = (
                    base_sdf
                    if state.label == "original"
                    else _embed_microstate_sdf(
                        state.smiles,
                        out_dir / f"ligand_{lig.index:03d}{state_tag}.sdf",
                    )
                )
                if ligand_sdf is None or not ligand_sdf.is_file():
                    continue

                ligand_pdbqt = out_dir / f"ligand_{lig.index:03d}{state_tag}.pdbqt"
                try:
                    ligand_to_pdbqt(ligand_sdf, ligand_pdbqt)
                except RuntimeError as exc:
                    if state_idx == 0:
                        raise RuntimeError(
                            f"ligand PDBQT conversion failed for ligand {lig.index} "
                            f"({lig.name}): {exc}"
                        ) from exc
                    continue

                edge = box_size if box_size is not None else _box_edge_for_ligand(ligand_sdf)
                tag = f"vina_p{pkt_idx:02d}_{lig.index:03d}{state_tag}"
                out_pdbqt = out_dir / f"{tag}.pdbqt"
                try:
                    vina_modes = run_vina(
                        receptor_pdbqt=receptor_pdbqt,
                        ligand_pdbqt=ligand_pdbqt,
                        out_pdbqt=out_pdbqt,
                        center=pocket.center,
                        size=(edge, edge, edge),
                        config=VinaConfig(
                            exhaustiveness=exhaustiveness,
                            num_modes=num_modes,
                            seed=seed,
                        ),
                    )
                except RuntimeError as exc:
                    if state_idx == 0:
                        raise RuntimeError(
                            f"vina failed at pocket {pkt_idx}: {exc}"
                        ) from exc
                    continue

                for mode in vina_modes[: max(1, keep_top_modes)]:
                    pose_id = f"{tag}_m{mode.mode}"
                    sdf_path = out_dir / f"{pose_id}.sdf"
                    try:
                        pdbqt_to_sdf(out_pdbqt, sdf_path, mode_index=mode.mode)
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
                            affinity_kcal_mol=mode.affinity_kcal_mol,
                            kd_nm=affinity_to_kd_nm(mode.affinity_kcal_mol),
                            mode=mode.mode,
                            microstate_label=state.label,
                        )
                    )
    return poses


def _embed_microstate_sdf(smiles: str, out_path: Path) -> Path | None:
    """Embed a microstate SMILES with ETKDGv3 + MMFF and write to ``out_path``."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)
    if AllChem.EmbedMolecule(mol, AllChem.ETKDGv3()) != 0:  # type: ignore[attr-defined]
        return None
    import contextlib

    with contextlib.suppress(Exception):
        AllChem.MMFFOptimizeMolecule(mol, maxIters=500)  # type: ignore[attr-defined]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(out_path))
    try:
        writer.write(mol)
    finally:
        writer.close()
    return out_path


def write_lane_c_manifest(out_path: Path, poses: Iterable[VinaPoseRecord]) -> Path:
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


__all__ = [
    "VinaPoseRecord",
    "run_lane_c",
    "write_lane_c_manifest",
]
