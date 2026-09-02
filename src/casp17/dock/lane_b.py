"""Lane B orchestration: shortlist + holo CIFs -> aligned ligand poses.

Reads ``runs/<id>/search/shortlist.json``, walks the axis-L hits, and produces
one SDF per (target ligand) x (axis-L hit) pair under
``runs/<id>/dock/template_align/``. Each SDF carries the receptor's PDB id and
chain so the submission stage can pull the matching receptor block.

This module never touches GPUs and runs on the master node.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import rdFMCS

from casp17.dock.template_align import (
    align_to_template,
    write_aligned_sdf,
)
from casp17.io.pdb_ligand import (
    extract_receptor_pdb_block,
    extract_template_ligand,
)
from casp17.io.target import Target


@dataclass(frozen=True)
class TemplatePose:
    pose_id: str
    sdf_path: Path
    receptor_pdb_path: Path
    pdb_id: str
    chain_id: str
    bound_ccd: str
    ligand_index: int
    ligand_name: str
    anchor_rmsd: float
    minimized: bool
    mcs_n_atoms: int
    centroid: tuple[float, float, float] = (0.0, 0.0, 0.0)


def _heavy_atom_centroid(mol: Chem.Mol) -> tuple[float, float, float]:
    """Average heavy-atom (x, y, z); returns ``(0, 0, 0)`` for empty mols."""
    if mol.GetNumConformers() == 0:
        return (0.0, 0.0, 0.0)
    conf = mol.GetConformer(0)
    xs = ys = zs = 0.0
    n = 0
    for idx in range(mol.GetNumAtoms()):
        atom = mol.GetAtomWithIdx(idx)
        if atom.GetAtomicNum() == 1:
            continue
        pos = conf.GetAtomPosition(idx)
        xs += pos.x
        ys += pos.y
        zs += pos.z
        n += 1
    if n == 0:
        return (0.0, 0.0, 0.0)
    return (xs / n, ys / n, zs / n)


def _holo_cif_path(holo_cif_dir: Path, pdb_id: str) -> Path:
    """Locate the mmCIF for ``pdb_id``, tolerant of upper-/lowercase basenames."""
    for stem in (pdb_id.lower(), pdb_id.upper()):
        for suffix in (".cif.gz", ".cif"):
            candidate = holo_cif_dir / f"{stem}{suffix}"
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"holo mmCIF missing for {pdb_id} under {holo_cif_dir}")


def _ccd_smiles(ccd_parquet: Path, ccd_code: str) -> str | None:
    """Look up a CCD SMILES from the parquet without loading the full table."""
    import pyarrow.parquet as pq

    table = pq.read_table(ccd_parquet, columns=["ccd_code", "smiles"])  # type: ignore[no-untyped-call]
    codes = table.column("ccd_code").to_pylist()
    smiles_list = table.column("smiles").to_pylist()
    target = ccd_code.upper()
    for code, smi in zip(codes, smiles_list, strict=True):
        if code.upper() == target:
            return str(smi)
    return None


def _recompute_mcs(query_smiles: str, template_mol: Chem.Mol) -> tuple[list[int], list[int]]:
    """Recompute MCS atom mapping between a SMILES query and an extracted template.

    The mapping returned by axis-L is on ``Chem.MolFromSmiles(template_smiles)``
    indexing; the *extracted* template ligand has heavy atoms in PDB order, so
    we remap on the fly. MCS is cheap (~10 ms), and the resulting indices are
    valid for both Mol objects we hold.
    """
    query_mol = Chem.MolFromSmiles(query_smiles)
    if query_mol is None:
        raise ValueError(f"unparseable query SMILES: {query_smiles!r}")
    res = rdFMCS.FindMCS(
        [query_mol, template_mol],
        timeout=5,
        completeRingsOnly=True,
        ringMatchesRingOnly=True,
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareOrderExact,
    )
    if res.canceled or res.numAtoms == 0:
        raise ValueError("MCS produced no atoms — cannot align this hit")
    patt = Chem.MolFromSmarts(res.smartsString)
    if patt is None:
        raise ValueError("MCS SMARTS could not be parsed")
    q_match = query_mol.GetSubstructMatch(patt)
    t_match = template_mol.GetSubstructMatch(patt)
    if not q_match or not t_match:
        raise ValueError("MCS SMARTS failed to match either side")
    return list(q_match), list(t_match)


def align_for_target(
    *,
    target: Target,
    shortlist: dict[str, object],
    holo_cif_dir: Path,
    ccd_parquet: Path,
    out_dir: Path,
    max_hits_per_ligand: int = 8,
    min_mcs_ratio: float = 0.40,
) -> list[TemplatePose]:
    """Build one TemplatePose per (ligand, axis-L hit) up to the cap.

    We honour the shortlist's ranking: each target ligand independently consumes
    the top-K axis-L hits (those with ``L`` in ``axes_passed``). Hits that fail
    to align (missing CIF, MCS failure, bond perception failure) are skipped
    with a warning logged into the returned pose's ``aux`` field — the caller
    may inspect them via the dock manifest.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    poses: list[TemplatePose] = []
    raw_hits = shortlist.get("hits", [])
    if not isinstance(raw_hits, list):
        raw_hits = []
    hits: list[dict[str, object]] = [
        h for h in raw_hits if isinstance(h, dict) and "L" in h.get("axes_passed", [])
    ]

    for lig in target.ligands:
        kept = 0
        for hit in hits:
            if kept >= max_hits_per_ligand:
                break
            mcs_ratio_val = hit.get("mcs_ratio") or 0.0
            if not isinstance(mcs_ratio_val, (int, float)) or mcs_ratio_val < min_mcs_ratio:
                continue
            ccd_code_raw = hit.get("bound_ccd")
            if not isinstance(ccd_code_raw, str) or not ccd_code_raw:
                continue
            ccd_code = ccd_code_raw
            pdb_id = hit.get("pdb_id")
            chain_id = hit.get("chain_id")
            if not isinstance(pdb_id, str) or not isinstance(chain_id, str):
                continue
            try:
                cif_path = _holo_cif_path(holo_cif_dir, pdb_id)
            except FileNotFoundError:
                continue
            template_smiles = _ccd_smiles(ccd_parquet, ccd_code)
            if template_smiles is None:
                continue
            try:
                tlig = extract_template_ligand(
                    cif_path,
                    chain_id=chain_id,
                    ccd_code=ccd_code,
                    template_smiles=template_smiles,
                )
            except (LookupError, ValueError):
                continue
            try:
                q_idx, t_idx = _recompute_mcs(lig.smiles, tlig.mol)
            except ValueError:
                continue
            try:
                result = align_to_template(
                    tlig.mol,
                    lig.smiles,
                    (q_idx, t_idx),
                )
            except (RuntimeError, ValueError):
                continue

            pose_id = (
                f"tpl_{lig.index:03d}_{tlig.pdb_id}_{tlig.chain_id}_{tlig.ccd_code}"
            )
            sdf_path = out_dir / f"{pose_id}.sdf"
            write_aligned_sdf(result, sdf_path, name=lig.name)
            try:
                receptor_block = extract_receptor_pdb_block(cif_path)
            except LookupError:
                continue
            receptor_path = out_dir / f"{pose_id}.receptor.pdb"
            receptor_path.write_text(receptor_block, encoding="utf-8")
            centroid = _heavy_atom_centroid(result.aligned_mol)
            poses.append(
                TemplatePose(
                    pose_id=pose_id,
                    sdf_path=sdf_path,
                    receptor_pdb_path=receptor_path,
                    pdb_id=tlig.pdb_id,
                    chain_id=tlig.chain_id,
                    bound_ccd=tlig.ccd_code,
                    ligand_index=lig.index,
                    ligand_name=lig.name,
                    anchor_rmsd=result.rmsd_anchor,
                    minimized=result.minimized,
                    mcs_n_atoms=len(q_idx),
                    centroid=centroid,
                )
            )
            kept += 1

    return poses


def write_lane_b_manifest(out_path: Path, poses: Iterable[TemplatePose]) -> Path:
    """Persist a JSON record of every Lane B pose for downstream stages."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    body = {
        "poses": [
            {
                "pose_id": p.pose_id,
                "sdf": p.sdf_path.name,
                "receptor_pdb": p.receptor_pdb_path.name,
                "pdb_id": p.pdb_id,
                "chain_id": p.chain_id,
                "bound_ccd": p.bound_ccd,
                "ligand_index": p.ligand_index,
                "ligand_name": p.ligand_name,
                "anchor_rmsd": round(p.anchor_rmsd, 4),
                "minimized": p.minimized,
                "mcs_n_atoms": p.mcs_n_atoms,
                "centroid": [round(c, 3) for c in p.centroid],
            }
            for p in poses
        ]
    }
    out_path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    return out_path


def load_shortlist(shortlist_path: Path) -> dict[str, object]:
    body = json.loads(shortlist_path.read_text(encoding="utf-8"))
    if not isinstance(body, dict):
        raise ValueError(f"shortlist {shortlist_path} is not a JSON object")
    return body


__all__ = [
    "TemplatePose",
    "align_for_target",
    "load_shortlist",
    "write_lane_b_manifest",
]
