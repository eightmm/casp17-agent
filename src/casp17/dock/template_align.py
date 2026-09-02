"""Lane B: copy a template ligand's heavy-atom positions onto the query ligand.

Inputs
------
- ``template_mol``  : RDKit Mol with at least one 3D conformer (the template's
  bound ligand, as found in a PDB hit).
- ``query_smiles``  : the target ligand SMILES.
- ``mcs``           : ``(query_atom_indices, template_atom_indices)`` mapping in
  the same order. axis-L produces this; we don't recompute MCS here.

The output is a query Mol with a single 3D conformer whose MCS-mapped atoms sit
on top of the template atoms; remaining atoms are placed by RDKit's constrained
embedder, then optionally relaxed with MMFF94.

This module is GPU-free. It runs on the master node and produces the candidate
poses that feed Stage 4 (PoseBusters).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D


@dataclass(frozen=True)
class TemplateAlignmentResult:
    aligned_mol: Chem.Mol
    rmsd_anchor: float  # heavy-atom RMSD between mapped query atoms and template anchors
    minimized: bool


def _canonical_query_mol(query_smiles: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(query_smiles)
    if mol is None:
        raise ValueError(f"unparseable query SMILES: {query_smiles!r}")
    return mol


def _heavy_indices_only(
    mapping: tuple[list[int], list[int]],
    query_mol: Chem.Mol,
    template_mol: Chem.Mol,
) -> tuple[list[int], list[int]]:
    """Drop any pair where either side is a hydrogen — anchor only on heavy atoms."""
    q_idx, t_idx = mapping
    if len(q_idx) != len(t_idx):
        raise ValueError(
            f"MCS mapping length mismatch: |query|={len(q_idx)} vs |template|={len(t_idx)}"
        )
    q_clean: list[int] = []
    t_clean: list[int] = []
    for q, t in zip(q_idx, t_idx, strict=True):
        if (
            query_mol.GetAtomWithIdx(q).GetAtomicNum() == 1
            or template_mol.GetAtomWithIdx(t).GetAtomicNum() == 1
        ):
            continue
        q_clean.append(q)
        t_clean.append(t)
    if not q_clean:
        raise ValueError("MCS contains no heavy-atom anchors")
    return q_clean, t_clean


def align_to_template(
    template_mol: Chem.Mol,
    query_smiles: str,
    mcs: tuple[list[int], list[int]],
    *,
    minimize: bool = True,
    embed_seed: int = 0xC457,
    minimize_steps: int = 200,
) -> TemplateAlignmentResult:
    """Build a 3D query pose by copying template MCS coords + constrained embed.

    The template's matched atom positions become a ``coordMap`` for
    ``EmbedMolecule``, locking those atoms in space while the embedder samples
    coordinates for the rest of the molecule.
    """
    if template_mol.GetNumConformers() == 0:
        raise ValueError("template_mol has no 3D conformer")
    template_conf = template_mol.GetConformer(0)

    query_mol = _canonical_query_mol(query_smiles)
    query_h = Chem.AddHs(query_mol)
    q_idx, t_idx = _heavy_indices_only(mcs, query_h, template_mol)

    coord_map: dict[int, Point3D] = {}
    for q, t in zip(q_idx, t_idx, strict=True):
        pos = template_conf.GetAtomPosition(t)
        coord_map[q] = Point3D(pos.x, pos.y, pos.z)

    # EmbedMolecule treats coordMap as a hint only — it does not pin atoms exactly.
    # Embed first, then *overwrite* the anchor positions with the template coords.
    cid = AllChem.EmbedMolecule(  # type: ignore[no-untyped-call]
        query_h,
        randomSeed=embed_seed,
        coordMap=coord_map,
        useSmallRingTorsions=True,
        useMacrocycleTorsions=True,
    )
    if cid < 0:
        # Random-coords fallback when distance-geometry can't satisfy the bounds.
        cid = AllChem.EmbedMolecule(  # type: ignore[no-untyped-call]
            query_h,
            useRandomCoords=True,
            randomSeed=embed_seed + 1,
        )
        if cid < 0:
            raise RuntimeError("constrained embedding failed and random-coords fallback failed")

    conf = query_h.GetConformer(cid)
    for q, t in zip(q_idx, t_idx, strict=True):
        pos = template_conf.GetAtomPosition(t)
        conf.SetAtomPosition(q, Point3D(pos.x, pos.y, pos.z))

    minimized = False
    if minimize:
        try:
            props = AllChem.MMFFGetMoleculeProperties(query_h)  # type: ignore[no-untyped-call]
            if props is not None:
                ff = AllChem.MMFFGetMoleculeForceField(query_h, props, confId=cid)  # type: ignore[no-untyped-call]
                if ff is not None:
                    # Freeze anchor atoms so the relax respects the template pose.
                    for q in q_idx:
                        ff.AddFixedPoint(q)
                    ff.Minimize(maxIts=minimize_steps)
                    minimized = True
        except Exception:
            minimized = False

    rmsd = _anchor_rmsd(query_h.GetConformer(cid), template_conf, q_idx, t_idx)
    return TemplateAlignmentResult(
        aligned_mol=query_h,
        rmsd_anchor=rmsd,
        minimized=minimized,
    )


def _anchor_rmsd(
    q_conf: Chem.Conformer, t_conf: Chem.Conformer, q_idx: list[int], t_idx: list[int]
) -> float:
    sq_total = 0.0
    n = 0
    for q, t in zip(q_idx, t_idx, strict=True):
        qp = q_conf.GetAtomPosition(q)
        tp = t_conf.GetAtomPosition(t)
        sq_total += (qp.x - tp.x) ** 2 + (qp.y - tp.y) ** 2 + (qp.z - tp.z) ** 2
        n += 1
    return (sq_total / n) ** 0.5 if n else 0.0


def write_aligned_sdf(result: TemplateAlignmentResult, path: Path, *, name: str) -> None:
    """Write the aligned query Mol to an SDF file (single conformer)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    mol = Chem.Mol(result.aligned_mol)
    mol.SetProp("_Name", name)
    mol.SetProp("anchor_rmsd", f"{result.rmsd_anchor:.4f}")
    mol.SetProp("minimized", "1" if result.minimized else "0")
    writer = Chem.SDWriter(str(path))
    try:
        writer.write(mol)
    finally:
        writer.close()
