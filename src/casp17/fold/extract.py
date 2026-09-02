"""Convert cofolder CIF outputs into per-pose SDF + receptor PDB pairs.

Boltz / AF3 / Chai / Protenix all emit mmCIF files where receptor and ligand
share the same coordinate frame. Stage 5 (consensus) wants them as separate
RDKit Mol + PDB block; this module provides that conversion.

The split is keyed off chain id. Ligand chains use the L1, L2, ... naming we
emit in :func:`casp17.fold.boltz2._ligand_chain_id`. Anything else is treated
as receptor.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import gemmi
from rdkit import Chem
from rdkit.Chem import AllChem


@dataclass(frozen=True)
class CofoldedPose:
    pose_id: str
    sdf_path: Path
    receptor_pdb_path: Path
    ligand_index: int
    ligand_name: str
    source_cif: Path
    model_index: int  # the cofolder's sample index
    centroid: tuple[float, float, float] = (0.0, 0.0, 0.0)


_STANDARD_RESIDUES: frozenset[str] = frozenset(
    {
        # 20 canonical amino acids + a few common modifiers
        "ALA", "ARG", "ASN", "ASP", "CYS", "GLU", "GLN", "GLY", "HIS", "ILE",
        "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
        "MSE", "SEC", "PYL",
        # RNA
        "A", "C", "G", "U", "I", "N",
        # DNA
        "DA", "DC", "DG", "DT", "DI", "DU", "DN",
    }
)


def _is_ligand_chain_by_id(chain_id: str) -> bool:
    """Boltz emits ``L<N>`` for ligand chains (CASP17_own convention)."""
    return len(chain_id) >= 2 and chain_id[0] == "L" and chain_id[1:].isdigit()


def _is_ligand_chain(chain: gemmi.Chain) -> bool:
    """True when the chain is a small-molecule ligand chain.

    Three independent signals, any one of which classifies the chain as ligand:

    1. Chain id matches Boltz's ``L<n>`` convention (Boltz respects user ids).
    2. Single-residue chain. Cofolders emit small-molecule ligands as a single
       residue; protein and nucleic-acid chains always span ≥ 2 residues. This
       rule covers the case where the ligand's residue name happens to alias a
       canonical amino acid (e.g. CASP17 R2314 has Trp as the ligand, which
       Protenix writes as a one-residue ``TRP`` chain — same name as the AA).
    3. Every residue in the chain is non-standard (covers multi-residue
       glycans/peptide ligands cofolders may emit, though uncommon).
    """
    if _is_ligand_chain_by_id(chain.name):
        return True
    residues = list(chain)
    if not residues:
        return False
    if len(residues) == 1:
        return True
    return all(r.name.upper() not in _STANDARD_RESIDUES for r in residues)


def _residue_pdb_block(residue: gemmi.Residue, chain_id: str, *, hetatm: bool) -> str:
    out: list[str] = []
    serial = 1
    record = "HETATM" if hetatm else "ATOM  "
    for atom in residue:
        if atom.element.name == "H":
            continue
        name = atom.name
        name = f" {name:<3}" if len(name) < 4 else name[:4]
        bfactor = atom.b_iso if atom.b_iso > 0 else 50.0
        out.append(
            f"{record}{serial:5d} {name} {residue.name[:3]:>3} "
            f"{chain_id[:1]:1}{residue.seqid.num:4d}{residue.seqid.icode or ' ':1}   "
            f"{atom.pos.x:8.3f}{atom.pos.y:8.3f}{atom.pos.z:8.3f}"
            f"{atom.occ:6.2f}{bfactor:6.2f}          "
            f"{atom.element.name:>2}"
        )
        serial += 1
    return "\n".join(out) + "\n"


def _chain_pdb_block(chain: gemmi.Chain) -> str:
    out: list[str] = []
    serial = 1
    for residue in chain:
        for atom in residue:
            if atom.element.name == "H":
                continue
            name = atom.name
            name = f" {name:<3}" if len(name) < 4 else name[:4]
            bfactor = atom.b_iso if atom.b_iso > 0 else 50.0
            out.append(
                f"ATOM  {serial:5d} {name} {residue.name[:3]:>3} "
                f"{chain.name[:1]:1}{residue.seqid.num:4d}{residue.seqid.icode or ' ':1}   "
                f"{atom.pos.x:8.3f}{atom.pos.y:8.3f}{atom.pos.z:8.3f}"
                f"{atom.occ:6.2f}{bfactor:6.2f}          "
                f"{atom.element.name:>2}"
            )
            serial += 1
    out.append("TER")
    return "\n".join(out) + "\n"


def _build_ligand_mol(
    residue: gemmi.Residue,
    *,
    chain_name: str,
    template_smiles: str,
) -> Chem.Mol:
    pdb_block = _residue_pdb_block(residue, chain_name, hetatm=True)
    raw = Chem.MolFromPDBBlock(pdb_block, sanitize=False, removeHs=True)
    if raw is None:
        raise ValueError("RDKit could not parse cofolded ligand block")
    template = Chem.MolFromSmiles(template_smiles)
    if template is None:
        raise ValueError(f"unparseable template SMILES: {template_smiles!r}")
    # AssignBondOrdersFromTemplate imposes the SMILES bond orders on the pose's
    # proximity-perceived connectivity. It fails when the cofolder emitted a
    # geometrically distorted ligand (e.g. a clashing triphosphate that distance
    # bonding over-coordinates into P valence 6). Such a pose has no recoverable
    # topology, so we raise instead of returning a malformed mol — the caller
    # (collect_lane_a) skips poses that raise, keeping broken ligands out of the
    # ranking and the LG submission entirely.
    try:
        bonded: Chem.Mol = AllChem.AssignBondOrdersFromTemplate(template, raw)  # type: ignore[no-untyped-call]
        return bonded
    except Exception as exc:
        raise ValueError(
            f"ligand {chain_name!r}: pose topology does not match template SMILES "
            f"(distorted geometry?): {exc}"
        ) from exc


def extract_cofolded_pose(
    cif_path: Path,
    *,
    ligand_index: int,
    ligand_name: str,
    ligand_smiles: str,
    out_dir: Path,
    pose_id: str | None = None,
    model_index: int = 0,
) -> CofoldedPose:
    """Split a cofold CIF into ligand SDF + receptor PDB. Returns a CofoldedPose."""
    if not cif_path.is_file():
        raise FileNotFoundError(f"cofold cif missing: {cif_path}")
    structure = gemmi.read_structure(str(cif_path))
    structure.setup_entities()

    target_chain_id = f"L{ligand_index}"
    ligand_residue: gemmi.Residue | None = None
    ligand_chain_name = target_chain_id
    receptor_blocks: list[str] = []
    ligand_chains_in_order: list[gemmi.Chain] = []
    for model in structure:
        for chain in model:
            if _is_ligand_chain(chain):
                ligand_chains_in_order.append(chain)
                if chain.name == target_chain_id and len(chain) > 0:
                    ligand_residue = chain[0]
                    ligand_chain_name = chain.name
                continue
            receptor_blocks.append(_chain_pdb_block(chain))
        break  # first model only

    # Cofolders other than Boltz (Chai-1, Protenix) name ligand chains
    # alphabetically (A/B/...) rather than L1/L2/.... For a single-ligand
    # target the only ligand chain in the CIF is the right one regardless of
    # naming. For multi-ligand targets, fall back to positional lookup using
    # the ligand_index — accepting either 0-based (CASP17 SMILES file ID
    # convention) or 1-based (legacy CASP15/CASP16 convention).
    if ligand_residue is None and len(ligand_chains_in_order) == 1:
        fallback = ligand_chains_in_order[0]
        if len(fallback) > 0:
            ligand_residue = fallback[0]
            ligand_chain_name = fallback.name
    elif ligand_residue is None and ligand_chains_in_order:
        for candidate_idx in (ligand_index, ligand_index - 1):
            if 0 <= candidate_idx < len(ligand_chains_in_order):
                fallback = ligand_chains_in_order[candidate_idx]
                if len(fallback) > 0:
                    ligand_residue = fallback[0]
                    ligand_chain_name = fallback.name
                    break

    if ligand_residue is None:
        raise LookupError(
            f"{cif_path.name}: ligand chain {target_chain_id!r} missing "
            f"(found ligand chains: {[c.name for c in ligand_chains_in_order]})"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    pose_id = pose_id or f"cofold_{ligand_index:03d}_m{model_index}"

    mol = _build_ligand_mol(
        ligand_residue, chain_name=ligand_chain_name, template_smiles=ligand_smiles
    )
    mol.SetProp("_Name", ligand_name)
    sdf_path = out_dir / f"{pose_id}.sdf"
    writer = Chem.SDWriter(str(sdf_path))
    try:
        writer.write(mol)
    finally:
        writer.close()

    receptor_path = out_dir / f"{pose_id}.receptor.pdb"
    receptor_path.write_text("".join(receptor_blocks), encoding="utf-8")
    centroid = _ligand_centroid(mol)
    return CofoldedPose(
        pose_id=pose_id,
        sdf_path=sdf_path,
        receptor_pdb_path=receptor_path,
        ligand_index=ligand_index,
        ligand_name=ligand_name,
        source_cif=cif_path,
        model_index=model_index,
        centroid=centroid,
    )


@dataclass(frozen=True)
class CofoldedComplex:
    """A whole cofolded complex: one receptor block plus every requested ligand copy."""

    receptor_pdb: str
    ligands: tuple[tuple[int, Chem.Mol], ...]  # (mdl_id, mol), in mdl_id order
    source_cif: Path


def _mol_from_single_atom(residue: gemmi.Residue, template_smiles: str) -> Chem.Mol:
    """Build a one-atom ligand (a metal ion) from its SMILES, positioned at the pose.

    Bond-order transfer is meaningless for a lone atom and loses the formal
    charge — RDKit reads a bare ``ZN`` PDB record as neutral zinc, while the
    submission must carry the ``M  CHG`` line that Example 6.1 shows. Building
    from the organizers' own SMILES keeps the charge and only borrows coordinates.
    """
    mol = Chem.MolFromSmiles(template_smiles)
    if mol is None or mol.GetNumAtoms() != 1:
        raise ValueError(f"expected a single-atom template SMILES, got {template_smiles!r}")
    heavy = [atom for atom in residue if atom.element.name != "H"]
    if len(heavy) != 1:
        raise ValueError(f"residue {residue.name!r} has {len(heavy)} heavy atoms, expected 1")
    edit = Chem.RWMol(mol)
    conformer = Chem.Conformer(1)
    pos = heavy[0].pos
    conformer.SetAtomPosition(0, (pos.x, pos.y, pos.z))
    edit.AddConformer(conformer, assignId=True)
    out = edit.GetMol()
    Chem.SanitizeMol(out)
    return out


def extract_cofolded_complex(
    cif_path: Path,
    *,
    entries: Sequence[tuple[int, str]],
    receptor_chain_ids: Sequence[str] | None = None,
) -> CofoldedComplex:
    """Split a multi-ligand cofold CIF into a receptor block plus one Mol per copy.

    ``entries`` is ``(mdl_id, template_smiles)`` in submission order; each is read
    from the cofolder chain named ``L<mdl_id>``, the naming
    :func:`casp17.fold.boltz2.prepare_phase2_inputs` writes precisely so that a
    ligand's chain id and its ``LIGAND`` record id are the same number. A missing
    chain raises rather than silently shifting the copies, because a shifted copy
    would be scored against the wrong crystallographic site.
    """
    if not cif_path.is_file():
        raise FileNotFoundError(f"cofold cif missing: {cif_path}")
    structure = gemmi.read_structure(str(cif_path))
    structure.setup_entities()

    wanted = {f"L{mdl_id}" for mdl_id, _ in entries}
    receptor_blocks: list[str] = []
    ligand_chains: dict[str, gemmi.Chain] = {}
    for model in structure:
        for chain in model:
            if chain.name in wanted or _is_ligand_chain(chain):
                ligand_chains[chain.name] = chain
                continue
            if receptor_chain_ids is None or chain.name in receptor_chain_ids:
                receptor_blocks.append(_chain_pdb_block(chain))
        break  # first model only

    if not receptor_blocks:
        raise LookupError(f"{cif_path.name}: no receptor chain found")

    mols: list[tuple[int, Chem.Mol]] = []
    for mdl_id, smiles in entries:
        chain_id = f"L{mdl_id}"
        ligand_chain = ligand_chains.get(chain_id)
        if ligand_chain is None or len(ligand_chain) == 0:
            raise LookupError(
                f"{cif_path.name}: ligand chain {chain_id!r} missing "
                f"(found: {sorted(ligand_chains)})"
            )
        residue = ligand_chain[0]
        template = Chem.MolFromSmiles(smiles)
        if template is None:
            raise ValueError(f"unparseable template SMILES: {smiles!r}")
        if template.GetNumAtoms() == 1:
            mol = _mol_from_single_atom(residue, smiles)
        else:
            mol = _build_ligand_mol(residue, chain_name=chain_id, template_smiles=smiles)
        mols.append((mdl_id, mol))

    return CofoldedComplex(
        receptor_pdb="".join(receptor_blocks),
        ligands=tuple(mols),
        source_cif=cif_path,
    )


def _ligand_centroid(mol: Chem.Mol) -> tuple[float, float, float]:
    if mol.GetNumConformers() == 0:
        return (0.0, 0.0, 0.0)
    conf = mol.GetConformer(0)
    xs = ys = zs = 0.0
    n = 0
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        pos = conf.GetAtomPosition(atom.GetIdx())
        xs += pos.x
        ys += pos.y
        zs += pos.z
        n += 1
    if n == 0:
        return (0.0, 0.0, 0.0)
    return (xs / n, ys / n, zs / n)


__all__ = [
    "CofoldedComplex",
    "CofoldedPose",
    "extract_cofolded_complex",
    "extract_cofolded_pose",
]
