"""Extract receptor + bound ligand coordinates from a holo PDB mmCIF.

Lane B (template alignment) needs the *template ligand's* heavy-atom positions
inside the receptor frame. The submission writer needs an ATOM/TER block for the
receptor copied from the same entry. Both come from the same mmCIF file under
``data/templates/_raw/holo_pdb_cif/<pdb_id>.cif.gz``.

Two public helpers:

- :func:`extract_template_ligand` returns an RDKit Mol whose heavy-atom
  coordinates come straight from the mmCIF (bond orders are recovered from the
  CCD SMILES via ``AssignBondOrdersFromTemplate``).
- :func:`extract_receptor_pdb_block` returns an LG-ready PDB ATOM/TER block for
  a chain (B-factor field rewritten to a flat 50.0 since the template has no
  pLDDT — Stage 8 may overwrite per-residue values from Lane A's cofold).

Both are GPU-free; they run on the master node.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import gemmi
from rdkit import Chem
from rdkit.Chem import AllChem


@dataclass(frozen=True)
class TemplateLigand:
    mol: Chem.Mol  # heavy atoms only, with one 3D conformer
    pdb_id: str
    chain_id: str
    ccd_code: str
    altloc: str  # the altloc kept (empty string if none)
    n_heavy: int


def _open_structure(cif_path: Path) -> gemmi.Structure:
    if not cif_path.is_file():
        raise FileNotFoundError(f"mmCIF missing: {cif_path}")
    structure = gemmi.read_structure(str(cif_path))
    structure.setup_entities()
    return structure


def _ligand_residue(
    structure: gemmi.Structure,
    *,
    chain_id: str,
    ccd_code: str,
) -> tuple[gemmi.Residue, str] | None:
    """Find the bound ligand residue. Prefer the requested chain; fall back to any."""
    target_ccd = ccd_code.upper()
    # First pass: residues whose subchain belongs to the requested polymer chain.
    for model in structure:
        for chain in model:
            for residue in chain:
                if residue.name.upper() != target_ccd:
                    continue
                if chain.name == chain_id:
                    return residue, chain.name
        # Second pass: same model, any chain (NMR-style or alternative naming).
        for chain in model:
            for residue in chain:
                if residue.name.upper() == target_ccd:
                    return residue, chain.name
        break  # only inspect the first model
    return None


def _residue_to_pdb_block(residue: gemmi.Residue, chain_id: str) -> tuple[str, str]:
    """Render the residue as a HETATM PDB block, returning (block, altloc_used)."""
    # Pick the most common altloc among heavy atoms; fall back to "" if none has alt.
    altloc_counts: dict[str, int] = {}
    for atom in residue:
        if atom.element.name == "H":
            continue
        altloc_counts[atom.altloc or ""] = altloc_counts.get(atom.altloc or "", 0) + 1
    if not altloc_counts:
        return "", ""
    altloc = max(altloc_counts.items(), key=lambda kv: (kv[1], kv[0] == ""))[0]

    out = StringIO()
    serial = 1
    for atom in residue:
        if atom.element.name == "H":
            continue
        if (atom.altloc or "") != altloc:
            continue
        atom_name = atom.name
        atom_name = f" {atom_name:<3}" if len(atom_name) < 4 else atom_name[:4]
        out.write(
            f"HETATM{serial:5d} {atom_name} {residue.name:>3} "
            f"{chain_id[:1]:1}{residue.seqid.num:4d}{residue.seqid.icode or ' ':1}   "
            f"{atom.pos.x:8.3f}{atom.pos.y:8.3f}{atom.pos.z:8.3f}"
            f"{atom.occ:6.2f}{atom.b_iso:6.2f}          "
            f"{atom.element.name:>2}\n"
        )
        serial += 1
    return out.getvalue(), altloc


def extract_template_ligand(
    cif_path: Path,
    *,
    chain_id: str,
    ccd_code: str,
    template_smiles: str,
) -> TemplateLigand:
    """Read the bound ligand for ``ccd_code`` in ``chain_id`` and return a Mol.

    The Mol carries one 3D conformer with mmCIF coordinates. Bond orders come
    from ``template_smiles`` via RDKit's ``AssignBondOrdersFromTemplate``; the
    fallback path is the proton-free PDB perceiver, which is good enough for
    the MCS / Lane B path.
    """
    pdb_id = cif_path.name.split(".")[0].lower()
    structure = _open_structure(cif_path)
    located = _ligand_residue(structure, chain_id=chain_id, ccd_code=ccd_code)
    if located is None:
        raise LookupError(
            f"{pdb_id}: ligand {ccd_code!r} not found (chain hint {chain_id!r})"
        )
    residue, found_chain = located
    pdb_block, altloc = _residue_to_pdb_block(residue, found_chain)
    if not pdb_block:
        raise LookupError(f"{pdb_id}: ligand {ccd_code!r} has no heavy atoms")

    raw_mol = Chem.MolFromPDBBlock(pdb_block, sanitize=False, removeHs=True)
    if raw_mol is None:
        raise ValueError(f"{pdb_id}: RDKit could not parse extracted PDB block")
    template_smiles_mol = Chem.MolFromSmiles(template_smiles)
    if template_smiles_mol is None:
        raise ValueError(f"{pdb_id}: unparseable CCD SMILES: {template_smiles!r}")

    try:
        mol = AllChem.AssignBondOrdersFromTemplate(template_smiles_mol, raw_mol)  # type: ignore[no-untyped-call]
    except Exception:
        # Bond perception fallback: sanitize the raw PDB Mol with PDB perceiver.
        mol = Chem.Mol(raw_mol)
        try:
            Chem.SanitizeMol(mol)
        except Exception as exc:
            raise ValueError(
                f"{pdb_id}: failed to recover bond orders for {ccd_code!r}"
            ) from exc

    return TemplateLigand(
        mol=mol,
        pdb_id=pdb_id,
        chain_id=found_chain,
        ccd_code=ccd_code.upper(),
        altloc=altloc,
        n_heavy=mol.GetNumHeavyAtoms(),
    )


def extract_receptor_pdb_block(
    cif_path: Path,
    *,
    chain_id: str | None = None,
    keep_altloc: str = "",
    bfactor_default: float = 50.0,
) -> str:
    """Extract the receptor as a PDB ATOM/TER block (LG-ready).

    When ``chain_id`` is provided we restrict to that polymer chain; otherwise we
    walk every polymer chain in the first model. Ligand chains (entries whose
    residues are exclusively HETATM) are skipped, as are waters and altloc
    duplicates. The B-factor column falls back to ``bfactor_default`` when the
    mmCIF lacks per-atom B-factors.
    """
    structure = _open_structure(cif_path)
    pdb_id = cif_path.name.split(".")[0].lower()
    out = StringIO()
    serial = 1
    chains_written: list[str] = []
    for model in structure:
        for chain in model:
            if chain_id is not None and chain.name != chain_id:
                continue
            polymer_residues = [
                r for r in chain if not r.het_flag or r.het_flag == "A"
            ]
            if not polymer_residues:
                continue
            wrote_chain = False
            for residue in polymer_residues:
                if residue.name in {"HOH", "WAT"}:
                    continue
                for atom in residue:
                    if atom.element.name == "H":
                        continue
                    if keep_altloc and atom.altloc and atom.altloc != keep_altloc:
                        continue
                    if (
                        not keep_altloc
                        and atom.altloc
                        and atom.altloc not in {"", "\x00", "A"}
                    ):
                        continue
                    name = atom.name
                    name = f" {name:<3}" if len(name) < 4 else name[:4]
                    bfactor = atom.b_iso if atom.b_iso > 0 else bfactor_default
                    out.write(
                        f"ATOM  {serial:5d} {name} {residue.name:>3} "
                        f"{chain.name[:1]:1}{residue.seqid.num:4d}{residue.seqid.icode or ' ':1}   "
                        f"{atom.pos.x:8.3f}{atom.pos.y:8.3f}{atom.pos.z:8.3f}"
                        f"{atom.occ:6.2f}{bfactor:6.2f}          "
                        f"{atom.element.name:>2}\n"
                    )
                    serial += 1
                    wrote_chain = True
            if wrote_chain:
                out.write("TER\n")
                chains_written.append(chain.name)
        break  # first model only
    if not chains_written:
        raise LookupError(
            f"{pdb_id}: no polymer residues found"
            + (f" on chain {chain_id!r}" if chain_id else "")
        )
    return out.getvalue()


__all__ = [
    "TemplateLigand",
    "extract_receptor_pdb_block",
    "extract_template_ligand",
]
