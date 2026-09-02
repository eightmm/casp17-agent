"""SMILES handling: canonicalize, split multi-component, embed 3D conformers.

All chemistry that touches RDKit lives here. Downstream stages take canonical
SMILES + SDF paths only; they never re-parse the raw input string.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors

# RDKit prints a stream of warnings on real CCD/PDB SMILES; mute them here.
# Errors still raise as Python exceptions.
RDLogger.DisableLog("rdApp.warning")  # type: ignore[no-untyped-call]


@dataclass(frozen=True)
class CanonSmiles:
    """Canonicalized ligand SMILES + a few derived descriptors."""

    canonical: str
    inchikey: str
    n_heavy: int
    n_rotatable: int
    formula: str


def canonicalize(smiles: str) -> CanonSmiles:
    """Round-trip the SMILES through RDKit, retaining stereo, return descriptors.

    Raises ValueError for unparseable SMILES.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"unparseable SMILES: {smiles!r}")
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    canonical = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    return CanonSmiles(
        canonical=canonical,
        inchikey=Chem.MolToInchiKey(mol),
        n_heavy=mol.GetNumHeavyAtoms(),
        n_rotatable=rdMolDescriptors.CalcNumRotatableBonds(mol),
        formula=rdMolDescriptors.CalcMolFormula(mol),
    )


def split_components(smiles: str) -> list[str]:
    """Split a multi-component SMILES (`.` separator) into canonical fragments.

    Single-component input round-trips as a list of length 1.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"unparseable SMILES: {smiles!r}")
    frags = Chem.GetMolFrags(mol, asMols=True)
    return [Chem.MolToSmiles(f, isomericSmiles=True, canonical=True) for f in frags]


def embed_3d(
    smiles: str,
    *,
    n_conformers: int = 5,
    seed: int = 0xC457,
    minimize: bool = True,
) -> Chem.Mol:
    """Build a 3D-embedded RDKit Mol with up to `n_conformers` conformers.

    Uses ETKDGv3 for embedding. If `minimize`, runs MMFF94 (UFF fallback) on each
    conformer. Conformer 0 is the lowest-energy one after sorting.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"unparseable SMILES: {smiles!r}")
    mol = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()  # type: ignore[no-untyped-call]
    params.randomSeed = seed
    params.useSmallRingTorsions = True
    params.useMacrocycleTorsions = True

    cids = AllChem.EmbedMultipleConfs(mol, numConfs=n_conformers, params=params)  # type: ignore[no-untyped-call]
    if not cids:
        # Fall back to a single random-coords embed.
        cid = AllChem.EmbedMolecule(  # type: ignore[no-untyped-call]
            mol, useRandomCoords=True, randomSeed=seed
        )
        if cid < 0:
            raise RuntimeError(f"3D embedding failed for {smiles!r}")
        cids = [cid]

    if minimize:
        energies: list[tuple[float, int]] = []
        for cid in cids:
            energy = _minimize_conformer(mol, cid)
            energies.append((energy, cid))
        energies.sort()
        # Reorder so the lowest-energy conformer ends up at index 0.
        ordered = [cid for _, cid in energies]
        new_mol = Chem.Mol(mol)
        new_mol.RemoveAllConformers()
        for new_id, old_cid in enumerate(ordered):
            conf = mol.GetConformer(old_cid)
            conf.SetId(new_id)
            new_mol.AddConformer(conf, assignId=False)
        mol = new_mol
    return mol


def _minimize_conformer(mol: Chem.Mol, cid: int) -> float:
    """Run MMFF94 on conformer `cid`; UFF fallback. Return final energy or +inf."""
    try:
        props = AllChem.MMFFGetMoleculeProperties(mol)  # type: ignore[no-untyped-call]
        if props is not None:
            ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid)  # type: ignore[no-untyped-call]
            if ff is not None:
                ff.Minimize(maxIts=200)
                return float(ff.CalcEnergy())
    except Exception:
        pass
    try:
        ff = AllChem.UFFGetMoleculeForceField(mol, confId=cid)  # type: ignore[no-untyped-call]
        if ff is not None:
            ff.Minimize(maxIts=200)
            return float(ff.CalcEnergy())
    except Exception:
        pass
    return float("inf")


def write_sdf(mol: Chem.Mol, path: Path, *, name: str | None = None) -> None:
    """Write all conformers of `mol` to an SDF file."""
    if name:
        mol.SetProp("_Name", name)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(path))
    try:
        for cid in range(mol.GetNumConformers()):
            writer.write(mol, confId=cid)
    finally:
        writer.close()
