"""Ligand stereochemistry gate.

Cofolders regularly emit the mirror image of a chiral ligand: the pose sits in
the right pocket, the 2D graph is right, but one or more stereocentres are
inverted — which makes it a different compound than the one the target spec
asked us to place. Nothing else in the pipeline notices, because PoseBusters
runs in ``dock`` mode (no reference molecule) and the LG writer derives the
MDL block straight from the pose coordinates.

We re-derive stereo from the pose's own 3D coordinates and compare it against
the target SMILES. Only a *stereo* disagreement on an otherwise identical graph
is a mismatch; a graph difference (protonation, tautomer, ligand mix-up) is
reported separately and never silently drops a pose.
"""

from __future__ import annotations

from dataclasses import dataclass

from rdkit import Chem

MATCH = "match"
STEREO_MISMATCH = "stereo_mismatch"
GRAPH_MISMATCH = "graph_mismatch"
UNREADABLE = "unreadable"


@dataclass(frozen=True)
class StereoVerdict:
    pose_id: str
    status: str
    observed_smiles: str
    reference_smiles: str

    @property
    def is_match(self) -> bool:
        return self.status == MATCH

    def to_record(self) -> dict[str, object]:
        return {
            "pose_id": self.pose_id,
            "status": self.status,
            "observed_smiles": self.observed_smiles,
            "reference_smiles": self.reference_smiles,
        }


def reference_mol(smiles: str) -> Chem.Mol:
    """Parse the target SMILES into the stereo reference molecule."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"unparseable reference SMILES: {smiles}")
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return mol


def _flat(mol: Chem.Mol) -> str:
    return Chem.MolToSmiles(mol, isomericSmiles=False)


def _unspecified(reference: Chem.Mol) -> tuple[set[int], set[int]]:
    """Reference atom / bond indices whose stereo the target spec leaves open.

    ``STEREOANY`` alone is not enough to find the open double bonds: RDKit only
    sets it when the input marks the bond as explicitly unknown, and a SMILES
    that simply omits the geometry leaves ``STEREONONE`` behind. The published
    L01 guanidine ``NC(=Nc1ccccc1)N1CCCCC1`` is that case, and the pose was
    rejected for an E/Z the spec never asked for. ``FindPotentialStereo``
    reports the bond as stereogenic-but-unspecified, which is the question here.
    """
    atoms = {
        idx
        for idx, code in Chem.FindMolChiralCenters(
            reference, includeUnassigned=True, useLegacyImplementation=False
        )
        if code == "?"
    }
    bonds = {
        element.centeredOn
        for element in Chem.FindPotentialStereo(reference)
        if element.type == Chem.StereoType.Bond_Double
        and element.specified != Chem.StereoSpecified.Specified
    }
    return atoms, bonds


def _clear_unspecified(
    pose: Chem.Mol, reference: Chem.Mol, atoms: set[int], bonds: set[int]
) -> Chem.Mol:
    """Blank the pose's stereo wherever the reference declines to specify it."""
    match = pose.GetSubstructMatch(reference)
    if not match:
        return pose
    out = Chem.RWMol(pose)
    for ref_idx in atoms:
        out.GetAtomWithIdx(match[ref_idx]).SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for ref_bond_idx in bonds:
        ref_bond = reference.GetBondWithIdx(ref_bond_idx)
        bond = out.GetBondBetweenAtoms(
            match[ref_bond.GetBeginAtomIdx()], match[ref_bond.GetEndAtomIdx()]
        )
        if bond is None:
            continue
        bond.SetStereo(Chem.BondStereo.STEREONONE)
        # The geometry is written from the neighbouring single bonds' direction
        # flags, not from this bond's stereo tag, so clearing the tag alone
        # leaves the / and \ in the canonical SMILES and the comparison still
        # fails.
        for atom in (bond.GetBeginAtom(), bond.GetEndAtom()):
            for neighbour_bond in atom.GetBonds():
                neighbour_bond.SetBondDir(Chem.BondDir.NONE)
    mol = out.GetMol()
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return mol


def check_pose(pose_id: str, mol: Chem.Mol | None, reference: Chem.Mol) -> StereoVerdict:
    """Compare one pose's 3D-derived stereochemistry against the reference."""
    ref_smiles = Chem.MolToSmiles(reference)
    if mol is None or mol.GetNumConformers() == 0:
        return StereoVerdict(pose_id, UNREADABLE, "", ref_smiles)
    pose = Chem.Mol(mol)
    try:
        pose = Chem.RemoveHs(pose)
        Chem.AssignStereochemistryFrom3D(pose)
    except (ValueError, RuntimeError):
        return StereoVerdict(pose_id, UNREADABLE, "", ref_smiles)
    if _flat(pose) != _flat(reference):
        return StereoVerdict(pose_id, GRAPH_MISMATCH, Chem.MolToSmiles(pose), ref_smiles)
    unspec_atoms, unspec_bonds = _unspecified(reference)
    if unspec_atoms or unspec_bonds:
        pose = _clear_unspecified(pose, reference, unspec_atoms, unspec_bonds)
    observed = Chem.MolToSmiles(pose)
    status = MATCH if observed == ref_smiles else STEREO_MISMATCH
    return StereoVerdict(pose_id, status, observed, ref_smiles)


def check_poses(
    poses: list[tuple[str, Chem.Mol | None]], reference_smiles: str
) -> list[StereoVerdict]:
    """Run :func:`check_pose` over ``(pose_id, mol)`` pairs."""
    reference = reference_mol(reference_smiles)
    return [check_pose(pose_id, mol, reference) for pose_id, mol in poses]


def rejected_pose_ids(verdicts: list[StereoVerdict]) -> set[str]:
    """Pose ids to drop — stereo disagreements only, graph mismatches survive."""
    return {v.pose_id for v in verdicts if v.status == STEREO_MISMATCH}


def summarize(verdicts: list[StereoVerdict]) -> dict[str, object]:
    """Manifest-shaped counts plus the ids of every dropped pose."""
    counts: dict[str, int] = {}
    for v in verdicts:
        counts[v.status] = counts.get(v.status, 0) + 1
    return {
        "n_checked": len(verdicts),
        "n_match": counts.get(MATCH, 0),
        "n_stereo_mismatch": counts.get(STEREO_MISMATCH, 0),
        "n_graph_mismatch": counts.get(GRAPH_MISMATCH, 0),
        "n_unreadable": counts.get(UNREADABLE, 0),
        "dropped_pose_ids": sorted(rejected_pose_ids(verdicts)),
    }
