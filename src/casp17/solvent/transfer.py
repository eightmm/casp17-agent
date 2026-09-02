"""Transfer ordered solvent from a donor structure onto a scaffold of the same RNA.

CASP17 R2386 asks for the water/ion shell of a molecule whose RNA has been solved
many times over, so the shell is a transfer problem rather than a de-novo one. A
global superposition is not good enough — crystal and cryo-EM forms of this intron
differ by ~2 A backbone RMSD, which is larger than the precision a water position
needs. Each solvent site is therefore carried across on its own local frame: the
donor residues surrounding that site are matched to the same residues in the
scaffold and superposed, and only that fit moves the site.

Donor ion identities are normalized first. Crystallographers substitute heavy
congeners to phase or to mark sites (Tl+, Rb+, Cs+, NH4+ stand in for K+; Ca2+
marks Mg2+ sites), and crystallization additives (HEPES, spermine) are not in the
target's buffer at all, so they are dropped rather than predicted.
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

import gemmi

#: Donor component -> species we predict. Heavy congeners are K+ surrogates used
#: for anomalous phasing; Ca2+ soaks mark the Mg2+ sites.
SURROGATE_COMPONENTS: dict[str, str] = {
    "MG": "MG",
    "K": "K",
    "NA": "NA",
    "HOH": "HOH",
    "TL": "K",
    "RB": "K",
    "CS": "K",
    "NH4": "K",
    "CA": "MG",
}

#: Backbone atoms used to build the local frame; present in every nucleotide.
FRAME_ATOMS: tuple[str, ...] = ("P", "OP1", "OP2", "C1'", "C4'", "O3'", "O5'")

MIN_FRAME_ATOMS = 12
MAX_FRAME_RMSD_A = 1.5


@dataclass(frozen=True)
class SolventSite:
    """One donor solvent position expressed in the scaffold frame."""

    species: str
    x: float
    y: float
    z: float
    donor: str
    donor_resolution: float | None
    donor_method: str
    source_component: str
    b_iso: float | None
    occupancy: float | None
    frame_rmsd_a: float
    frame_atoms: int

    @property
    def position(self) -> gemmi.Position:
        return gemmi.Position(self.x, self.y, self.z)


@dataclass(frozen=True)
class DonorReport:
    """What one donor contributed, for the manifest."""

    donor: str
    resolution: float | None
    method: str
    n_sites: int
    n_by_species: dict[str, int]
    n_dropped_components: dict[str, int]
    global_rmsd_a: float
    matched_residues: int


def polymer_chain(structure: gemmi.Structure, chain_name: str | None = None) -> gemmi.Chain:
    """The chain holding the longest polymer — the RNA we align on."""
    best: gemmi.Chain | None = None
    best_len = 0
    for chain in structure[0]:
        if chain_name is not None and chain.name != chain_name:
            continue
        length = len(chain.get_polymer())
        if length > best_len:
            best, best_len = chain, length
    if best is None:
        raise ValueError("structure has no polymer chain")
    return best


def _one_letter(chain: gemmi.Chain) -> tuple[str, list[gemmi.Residue]]:
    residues = list(chain.get_polymer())
    return "".join(r.name[-1] for r in residues), residues


def residue_map(
    scaffold_chain: gemmi.Chain, donor_chain: gemmi.Chain, *, min_block: int = 8
) -> dict[int, gemmi.Residue]:
    """Donor residue seqid -> scaffold residue, matched by sequence, not numbering.

    The deposited entries of this intron use at least three numbering schemes, so
    the correspondence is derived from the sequences themselves.
    """
    scaffold_seq, scaffold_res = _one_letter(scaffold_chain)
    donor_seq, donor_res = _one_letter(donor_chain)
    matcher = SequenceMatcher(None, scaffold_seq, donor_seq, autojunk=False)
    mapping: dict[int, gemmi.Residue] = {}
    for block in matcher.get_matching_blocks():
        if block.size < min_block:
            continue
        for offset in range(block.size):
            donor_residue = donor_res[block.b + offset]
            seqid = donor_residue.seqid.num
            if seqid is None:
                continue
            mapping[seqid] = scaffold_res[block.a + offset]
    return mapping


def _frame_pairs(
    donor_residues: list[gemmi.Residue], mapping: dict[int, gemmi.Residue]
) -> tuple[list[gemmi.Position], list[gemmi.Position]]:
    fixed: list[gemmi.Position] = []
    movable: list[gemmi.Position] = []
    for donor_residue in donor_residues:
        seqid = donor_residue.seqid.num
        scaffold_residue = mapping.get(seqid) if seqid is not None else None
        if scaffold_residue is None:
            continue
        for name in FRAME_ATOMS:
            donor_atom = donor_residue.find_atom(name, "*")
            scaffold_atom = scaffold_residue.find_atom(name, "*")
            if donor_atom is None or scaffold_atom is None:
                continue
            fixed.append(scaffold_atom.pos)
            movable.append(donor_atom.pos)
    return fixed, movable


def _solvent_residues(structure: gemmi.Structure) -> list[gemmi.Residue]:
    out: list[gemmi.Residue] = []
    for chain in structure[0]:
        for residue in chain:
            if residue.het_flag == "H":
                out.append(residue)
    return out


def transfer_solvent(
    donor_cif: Path,
    *,
    scaffold: gemmi.Structure,
    donor_id: str | None = None,
    local_radius_a: float = 12.0,
) -> tuple[list[SolventSite], DonorReport]:
    """Carry one donor's ordered solvent into the scaffold frame, site by site."""
    donor = gemmi.read_structure(str(donor_cif))
    donor.setup_entities()
    donor.remove_alternative_conformations()
    name = donor_id or donor_cif.name.split(".")[0].upper()

    scaffold_chain = polymer_chain(scaffold)
    donor_chain = polymer_chain(donor)
    mapping = residue_map(scaffold_chain, donor_chain)

    global_fit = gemmi.calculate_superposition(
        scaffold_chain.get_polymer(),
        donor_chain.get_polymer(),
        gemmi.PolymerType.Rna,
        gemmi.SupSelect.CaP,
    )

    donor_polymer = list(donor_chain.get_polymer())
    method = next((e.method for e in donor.meta.experiments), "")
    neighbor_search = gemmi.NeighborSearch(donor, 5.0).populate()

    sites: list[SolventSite] = []
    dropped: dict[str, int] = {}
    for residue in _solvent_residues(donor):
        species = SURROGATE_COMPONENTS.get(residue.name.upper())
        if species is None:
            dropped[residue.name.upper()] = dropped.get(residue.name.upper(), 0) + 1
            continue
        atom = next((a for a in residue if a.element != gemmi.Element("H")), None)
        if atom is None:
            continue
        near = [
            r
            for r in donor_polymer
            if any(a.pos.dist(atom.pos) <= local_radius_a for a in r)
        ]
        fixed, movable = _frame_pairs(near, mapping)
        if len(fixed) >= MIN_FRAME_ATOMS:
            fit = gemmi.superpose_positions(fixed, movable)
            transform, rmsd, n_atoms = fit.transform, fit.rmsd, len(fixed)
        else:
            transform, rmsd, n_atoms = global_fit.transform, global_fit.rmsd, global_fit.count
        if rmsd > MAX_FRAME_RMSD_A and len(fixed) >= MIN_FRAME_ATOMS:
            transform, rmsd, n_atoms = global_fit.transform, global_fit.rmsd, global_fit.count
        moved = gemmi.Position(*transform.apply(atom.pos).tolist())
        sites.append(
            SolventSite(
                species=species,
                x=moved.x,
                y=moved.y,
                z=moved.z,
                donor=name,
                donor_resolution=donor.resolution or None,
                donor_method=method,
                source_component=residue.name.upper(),
                b_iso=atom.b_iso or None,
                occupancy=atom.occ or None,
                frame_rmsd_a=round(float(rmsd), 3),
                frame_atoms=int(n_atoms),
            )
        )

    by_species: dict[str, int] = {}
    for site in sites:
        by_species[site.species] = by_species.get(site.species, 0) + 1
    report = DonorReport(
        donor=name,
        resolution=donor.resolution or None,
        method=method,
        n_sites=len(sites),
        n_by_species=by_species,
        n_dropped_components=dropped,
        global_rmsd_a=round(float(global_fit.rmsd), 3),
        matched_residues=len(mapping),
    )
    # NeighborSearch is held only to keep gemmi's arena alive during the loop.
    del neighbor_search
    return sites, report


__all__ = [
    "FRAME_ATOMS",
    "SURROGATE_COMPONENTS",
    "DonorReport",
    "SolventSite",
    "polymer_chain",
    "residue_map",
    "transfer_solvent",
]
