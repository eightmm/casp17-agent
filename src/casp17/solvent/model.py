"""Build the coordinate block of a solvent-prediction TS model.

The organizers hand out a template file that fixes chain id, residue numbering
and atom naming for the target (`target.cgi?target=<id>&view=template`, all
coordinates zeroed). Grafting onto that template rather than emitting our own
layout removes a whole class of format mismatches, so the builder walks the
template residue by residue and fills each atom from the first donor structure
that has it.

B-factors carry confidence, not thermal motion: for RNA atoms, how tightly the
donors agree at that residue; for solvent, the consensus score of the site.
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

import gemmi

from casp17.solvent.consensus import SolventCluster
from casp17.solvent.transfer import polymer_chain

_ONE_LETTER = {"A": "A", "C": "C", "G": "G", "U": "U", "T": "T"}


@dataclass(frozen=True)
class TemplateResidue:
    """One residue of the organizer template: what must be emitted, in order."""

    chain: str
    seqid: int
    name: str
    atoms: tuple[str, ...]


@dataclass(frozen=True)
class ScaffoldCoverage:
    """Which template residues a donor set could fill."""

    n_residues: int
    n_modelled: int
    donors_used: tuple[str, ...]
    missing_ranges: tuple[tuple[int, int], ...]
    per_donor: dict[str, int]


def load_template(path: Path) -> list[TemplateResidue]:
    """Parse the organizer-provided template PDB into ordered residues."""
    residues: dict[tuple[str, int, str], list[str]] = {}
    order: list[tuple[str, int, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        key = (line[21], int(line[22:26]), line[17:20].strip())
        if key not in residues:
            residues[key] = []
            order.append(key)
        residues[key].append(line[12:16].strip())
    if not order:
        raise ValueError(f"no coordinate records in template {path}")
    return [
        TemplateResidue(chain=k[0], seqid=k[1], name=k[2], atoms=tuple(residues[k]))
        for k in order
    ]


def _template_sequence(template: list[TemplateResidue]) -> str:
    return "".join(_ONE_LETTER.get(r.name[-1], "N") for r in template)


def align_donor(
    template: list[TemplateResidue], donor: gemmi.Structure, *, min_block: int = 8
) -> dict[int, gemmi.Residue]:
    """Template residue seqid -> donor residue, matched by sequence."""
    chain = polymer_chain(donor)
    donor_residues = list(chain.get_polymer())
    donor_seq = "".join(_ONE_LETTER.get(r.name[-1], "N") for r in donor_residues)
    matcher = SequenceMatcher(None, _template_sequence(template), donor_seq, autojunk=False)
    mapping: dict[int, gemmi.Residue] = {}
    for block in matcher.get_matching_blocks():
        if block.size < min_block:
            continue
        for offset in range(block.size):
            mapping[template[block.a + offset].seqid] = donor_residues[block.b + offset]
    return mapping


def _atom_line(
    *,
    record: str,
    serial: int,
    atom: str,
    resname: str,
    chain: str,
    seqid: int,
    pos: gemmi.Position,
    b_factor: float,
    element: str,
) -> str:
    # PDB columns 13-16: the element symbol occupies 13-14, so a two-letter
    # metal starts at column 13 while C/N/O/P names are shifted one right.
    if len(atom) >= 4:
        name = atom
    elif len(element) == 2 and atom.upper() == element.upper():
        name = f"{atom:<4}"
    else:
        name = f" {atom:<3}"
    return (
        f"{record:<6}{serial:>5} {name}{'':1}{resname:>3} {chain}{seqid:>4}    "
        f"{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}{1.00:6.2f}{b_factor:6.2f}"
        f"{'':10}{element:>2}"
    )


FRAME_ATOMS: tuple[str, ...] = ("P", "C1'", "C4'")
MIN_FRAME_ATOMS = 12


#: Residues either side of a splice that the donor is fitted on. Measured on R2386:
#: a whole-chain fit leaves the O3'-P bond at the splice stretched to 4.1 A, a 40-residue
#: window to 2.9 A, and a 6-residue window to 2.1 A (ideal 1.6 A).
JUNCTION_WINDOW = 6


def _donor_transform(
    primary: dict[int, gemmi.Residue],
    secondary: dict[int, gemmi.Residue],
    *,
    supplies: set[int] | None = None,
) -> gemmi.Transform:
    """Rigid transform putting a secondary donor into the primary donor's frame.

    Every donor is deposited in its own crystal or map frame, so coordinates
    cannot be copied across donors as-is — without this the residues taken from
    a second donor land hundreds of angstroms away from the chain they extend.

    A whole-chain fit still leaves a few angstroms of error wherever the two
    structures differ, which shows up as a broken backbone exactly at the splice.
    When ``supplies`` names the residues this donor will contribute, the fit is
    restricted to the shared residues flanking them, so the junction closes.
    """
    fixed: list[gemmi.Position] = []
    movable: list[gemmi.Position] = []
    window: set[int] | None = None
    if supplies:
        window = {
            seqid
            for seqid in primary
            if any(abs(seqid - s) <= JUNCTION_WINDOW for s in supplies)
        }
    for seqid, residue in secondary.items():
        target = primary.get(seqid)
        if target is None:
            continue
        if window is not None and seqid not in window:
            continue
        for name in FRAME_ATOMS:
            a = residue.find_atom(name, "*")
            b = target.find_atom(name, "*")
            if a is not None and b is not None:
                movable.append(a.pos)
                fixed.append(b.pos)
    if len(fixed) < MIN_FRAME_ATOMS:
        if window is not None:
            return _donor_transform(primary, secondary)
        raise ValueError(
            f"only {len(fixed)} shared backbone atoms; cannot place donor in the scaffold frame"
        )
    return gemmi.superpose_positions(fixed, movable).transform


def graft_scaffold(
    template: list[TemplateResidue], donors: list[tuple[str, gemmi.Structure]]
) -> tuple[str, ScaffoldCoverage]:
    """Fill the template from donors in priority order; returns the ATOM block.

    Donors are consulted in the order given, so the first entry should be the
    structure closest to the target's own experimental conditions and the rest
    should only extend its coverage. Later donors are superposed onto the first
    one's frame before their coordinates are used.
    """
    mappings = [(name, align_donor(template, structure)) for name, structure in donors]
    transforms: dict[str, gemmi.Transform] = {}
    if mappings:
        primary_name, primary_map = mappings[0]
        transforms[primary_name] = gemmi.Transform()
        claimed = set(primary_map)
        for name, mapping in mappings[1:]:
            supplies = set(mapping) - claimed
            transforms[name] = _donor_transform(primary_map, mapping, supplies=supplies)
            claimed |= set(mapping)
    positions_by_residue: dict[int, list[gemmi.Position]] = {}
    for name, mapping in mappings:
        transform = transforms[name]
        for seqid, residue in mapping.items():
            atom = residue.find_atom("C1'", "*") or next(iter(residue), None)
            if atom is not None:
                positions_by_residue.setdefault(seqid, []).append(
                    gemmi.Position(*transform.apply(atom.pos).tolist())
                )

    lines: list[str] = []
    serial = 0
    modelled = 0
    used: list[str] = []
    per_donor: dict[str, int] = {}
    missing: list[int] = []

    for entry in template:
        source: tuple[str, gemmi.Residue] | None = None
        for name, mapping in mappings:
            candidate = mapping.get(entry.seqid)
            if candidate is not None:
                source = (name, candidate)
                break
        if source is None:
            missing.append(entry.seqid)
            continue
        donor_name, residue = source
        transform = transforms[donor_name]
        spread = 0.0
        anchors = positions_by_residue.get(entry.seqid, [])
        if len(anchors) > 1:
            spread = max(anchors[0].dist(p) for p in anchors[1:])
        b_factor = max(20.0, min(99.0, 100.0 * (1.0 - spread / 4.0)))
        wrote_any = False
        for atom_name in entry.atoms:
            atom = residue.find_atom(atom_name, "*")
            if atom is None:
                continue
            serial += 1
            wrote_any = True
            lines.append(
                _atom_line(
                    record="ATOM",
                    serial=serial,
                    atom=atom_name,
                    resname=entry.name,
                    chain=entry.chain,
                    seqid=entry.seqid,
                    pos=gemmi.Position(*transform.apply(atom.pos).tolist()),
                    b_factor=b_factor,
                    element=atom.element.name.upper(),
                )
            )
        if wrote_any:
            modelled += 1
            per_donor[donor_name] = per_donor.get(donor_name, 0) + 1
            if donor_name not in used:
                used.append(donor_name)
        else:
            missing.append(entry.seqid)

    lines.append("TER")
    coverage = ScaffoldCoverage(
        n_residues=len(template),
        n_modelled=modelled,
        donors_used=tuple(used),
        missing_ranges=_contiguous_ranges(missing),
        per_donor=per_donor,
    )
    return "\n".join(lines) + "\n", coverage


def _contiguous_ranges(values: list[int]) -> tuple[tuple[int, int], ...]:
    if not values:
        return ()
    ordered = sorted(values)
    ranges: list[tuple[int, int]] = []
    start = previous = ordered[0]
    for value in ordered[1:]:
        if value == previous + 1:
            previous = value
            continue
        ranges.append((start, previous))
        start = previous = value
    ranges.append((start, previous))
    return tuple(ranges)


_SOLVENT_ELEMENT = {"MG": "MG", "K": "K", "NA": "NA", "HOH": "O"}
_SOLVENT_ATOM = {"MG": "MG", "K": "K", "NA": "NA", "HOH": "O"}


def render_solvent(
    clusters: list[SolventCluster],
    *,
    chain: str,
    first_seqid: int,
    max_score: float,
    start_serial: int = 0,
) -> str:
    """Render consensus solvent sites as HETATM records, best-scoring first."""
    lines: list[str] = []
    serial = start_serial
    seqid = first_seqid
    for cluster in sorted(clusters, key=lambda c: (-c.score, c.species)):
        serial += 1
        b_factor = max(20.0, min(99.0, 100.0 * cluster.score / max_score)) if max_score else 50.0
        lines.append(
            _atom_line(
                record="HETATM",
                serial=serial,
                atom=_SOLVENT_ATOM[cluster.species],
                resname=cluster.species,
                chain=chain,
                seqid=seqid,
                pos=gemmi.Position(cluster.x, cluster.y, cluster.z),
                b_factor=b_factor,
                element=_SOLVENT_ELEMENT[cluster.species],
            )
        )
        seqid += 1
    return "\n".join(lines) + ("\n" if lines else "")


__all__ = [
    "ScaffoldCoverage",
    "TemplateResidue",
    "align_donor",
    "graft_scaffold",
    "load_template",
    "render_solvent",
]
