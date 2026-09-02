"""Pocket-localised pLDDT extraction.

Cofolders (Boltz / Chai / Protenix) write per-atom pLDDT into the B-factor
column of their CIF/PDB output. The global complex_plddt mean is dominated by
loop regions far from the binding site and can stay confident even when the
pocket itself is hallucinated. Stage-7 ranking benefits more from a pocket-only
mean — residues within ``radius_a`` Å of any ligand heavy atom — because that
reflects the local quality of the actual prediction the ranker is grading.

The receptor PDBs we read here come from :func:`casp17.fold.extract.extract_cofolded_pose`
which propagates ``b_iso`` from the cofold CIF, so B-factor == pLDDT * 100.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from rdkit import Chem


@dataclass(frozen=True)
class PocketResiduePlddt:
    """Per-residue pocket pLDDT row (chain id, residue number, plddt in [0, 1])."""

    chain_id: str
    resi: int
    plddt: float


@dataclass(frozen=True)
class PocketPlddt:
    """Mean pLDDT over residues within ``radius_a`` Å of any ligand heavy atom."""

    mean_plddt: float  # in [0, 1]
    n_residues: int
    radius_a: float
    residues: tuple[PocketResiduePlddt, ...] = ()  # per-residue detail, sorted


def _ligand_heavy_coords(sdf_path: Path) -> list[tuple[float, float, float]]:
    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False)
    mol = next((m for m in suppl if m is not None), None)
    if mol is None or mol.GetNumConformers() == 0:
        return []
    conf = mol.GetConformer(0)
    coords: list[tuple[float, float, float]] = []
    for atom in mol.GetAtoms():  # type: ignore[no-untyped-call]
        if atom.GetAtomicNum() == 1:
            continue
        pos = conf.GetAtomPosition(atom.GetIdx())
        coords.append((pos.x, pos.y, pos.z))
    return coords


@dataclass(frozen=True)
class _AtomRow:
    chain_id: str
    resi: int
    icode: str
    x: float
    y: float
    z: float
    bfactor: float


def _parse_atom_records(pdb_text: str) -> list[_AtomRow]:
    out: list[_AtomRow] = []
    for raw in pdb_text.splitlines():
        if not raw.startswith("ATOM"):
            continue
        if len(raw) < 66:
            continue
        element = raw[76:78].strip() if len(raw) >= 78 else raw[12:14].strip()
        if element == "H":
            continue
        try:
            x = float(raw[30:38])
            y = float(raw[38:46])
            z = float(raw[46:54])
            b = float(raw[60:66])
        except ValueError:
            continue
        chain = raw[21:22]
        try:
            resi = int(raw[22:26])
        except ValueError:
            continue
        icode = raw[26:27]
        out.append(_AtomRow(chain, resi, icode, x, y, z, b))
    return out


def _min_sq_distance(
    point: tuple[float, float, float], targets: Iterable[tuple[float, float, float]]
) -> float:
    best = float("inf")
    px, py, pz = point
    for tx, ty, tz in targets:
        dx, dy, dz = px - tx, py - ty, pz - tz
        d = dx * dx + dy * dy + dz * dz
        if d < best:
            best = d
    return best


def compute_pocket_plddt(
    receptor_pdb: Path, ligand_sdf: Path, *, radius_a: float = 5.0
) -> PocketPlddt | None:
    """Mean per-residue pLDDT over residues within ``radius_a`` of the ligand.

    Returns ``None`` when the receptor or ligand can't be parsed, or when no
    residues fall inside the cutoff (so the caller can choose whether to fall
    back to global pLDDT or treat the pose as suspicious).
    """
    if not receptor_pdb.is_file() or not ligand_sdf.is_file():
        return None
    ligand_coords = _ligand_heavy_coords(ligand_sdf)
    if not ligand_coords:
        return None
    atoms = _parse_atom_records(receptor_pdb.read_text(encoding="utf-8"))
    if not atoms:
        return None

    cutoff_sq = radius_a * radius_a
    per_residue_b: dict[tuple[str, int, str], list[float]] = {}
    pocket_keys: set[tuple[str, int, str]] = set()
    for row in atoms:
        key = (row.chain_id, row.resi, row.icode)
        per_residue_b.setdefault(key, []).append(row.bfactor)
        if key in pocket_keys:
            continue
        if _min_sq_distance((row.x, row.y, row.z), ligand_coords) <= cutoff_sq:
            pocket_keys.add(key)

    if not pocket_keys:
        return None

    rows: list[PocketResiduePlddt] = []
    for key in sorted(pocket_keys):
        bs = per_residue_b.get(key, [])
        if not bs:
            continue
        chain, resi, _icode = key
        residue_plddt = max(0.0, min(1.0, (sum(bs) / len(bs)) / 100.0))
        rows.append(PocketResiduePlddt(chain_id=chain, resi=resi, plddt=residue_plddt))
    if not rows:
        return None
    mean_plddt = sum(r.plddt for r in rows) / len(rows)
    return PocketPlddt(
        mean_plddt=mean_plddt,
        n_residues=len(rows),
        radius_a=radius_a,
        residues=tuple(rows),
    )


__all__ = ["PocketPlddt", "PocketResiduePlddt", "compute_pocket_plddt"]
