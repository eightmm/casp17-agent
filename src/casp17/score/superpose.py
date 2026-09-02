"""Cross-source consensus needs every pose in the same coordinate frame.

Lane A (cofold) defines the canonical frame: the predicted receptor's
coordinates. Lane B poses are anchored on a holo PDB receptor, which sits in a
different frame; before clustering with Lane A poses we have to superpose the
holo receptor onto the predicted receptor and apply the same rigid transform
to the bound ligand.

We do the superposition with gemmi's Kabsch implementation over CA atoms of
matched residues. Matching is done by sequence: we take the longest common
contiguous run between predicted and template polymer sequences. This is a
deliberately simple heuristic — for distant homologs the alignment will be
imperfect, but the consensus stage tolerates noisy alignments because the
RMSD cutoff is lax (2-3 A).
"""

from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import gemmi
from rdkit import Chem
from rdkit.Geometry import Point3D


@dataclass(frozen=True)
class RigidTransform:
    """4x4 rigid transform expressed as ``rotation @ x + translation``."""

    rotation: tuple[tuple[float, float, float], ...]  # 3x3
    translation: tuple[float, float, float]
    rmsd: float
    n_atoms: int

    def apply(self, point: tuple[float, float, float]) -> tuple[float, float, float]:
        r = self.rotation
        x = r[0][0] * point[0] + r[0][1] * point[1] + r[0][2] * point[2] + self.translation[0]
        y = r[1][0] * point[0] + r[1][1] * point[1] + r[1][2] * point[2] + self.translation[1]
        z = r[2][0] * point[0] + r[2][1] * point[1] + r[2][2] * point[2] + self.translation[2]
        return (x, y, z)


def _find_ca(residue: gemmi.Residue) -> gemmi.Atom | None:
    """Locate the CA atom regardless of altloc convention; tolerant of gemmi versions."""
    for atom in residue:
        if atom.name == "CA" and atom.element.name == "C":
            return atom
    return None


def _residues_with_ca(structure: gemmi.Structure) -> list[gemmi.Residue]:
    out: list[gemmi.Residue] = []
    for model in structure:
        for chain in model:
            for residue in chain:
                if residue.het_flag and residue.het_flag != "A":
                    continue
                if _find_ca(residue) is not None:
                    out.append(residue)
        break
    return out


_THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",  # selenomethionine: treat as Met for alignment
}


def _three_letter_to_one(name: str) -> str:
    return _THREE_TO_ONE.get(name.upper(), "X")


def _sequence_for(residues: list[gemmi.Residue]) -> str:
    return "".join(_three_letter_to_one(r.name) for r in residues)


def _longest_common_substring(a: str, b: str) -> tuple[int, int, int]:
    """Return ``(start_in_a, start_in_b, length)`` of the longest contiguous match.

    O(len(a)*len(b)) DP — fine for protein-length strings (a few hundred each).
    """
    if not a or not b:
        return (0, 0, 0)
    table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    best = 0
    best_a = 0
    best_b = 0
    for i in range(1, len(a) + 1):
        ai = a[i - 1]
        row = table[i]
        prev = table[i - 1]
        for j in range(1, len(b) + 1):
            if ai == b[j - 1]:
                row[j] = prev[j - 1] + 1
                if row[j] > best:
                    best = row[j]
                    best_a = i - best
                    best_b = j - best
    return (best_a, best_b, best)


def _ca_coords(
    residues: list[gemmi.Residue], start: int, length: int
) -> list[tuple[float, float, float]]:
    out: list[tuple[float, float, float]] = []
    for r in residues[start : start + length]:
        atom = _find_ca(r)
        if atom is None:
            continue
        out.append((atom.pos.x, atom.pos.y, atom.pos.z))
    return out


def _kabsch(
    src: list[tuple[float, float, float]],
    dst: list[tuple[float, float, float]],
) -> RigidTransform:
    """Compute a rigid transform mapping src onto dst via SVD (Kabsch)."""
    import numpy as np

    if len(src) != len(dst) or len(src) < 3:
        raise ValueError(f"need ≥3 paired atoms; got {len(src)} vs {len(dst)}")
    src_a = np.asarray(src, dtype=float)
    dst_a = np.asarray(dst, dtype=float)
    src_c = src_a.mean(axis=0)
    dst_c = dst_a.mean(axis=0)
    src_centered = src_a - src_c
    dst_centered = dst_a - dst_c
    h = src_centered.T @ dst_centered
    u, _s, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    correction = np.diag([1.0, 1.0, d])
    rot = vt.T @ correction @ u.T
    trans = dst_c - rot @ src_c
    transformed = (rot @ src_centered.T).T + dst_c
    diff = transformed - dst_a
    rmsd = float(np.sqrt((diff * diff).sum(axis=1).mean()))
    rot_tuple = tuple(
        (float(row[0]), float(row[1]), float(row[2])) for row in rot
    )
    trans_tuple = (float(trans[0]), float(trans[1]), float(trans[2]))
    return RigidTransform(
        rotation=rot_tuple,
        translation=trans_tuple,
        rmsd=rmsd,
        n_atoms=len(src),
    )


def superpose_receptors(
    src_pdb: Path | str, dst_pdb: Path | str, *, min_run: int = 5
) -> RigidTransform:
    """Compute a rigid transform mapping ``src_pdb`` onto ``dst_pdb`` (CA-only Kabsch).

    ``min_run`` is the minimum longest-common contiguous residue run required.
    The default (5) suits same-protein copies; raise it (e.g. 20) to reject a
    coincidental short match between unrelated proteins — a ligand-similarity
    template shares only a handful of residues by chance and must not be trusted.
    """
    src_struct = gemmi.read_pdb_string(_read_text(src_pdb))
    dst_struct = gemmi.read_pdb_string(_read_text(dst_pdb))
    src_residues = _residues_with_ca(src_struct)
    dst_residues = _residues_with_ca(dst_struct)
    src_seq = _sequence_for(src_residues)
    dst_seq = _sequence_for(dst_residues)
    a0, b0, length = _longest_common_substring(src_seq, dst_seq)
    if length < min_run:
        raise ValueError(
            f"superpose: longest common run is only {length} residues (need {min_run})"
        )
    src_ca = _ca_coords(src_residues, a0, length)
    dst_ca = _ca_coords(dst_residues, b0, length)
    return _kabsch(src_ca, dst_ca)


def superpose_receptors_pocket(
    src_pdb: Path | str,
    dst_pdb: Path | str,
    *,
    pocket_centroid_dst: tuple[float, float, float],
    pocket_radius_a: float = 12.0,
) -> RigidTransform:
    """Pocket-local CA-Kabsch refinement.

    Uses only CA atoms whose **destination** position lies within
    ``pocket_radius_a`` of ``pocket_centroid_dst``. This catches the failure
    mode where a global CA alignment is excellent on average but rotated
    around the pocket. Falls back to :func:`superpose_receptors` whenever
    fewer than 5 residues survive the cutoff.
    """
    src_struct = gemmi.read_pdb_string(_read_text(src_pdb))
    dst_struct = gemmi.read_pdb_string(_read_text(dst_pdb))
    src_residues = _residues_with_ca(src_struct)
    dst_residues = _residues_with_ca(dst_struct)
    src_seq = _sequence_for(src_residues)
    dst_seq = _sequence_for(dst_residues)
    a0, b0, length = _longest_common_substring(src_seq, dst_seq)
    if length < 5:
        raise ValueError(
            f"superpose: longest common run is only {length} residues — too short"
        )

    cx, cy, cz = pocket_centroid_dst
    cutoff_sq = pocket_radius_a * pocket_radius_a
    src_pts: list[tuple[float, float, float]] = []
    dst_pts: list[tuple[float, float, float]] = []
    for k in range(length):
        src_r = src_residues[a0 + k]
        dst_r = dst_residues[b0 + k]
        src_ca = _find_ca(src_r)
        dst_ca = _find_ca(dst_r)
        if src_ca is None or dst_ca is None:
            continue
        dx, dy, dz = dst_ca.pos.x - cx, dst_ca.pos.y - cy, dst_ca.pos.z - cz
        if dx * dx + dy * dy + dz * dz > cutoff_sq:
            continue
        src_pts.append((src_ca.pos.x, src_ca.pos.y, src_ca.pos.z))
        dst_pts.append((dst_ca.pos.x, dst_ca.pos.y, dst_ca.pos.z))

    if len(src_pts) < 5:
        return superpose_receptors(src_pdb, dst_pdb)
    return _kabsch(src_pts, dst_pts)


def _read_text(path: Path | str) -> str:
    p = Path(path)
    return p.read_text(encoding="utf-8")


def transform_mol(mol: Chem.Mol, transform: RigidTransform) -> Chem.Mol:
    """Return a copy of ``mol`` whose conformer 0 has been rigidly transformed."""
    if mol.GetNumConformers() == 0:
        return mol
    out = Chem.Mol(mol)
    conf = out.GetConformer(0)
    for idx in range(out.GetNumAtoms()):
        pos = conf.GetAtomPosition(idx)
        new = transform.apply((pos.x, pos.y, pos.z))
        conf.SetAtomPosition(idx, Point3D(*new))
    return out


def transform_pdb_block(pdb_text: str, transform: RigidTransform) -> str:
    """Apply a rigid transform to every ATOM/HETATM coordinate in a PDB block."""
    out = StringIO()
    for raw in pdb_text.splitlines():
        if raw.startswith(("ATOM", "HETATM")) and len(raw) >= 54:
            try:
                x = float(raw[30:38])
                y = float(raw[38:46])
                z = float(raw[46:54])
            except ValueError:
                out.write(raw + "\n")
                continue
            nx, ny, nz = transform.apply((x, y, z))
            out.write(raw[:30] + f"{nx:8.3f}{ny:8.3f}{nz:8.3f}" + raw[54:] + "\n")
        else:
            out.write(raw + "\n")
    return out.getvalue()


__all__ = [
    "RigidTransform",
    "superpose_receptors",
    "superpose_receptors_pocket",
    "transform_mol",
    "transform_pdb_block",
]
