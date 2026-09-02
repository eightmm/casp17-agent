"""Stage 5: pose consensus clustering by symmetry-corrected RMSD.

Per ``docs/casp16_notes.md`` takeaway #3, unsupervised consensus is the
strongest pose-ranking signal absent labels. We compute pairwise heavy-atom
RMSD across every surviving pose and run greedy single-linkage clustering with
a configurable cutoff (default 2 Å).

Cluster representatives = the pose with the lowest mean intra-cluster RMSD.
Cluster size is exposed because, empirically, larger clusters correlate with
correctness more reliably than any single-model confidence score.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from rdkit import Chem


@dataclass(frozen=True)
class PoseEntry:
    """One candidate pose entering Stage 5."""

    pose_id: str
    mol: Chem.Mol  # 3D RDKit Mol with ≥1 conformer
    source: str  # "boltz2" | "boltz2x" | "vina" | "diffdock" | "template_align" | ...
    plddt_pocket: float | None = None
    aux: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class Cluster:
    representative_id: str
    member_ids: tuple[str, ...]
    mean_rmsd_a: float
    sources: tuple[str, ...]


def _heavy_atom_indices(mol: Chem.Mol) -> list[int]:
    return [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() != 1]


_MAX_AUTOMORPHISMS = 64


def pairwise_rmsd(a: Chem.Mol, b: Chem.Mol) -> float:
    """Symmetry-corrected heavy-atom RMSD **without** superposition.

    CASP poses are already expressed in the receptor's frame, so any
    alignment-based RMSD (RDKit's ``GetBestRMS`` / ``CalcRMS``) would silently
    erase translational disagreement and collapse distinct binding modes into
    one cluster. We compute coordinates directly but try every graph
    automorphism of ``b`` against ``a`` (capped at :data:`_MAX_AUTOMORPHISMS`
    to bound runtime on highly symmetric scaffolds) and keep the minimum, so
    a 180°-flipped phenyl ring or symmetry-equivalent terminal methyls don't
    inflate the cluster RMSD.
    """
    a_h = Chem.RemoveHs(a)
    b_h = Chem.RemoveHs(b)
    if a_h.GetNumAtoms() == 0 or b_h.GetNumAtoms() == 0:
        return 0.0

    a_conf = a_h.GetConformer(0)
    b_conf = b_h.GetConformer(0)

    matches = a_h.GetSubstructMatches(b_h, uniquify=False, maxMatches=_MAX_AUTOMORPHISMS)
    if not matches:
        # Differing topology (protonation/tautomer drift). Compare in array
        # order with min length — same as the pre-symmetry behaviour.
        n = min(a_h.GetNumAtoms(), b_h.GetNumAtoms())
        sq = 0.0
        for i in range(n):
            ap = a_conf.GetAtomPosition(i)
            bp = b_conf.GetAtomPosition(i)
            sq += (ap.x - bp.x) ** 2 + (ap.y - bp.y) ** 2 + (ap.z - bp.z) ** 2
        return (sq / max(n, 1)) ** 0.5

    n = b_h.GetNumAtoms()
    best_sq = float("inf")
    for match in matches:
        sq = 0.0
        for j in range(n):
            ap = a_conf.GetAtomPosition(match[j])
            bp = b_conf.GetAtomPosition(j)
            sq += (ap.x - bp.x) ** 2 + (ap.y - bp.y) ** 2 + (ap.z - bp.z) ** 2
        if sq < best_sq:
            best_sq = sq
    return (best_sq / n) ** 0.5


def cluster_poses(poses: Sequence[PoseEntry], rmsd_cutoff_a: float = 2.0) -> list[Cluster]:
    """Greedy single-linkage cluster the poses; pick the medoid as representative."""
    n = len(poses)
    if n == 0:
        return []
    matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = pairwise_rmsd(poses[i].mol, poses[j].mol)
            matrix[i][j] = d
            matrix[j][i] = d

    used = [False] * n
    clusters: list[Cluster] = []
    for i in range(n):
        if used[i]:
            continue
        used[i] = True
        members: list[int] = [i]
        changed = True
        while changed:
            changed = False
            for j in range(n):
                if used[j]:
                    continue
                if any(matrix[j][m] <= rmsd_cutoff_a for m in members):
                    used[j] = True
                    members.append(j)
                    changed = True
        # Medoid: minimum mean intra-cluster RMSD.
        medoid_idx = min(
            members,
            key=lambda k: sum(matrix[k][m] for m in members if m != k) / max(1, len(members) - 1),
        )
        mean_rmsd = sum(matrix[medoid_idx][m] for m in members if m != medoid_idx) / max(
            1, len(members) - 1
        )
        clusters.append(
            Cluster(
                representative_id=poses[medoid_idx].pose_id,
                member_ids=tuple(poses[m].pose_id for m in members),
                mean_rmsd_a=mean_rmsd,
                sources=tuple(sorted({poses[m].source for m in members})),
            )
        )
    clusters.sort(key=lambda c: -len(c.member_ids))
    return clusters
