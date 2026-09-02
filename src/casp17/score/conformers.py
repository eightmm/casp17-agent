"""Split a pose set into distinct receptor conformations.

CASP "Ensmbl" ligand targets (T2451, T2463, T2464) are crystallised in two
distinct conformations and accept ten models: five for conformation 1 and five
for conformation 2. Ranking alone cannot express that — the top-10 by score are
usually ten variants of whichever conformation the cofolders preferred — so the
receptor conformations have to be clustered explicitly.

Clustering runs on CA coordinates of *confidently predicted* residues only.
Picking "the residues that move most" instead looks reasonable and is a trap:
disordered termini move by 10-20 A between samples and swamp any real domain
motion, so a naive spread-ranked mask clusters tail noise. Cofolders already
mark those regions with low pLDDT (written into the receptor B-factor column),
which is the signal used here.

The pLDDT floor is 80 rather than 70 for a measured reason. On 40 T2412 pose
receptors (an ordinary single-conformation target, so the expected answer is
"not bimodal"), a 70 floor let one N-terminal residue at pLDDT 71 through; it
flaps 18.9 A between samples and single-handedly produced inter=1.35 A against
intra=0.77/0.63, i.e. a false bimodal verdict. At 80 and above the same pose set
reports inter 0.29-0.35 A against intra 0.22-0.36 A (separation ~1.0), the
correct negative. A genuine conformational switch is modelled *confidently* in
both states, so raising the floor costs real signal nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

CaKey = tuple[str, int]

DEFAULT_MIN_PLDDT = 80.0


@dataclass(frozen=True)
class ReceptorCa:
    """CA coordinates plus per-residue pLDDT for one receptor model."""

    coords: dict[CaKey, np.ndarray]
    plddt: dict[CaKey, float]


@dataclass(frozen=True)
class ConformerSplit:
    """Result of partitioning pose receptors into conformations."""

    labels: dict[str, int]  # pose_id -> 0-based conformation index
    sizes: tuple[int, ...]
    medoids: tuple[str, ...]  # representative pose_id per conformation
    inter_rmsd: float  # RMSD between the two medoids over the mask
    mean_intra_rmsd: tuple[float, ...]
    n_mask_residues: int
    divergent_residues: tuple[tuple[CaKey, float], ...]  # top movers, medoid-vs-medoid

    @property
    def separation(self) -> float:
        """Inter-cluster RMSD divided by the widest intra-cluster spread."""
        widest = max(self.mean_intra_rmsd) if self.mean_intra_rmsd else 0.0
        if widest <= 1e-9:
            return float("inf") if self.inter_rmsd > 0 else 0.0
        return self.inter_rmsd / widest

    def is_bimodal(
        self, *, min_separation: float = 1.5, min_inter_rmsd: float = 1.0
    ) -> bool:
        """True when the clusters are a real pair of conformations.

        Two independent bars, because either alone is fooled:

        - *separation* (relative): any k=2 clustering splits a single blob in
          two, so the gap between clusters must exceed their own width.
        - *inter_rmsd* (absolute): a tight pose set can clear the ratio on a
          sub-angstrom gap. T2412 — an ordinary single-conformation target —
          splits at inter=0.66 A with separation 1.70, which passes the ratio
          and is nowhere near a crystallographic conformation change. Distinct
          deposited conformations of the same protein differ by >1 A CA RMSD.
        """
        return self.separation >= min_separation and self.inter_rmsd >= min_inter_rmsd


def read_receptor_ca(pdb_path: Path) -> ReceptorCa:
    """Parse CA coordinates and pLDDT (B-factor column) from a receptor PDB."""
    coords: dict[CaKey, np.ndarray] = {}
    plddt: dict[CaKey, float] = {}
    for line in pdb_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("ATOM") or line[12:16].strip() != "CA":
            continue
        chain = line[21].strip() or "A"
        try:
            key = (chain, int(line[22:26]))
            xyz = np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                dtype=float,
            )
            b = float(line[60:66])
        except ValueError:
            continue
        if key in coords:  # altloc / duplicate: first wins
            continue
        coords[key] = xyz
        plddt[key] = b
    return ReceptorCa(coords=coords, plddt=plddt)


def kabsch_rmsd(p: np.ndarray, q: np.ndarray) -> float:
    """Optimal-superposition RMSD between two equal-length coordinate sets."""
    return float(np.sqrt((superposed_deviation(p, q) ** 2).mean()))


def superposed_deviation(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Per-point distance after optimally superposing ``p`` onto ``q``."""
    pc = p - p.mean(axis=0)
    qc = q - q.mean(axis=0)
    v, _s, w = np.linalg.svd(pc.T @ qc)
    d = np.sign(np.linalg.det(v @ w))
    rot = v @ np.diag([1.0, 1.0, d]) @ w
    return np.asarray(np.sqrt(((pc @ rot - qc) ** 2).sum(axis=1)), dtype=float)


def confident_residue_mask(
    models: list[ReceptorCa],
    keys: list[CaKey],
    *,
    min_plddt: float = DEFAULT_MIN_PLDDT,
    min_residues: int = 30,
) -> list[CaKey]:
    """Keep residues whose median pLDDT across the pose set clears ``min_plddt``.

    Falls back to the full key set when the filter would leave too little to
    superpose on, so a uniformly low-confidence target still yields a result
    (flagged by the caller via the separation statistic rather than silently).
    """
    picked = [
        k
        for k in keys
        if float(np.median([m.plddt[k] for m in models])) >= min_plddt
    ]
    return picked if len(picked) >= min_residues else keys


def pairwise_rmsd(models: list[ReceptorCa], keys: list[CaKey]) -> np.ndarray:
    """Symmetric pairwise Kabsch RMSD matrix over ``keys``."""
    mats = [np.array([m.coords[k] for k in keys]) for m in models]
    n = len(mats)
    out = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            out[i, j] = out[j, i] = kabsch_rmsd(mats[i], mats[j])
    return out


def split_conformations(
    receptors: dict[str, Path],
    *,
    n_conformations: int = 2,
    min_plddt: float = DEFAULT_MIN_PLDDT,
) -> ConformerSplit:
    """Cluster pose receptors into ``n_conformations`` groups by CA geometry.

    ``receptors`` maps pose_id to its receptor PDB. Only residues present in
    every receptor are compared, so poses built on different residue ranges are
    never superposed on mismatched atoms.
    """
    if len(receptors) < n_conformations:
        raise ValueError(
            f"need at least {n_conformations} receptors to split; got {len(receptors)}"
        )
    pose_ids = sorted(receptors)
    models = [read_receptor_ca(receptors[p]) for p in pose_ids]
    common: set[CaKey] = set(models[0].coords)
    for m in models[1:]:
        common &= set(m.coords)
    if not common:
        raise ValueError("receptors share no common CA residues")

    mask = confident_residue_mask(models, sorted(common), min_plddt=min_plddt)
    dist = pairwise_rmsd(models, mask)
    # average linkage: robust to the uneven cluster sizes a cofolder pool produces
    tree = linkage(squareform(dist, checks=False), method="average")
    raw = fcluster(tree, t=n_conformations, criterion="maxclust")

    # Relabel so conformation 0 is the largest cluster — model numbers 1-5 should
    # carry the better-sampled conformation.
    order = sorted(set(raw), key=lambda c: (-int((raw == c).sum()), int(c)))
    remap = {c: i for i, c in enumerate(order)}
    labels = {pid: remap[int(c)] for pid, c in zip(pose_ids, raw, strict=True)}

    sizes: list[int] = []
    medoids: list[str] = []
    mean_intra: list[float] = []
    for conf in range(len(order)):
        idx = [i for i, p in enumerate(pose_ids) if labels[p] == conf]
        sizes.append(len(idx))
        sub = dist[np.ix_(idx, idx)]
        medoids.append(pose_ids[idx[int(sub.sum(axis=1).argmin())]])
        mean_intra.append(
            float(sub[np.triu_indices(len(idx), k=1)].mean()) if len(idx) > 1 else 0.0
        )

    mi = [pose_ids.index(m) for m in medoids]
    inter = float(dist[mi[0], mi[1]]) if len(mi) > 1 else 0.0

    a = np.array([models[mi[0]].coords[k] for k in mask])
    b = np.array([models[mi[1]].coords[k] for k in mask]) if len(mi) > 1 else a
    dev = superposed_deviation(a, b)
    top = sorted(zip(mask, dev, strict=True), key=lambda kv: -kv[1])[:15]

    return ConformerSplit(
        labels=labels,
        sizes=tuple(sizes),
        medoids=tuple(medoids),
        inter_rmsd=inter,
        mean_intra_rmsd=tuple(mean_intra),
        n_mask_residues=len(mask),
        divergent_residues=tuple((k, float(d)) for k, d in top),
    )
