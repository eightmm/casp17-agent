"""Stage 6: cluster-rep ranker.

Combines three calibrated signals into a final ``LSCORE`` per pose:

- ``z_consensus`` — cluster size (members across sources), normalized
- ``z_ranker``    — placeholder GNN-ranker probability (TODO: GNINA backend)
- ``z_plddt``     — cofolding pLDDT inside the binding pocket

Until the GNINA / trained ranker lands, ``z_ranker`` defaults to 0.5 (no signal)
and the formula reduces to ``0.6·consensus + 0.1·plddt + 0.15`` — clusters with
many members and a confident receptor still get a high LSCORE without us
hand-waving a fake ML score into existence.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import exp

from casp17.score.consensus import Cluster


@dataclass(frozen=True)
class RankerWeights:
    consensus: float = 0.60
    ranker: float = 0.30
    plddt_pocket: float = 0.10
    # Within ``consensus``: 70% raw cluster size, 30% source diversity.
    # Source diversity rewards clusters whose members come from multiple lanes
    # (Lane A cofold + Lane B template + Lane C dock); a single-lane cluster
    # gets 0 here, two distinct sources gets 0.5, three or more gets 1.0.
    consensus_size_weight: float = 0.70
    consensus_diversity_weight: float = 0.30


@dataclass(frozen=True)
class RankedPose:
    pose_id: str
    cluster_size: int
    sources: tuple[str, ...]
    consensus_score: float
    ranker_score: float
    plddt_pocket: float
    lscore: float
    n_distinct_sources: int = 0

    def to_record(self) -> dict[str, object]:
        return {
            "pose_id": self.pose_id,
            "cluster_size": self.cluster_size,
            "sources": list(self.sources),
            "n_distinct_sources": self.n_distinct_sources,
            "consensus_score": round(self.consensus_score, 4),
            "ranker_score": round(self.ranker_score, 4),
            "plddt_pocket": round(self.plddt_pocket, 4),
            "lscore": round(self.lscore, 4),
        }


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + exp(-x))


def _coerce_unit(v: float | None, fallback: float) -> float:
    """Normalize ranker / pLDDT inputs to a finite [0, 1] float.

    Upstream scorers occasionally hand us NaN (degenerate poses) or numbers
    outside the expected range. NaN propagates into the sigmoid and produces
    NaN LSCOREs, which the LG validator rejects mid-submission. Coerce any
    invalid input to ``fallback`` (the placeholder default the original code
    used via ``dict.get(..., 0.5)``).
    """
    from math import isfinite

    if v is None:
        return fallback
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return fallback
    if not isfinite(fv):
        return fallback
    if fv < 0.0:
        return 0.0
    if fv > 1.0:
        return 1.0
    return fv


# Map per-source labels to the originating lane so cross-lane agreement is
# rewarded at the right granularity (Boltz + Chai both being Lane A is not
# considered "diversity").
_SOURCE_TO_LANE: dict[str, str] = {
    "boltz2": "A",
    "boltz2x": "A",
    "chai1": "A",
    "protenix": "A",
    "template_align": "B",
    "vina": "C",
    "diffdock": "C",
    "autodock_gpu": "C",
    "autodock_reactive": "C",
    "gnina_flex": "D",
}


def _distinct_lanes(sources: Sequence[str]) -> int:
    return len({_SOURCE_TO_LANE.get(s, s) for s in sources})


def rank_clusters(
    clusters: Sequence[Cluster],
    *,
    plddt_pocket_by_pose: dict[str, float] | None = None,
    ranker_score_by_pose: dict[str, float] | None = None,
    weights: RankerWeights = RankerWeights(),
) -> list[RankedPose]:
    """Score every cluster representative; sort descending by ``lscore``."""
    if not clusters:
        return []
    largest = max(len(c.member_ids) for c in clusters) or 1
    pl_lookup = plddt_pocket_by_pose or {}
    rk_lookup = ranker_score_by_pose or {}

    ranked: list[RankedPose] = []
    for cl in clusters:
        size_norm = len(cl.member_ids) / largest
        n_lanes = _distinct_lanes(cl.sources)
        diversity = min(1.0, max(0.0, (n_lanes - 1) / 2.0))  # 1 lane = 0, 3+ = 1
        consensus = (
            weights.consensus_size_weight * size_norm
            + weights.consensus_diversity_weight * diversity
        )
        ranker = _coerce_unit(rk_lookup.get(cl.representative_id), 0.5)
        plddt = _coerce_unit(pl_lookup.get(cl.representative_id), 0.5)
        z = weights.consensus * consensus + weights.ranker * ranker + weights.plddt_pocket * plddt
        lscore = _sigmoid(4.0 * (z - 0.5))  # squash into [0, 1]
        ranked.append(
            RankedPose(
                pose_id=cl.representative_id,
                cluster_size=len(cl.member_ids),
                sources=cl.sources,
                consensus_score=consensus,
                ranker_score=ranker,
                plddt_pocket=plddt,
                lscore=lscore,
                n_distinct_sources=n_lanes,
            )
        )
    ranked.sort(key=lambda r: -r.lscore)
    return ranked
