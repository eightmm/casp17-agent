"""Cross-ligand affinity ranking for ligand-series targets (gap 4).

Takes per-ligand ensemble Kd values (from ``score.affinity.ensemble_kd``) and
assigns integer ``lr`` ranks (1 = strongest binder). Deterministic tie-break:
Kd ascending then ligand_index ascending.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class LigandScreenInput(BaseModel):
    """Per-ligand input carrying the best-pose ensemble Kd."""

    ligand_index: int
    kd_nm: float = Field(..., gt=0)
    confidence: float | None = None  # pose confidence score, if available


class LigandRank(BaseModel):
    """Per-ligand ranking result."""

    ligand_index: int
    lr: int = Field(..., ge=1)  # 1 = highest affinity (smallest Kd)
    kd_nm: float


def rank_ligands(per_ligand: dict[int, LigandScreenInput]) -> list[LigandRank]:
    """Rank ligands by ascending Kd; tie-break by ascending ligand_index.

    Returns one :class:`LigandRank` per entry, sorted by ``lr`` ascending.
    """
    if not per_ligand:
        return []
    ordered = sorted(per_ligand.values(), key=lambda s: (s.kd_nm, s.ligand_index))
    return [
        LigandRank(ligand_index=item.ligand_index, lr=rank, kd_nm=item.kd_nm)
        for rank, item in enumerate(ordered, start=1)
    ]
