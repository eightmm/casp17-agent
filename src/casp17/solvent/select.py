"""Compose the five submitted solvent models out of one pool of scored sites.

The organizers set 500 ligands as a hard target on R2386 and scale a model's
maximum score by how far short of it the model falls: 300 ligands caps that
model at 60% of what it could have earned (message board, 2026-08-14). A
precision-first model that submits only the ions is therefore worthless no
matter how right it is, so every model here fills the budget and the five
differ in *which* 500 they choose rather than in how many.

Sites nearest a residue the assessors declared non-core are not scored at all,
so they are ranked last and only fill the budget once every core site is in.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from casp17.solvent.consensus import IONS, SolventCluster

#: CASP-numbered residues (PDB 9C6I numbering + 5) whose neighbouring ligands the
#: R2386 assessors will ignore. Announced on the message board, 2026-08-07.
R2386_NON_CORE = (
    (6, 7),
    (56, 60),
    (86, 106),
    (167, 173),
    (206, 220),
    (276, 287),
    (309, 320),
    (335, 357),
    (394, 417),
)

#: Ligands per model requested by the organizers.
DEFAULT_BUDGET = 500


@dataclass(frozen=True)
class SolventModel:
    """One submitted model: an ordered site list and why it was chosen."""

    label: str
    sites: tuple[SolventCluster, ...]

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for site in self.sites:
            out[site.species] = out.get(site.species, 0) + 1
        return out


def expand_ranges(ranges: tuple[tuple[int, int], ...]) -> frozenset[int]:
    """Inclusive residue ranges -> the set of residue numbers they cover."""
    return frozenset(n for lo, hi in ranges for n in range(lo, hi + 1))


def parse_ranges(text: str) -> tuple[tuple[int, int], ...]:
    """Parse ``6-7,56-60,394-417`` into inclusive range pairs."""
    out: list[tuple[int, int]] = []
    for token in text.replace(";", ",").split(","):
        token = token.strip()
        if not token:
            continue
        lo, _, hi = token.partition("-")
        out.append((int(lo), int(hi or lo)))
    return tuple(out)


def rank_sites(
    clusters: list[SolventCluster], non_core: frozenset[int]
) -> list[SolventCluster]:
    """Best first: scored region before ignored region, then consensus score."""
    return sorted(
        clusters,
        key=lambda c: (c.nearest_residue in non_core, -c.score, c.species, c.x),
    )


def rank_by_donor_count(
    clusters: list[SolventCluster], non_core: frozenset[int]
) -> list[SolventCluster]:
    """Best first by how many distinct donors saw the site, score breaking ties.

    A different confidence proxy than the weighted score: it asks how broadly a
    site is corroborated rather than how good the structures that saw it were.
    The two orderings agree at the top and diverge in the tail, which is exactly
    the part of the ranking the budget decides.
    """
    return sorted(
        clusters,
        key=lambda c: (c.nearest_residue in non_core, -c.n_donors, -c.score, c.species, c.x),
    )


def _ion_first(ranked: list[SolventCluster], budget: int) -> tuple[SolventCluster, ...]:
    """Every ion in rank order, then waters in rank order, capped at budget."""
    ions = [c for c in ranked if c.species in IONS]
    waters = [c for c in ranked if c.species not in IONS]
    return tuple((ions + waters)[:budget])


def _fill(
    primary: list[SolventCluster], filler: list[SolventCluster], budget: int
) -> tuple[SolventCluster, ...]:
    """``primary`` first, topped up from ``filler`` until the budget is met.

    An alternative ranking built from one donor cannot reach 500 sites on its
    own, and a short model is scored down in proportion, so the remainder comes
    from the consensus ranking rather than being left empty.
    """
    out = list(primary[:budget])
    seen = {(round(c.x, 3), round(c.y, 3), round(c.z, 3), c.species) for c in out}
    for cluster in filler:
        if len(out) >= budget:
            break
        key = (round(cluster.x, 3), round(cluster.y, 3), round(cluster.z, 3), cluster.species)
        if key not in seen:
            seen.add(key)
            out.append(cluster)
    return tuple(out)


def compose_models(
    kept: list[SolventCluster],
    *,
    budget: int = DEFAULT_BUDGET,
    non_core: frozenset[int] = frozenset(),
    alternate_positions: Sequence[SolventCluster] = (),
    alternates: Sequence[tuple[str, list[SolventCluster]]] = (),
) -> list[SolventModel]:
    """Full-budget models that differ in which sites they rank highest.

    ``alternate_positions`` are the placements the separation rule displaced;
    filling the budget from them first measures 340 hits against seven held-out
    donors where the plain consensus top 500 measures 245. The rest are
    ``alternates`` —
    whole alternative rankings such as a different scoring prior or one donor's
    shell, taken in the order given and padded from the merged ranking so each
    still reaches the budget.

    Reordering the same pool buys almost nothing when the pool is barely larger
    than the budget: ranking R2386's 537 sites by donor count instead of by
    weighted score picked the identical 500. Only a differently-sourced pool
    makes a model that can win where the others lose.
    """
    ranked = rank_sites(kept, non_core)
    extra = list(alternate_positions)
    dense = rank_sites(kept + extra, non_core)
    models = [
        SolventModel(
            f"alternate positions first, consensus fill, top {budget}",
            _fill(rank_sites(extra, non_core), ranked, budget),
        )
        if extra
        else SolventModel(f"consensus, core-first, top {budget}", tuple(ranked[:budget])),
        SolventModel(
            f"consensus and alternate positions merged by score, top {budget}",
            tuple(dense[:budget]),
        ),
        # The conservative reading, kept in case the assessors penalise a dense
        # submission: mutually exclusive sites only, no alternate positions.
        SolventModel(f"consensus only, core-first, top {budget}", tuple(ranked[:budget])),
    ]
    for label, pool in alternates:
        if pool:
            # Already in the order its author intended — re-ranking one by score
            # here collapsed the no-prior model onto the merged one.
            models.append(SolventModel(label, _fill(list(pool), dense, budget)))
    seen: set[tuple[tuple[float, float, float, str], ...]] = set()
    out: list[SolventModel] = []
    for model in models:
        if not model.sites:
            continue
        key = tuple(sorted((c.x, c.y, c.z, c.species) for c in model.sites))
        if key in seen:  # a duplicate wastes a slot the organizers score separately
            continue
        seen.add(key)
        out.append(model)
    return out


__all__ = [
    "DEFAULT_BUDGET",
    "R2386_NON_CORE",
    "SolventModel",
    "compose_models",
    "expand_ranges",
    "parse_ranges",
    "rank_by_donor_count",
    "rank_sites",
]
