"""Turn transferred solvent sites into a ranked, chemically sane consensus shell.

A site that several independent structures place at the same spot is an ordered
site; one that appears once is usually a partially-occupied or model-dependent
water. Consensus across donors is therefore the confidence signal, weighted by
donor resolution, and every surviving site still has to make chemical sense
against the scaffold: no clash, and close enough to something to be held in place.
"""

from __future__ import annotations

from dataclasses import dataclass

import gemmi

from casp17.solvent.transfer import SolventSite

#: Merge radius per species. Ions are placed more precisely than waters and sit
#: in deeper wells, so they tolerate a tighter cluster.
MERGE_RADIUS_A: dict[str, float] = {"MG": 1.5, "K": 1.8, "NA": 1.8, "HOH": 1.4}

#: (clash below, unsupported beyond) against scaffold heavy atoms.
CONTACT_LIMITS_A: dict[str, tuple[float, float]] = {
    "MG": (1.8, 6.0),
    "K": (2.2, 6.0),
    "NA": (2.0, 6.0),
    "HOH": (2.2, 4.0),
}

#: Minimum separation between two kept sites, per unordered species pair. These are
#: coordination distances, not exclusion radii: a water in the octahedral shell of
#: Mg2+ sits 2.07 A from it, so a single global cut-off deletes exactly the ordered
#: waters this target is about. Ion-ion pairs get the opposite treatment — two metals
#: never sit within 3 A, so anything closer is one site modelled twice.
PAIR_SEPARATION_A: dict[tuple[str, str], float] = {
    ("HOH", "MG"): 1.9,
    ("HOH", "NA"): 2.2,
    ("HOH", "K"): 2.4,
    ("HOH", "HOH"): 2.4,
}

#: Separation for two ionic sites, whatever the species.
ION_SEPARATION_A = 3.0

#: Species treated as ions rather than water.
IONS: frozenset[str] = frozenset({"MG", "K", "NA"})

#: A water beyond its scaffold-contact limit is still supported if it falls within
#: this distance of an already-kept site (second hydration shell).
NETWORK_SUPPORT_A = 3.5


def min_separation_a(first: str, second: str) -> float:
    """Closest two kept sites of these species may sit before one is a duplicate."""
    if first in IONS and second in IONS:
        return ION_SEPARATION_A
    return PAIR_SEPARATION_A.get((first, second)) or PAIR_SEPARATION_A.get(
        (second, first), 2.4
    )


@dataclass(frozen=True)
class SolventCluster:
    """One predicted solvent position and the evidence behind it."""

    species: str
    x: float
    y: float
    z: float
    donors: tuple[str, ...]
    n_members: int
    score: float
    spread_a: float
    nearest_contact_a: float
    nearest_residue: int = 0

    @property
    def n_donors(self) -> int:
        return len(self.donors)

    def to_record(self) -> dict[str, object]:
        return {
            "species": self.species,
            "xyz": [round(self.x, 3), round(self.y, 3), round(self.z, 3)],
            "donors": list(self.donors),
            "n_donors": self.n_donors,
            "n_members": self.n_members,
            "score": round(self.score, 4),
            "spread_a": round(self.spread_a, 3),
            "nearest_contact_a": round(self.nearest_contact_a, 3),
            "nearest_residue": self.nearest_residue,
        }


#: Prior on a donor family solved by a method other than the target's.
#: Measured on R2386: the two cryoEM donors agree with each other on 20 of 21
#: Mg sites but with the best X-ray donors on only 5-9, so the two methods place
#: this intron's ions differently and a cross-method donor is weaker evidence
#: about a cryoEM target than its resolution alone suggests.
CROSS_METHOD_PRIOR = 0.6


def _method_family(method: str) -> str:
    """Coarse experiment family; anything unrecognised is its own family."""
    upper = method.upper()
    if "ELECTRON" in upper or upper.startswith("EM"):
        return "EM"
    if "RAY" in upper:
        return "XRAY"
    return upper.strip()


def donor_weight(resolution: float | None) -> float:
    """Confidence weight of one donor's solvent model, from its resolution.

    Ordered-solvent modelling degrades fast with resolution: at 2.5 A waters are
    real density peaks, by 3.5 A most are inference. Linear ramp over that range,
    floored so a low-resolution donor still counts for corroboration.
    """
    if resolution is None:
        return 0.4
    if resolution <= 2.5:
        return 1.0
    if resolution >= 3.5:
        return 0.3
    return 1.0 - 0.7 * (resolution - 2.5)


def family_priors(sites: list[SolventSite], target_method: str | None) -> dict[str, float]:
    """Prior on each experiment family present in the pool."""
    families = {_method_family(site.donor_method) for site in sites}
    if not target_method:
        return dict.fromkeys(families, 1.0)
    target = _method_family(target_method)
    return {f: (1.0 if f == target else CROSS_METHOD_PRIOR) for f in families}


def _family_totals(sites: list[SolventSite]) -> dict[str, float]:
    """Total donor weight available in each family, for normalising vote shares."""
    seen: dict[str, dict[str, float]] = {}
    for site in sites:
        family = _method_family(site.donor_method)
        seen.setdefault(family, {})[site.donor] = donor_weight(site.donor_resolution)
    return {family: sum(weights.values()) for family, weights in seen.items()}


def cluster_sites(
    sites: list[SolventSite],
    *,
    merge_radius_a: dict[str, float] | None = None,
    target_method: str | None = None,
) -> list[SolventCluster]:
    """Greedy single-link clustering per species, heaviest donor first.

    A cluster's score is the sum over experiment families of that family's prior
    times the share of the family's donor weight that supports the site. Scoring
    by *share* rather than by raw weight is what keeps a numerous family from
    outvoting a small one on count alone: this donor set has 26 crystal
    structures and 4 cryoEM ones, and measured against a held-out cryoEM donor
    the raw-sum consensus recovered 9 of its 21 Mg where the single best cryoEM
    donor recovered 19 — the crystal majority was ranking its own positions
    above the cryoEM ones and then excluding them as overlaps.
    """
    radii = merge_radius_a or MERGE_RADIUS_A
    clusters: list[SolventCluster] = []
    by_species: dict[str, list[SolventSite]] = {}
    priors = family_priors(sites, target_method)
    totals = _family_totals(sites)

    def weight(site: SolventSite) -> float:
        family = _method_family(site.donor_method)
        return donor_weight(site.donor_resolution) * priors.get(family, 1.0)

    for site in sites:
        by_species.setdefault(site.species, []).append(site)

    for species, group in by_species.items():
        radius = radii.get(species, 1.5)
        ordered = sorted(group, key=lambda s: -weight(s))
        taken: list[bool] = [False] * len(ordered)
        for i, seed in enumerate(ordered):
            if taken[i]:
                continue
            members = [seed]
            taken[i] = True
            for j in range(i + 1, len(ordered)):
                if taken[j]:
                    continue
                other = ordered[j]
                if seed.position.dist(other.position) <= radius:
                    members.append(other)
                    taken[j] = True
            weight_by_donor: dict[str, float] = {}
            support: dict[str, dict[str, float]] = {}
            for member in members:
                weight_by_donor[member.donor] = max(
                    weight_by_donor.get(member.donor, 0.0), weight(member)
                )
                family = _method_family(member.donor_method)
                support.setdefault(family, {})[member.donor] = donor_weight(
                    member.donor_resolution
                )
            score = sum(
                priors.get(family, 1.0) * sum(weights.values()) / totals[family]
                for family, weights in support.items()
                if totals.get(family)
            )
            cx = sum(m.x for m in members) / len(members)
            cy = sum(m.y for m in members) / len(members)
            cz = sum(m.z for m in members) / len(members)
            centre = gemmi.Position(cx, cy, cz)
            spread = max(centre.dist(m.position) for m in members)
            clusters.append(
                SolventCluster(
                    species=species,
                    x=cx,
                    y=cy,
                    z=cz,
                    donors=tuple(sorted(weight_by_donor)),
                    n_members=len(members),
                    score=score,
                    spread_a=spread,
                    nearest_contact_a=float("nan"),
                )
            )
    return sorted(clusters, key=lambda c: (-c.score, c.species))


@dataclass(frozen=True)
class FilterResult:
    """Sites that survived the geometry filter, plus the ones it displaced.

    ``runners_up`` are the sites dropped for sitting too close to a better-scored
    one. They are not noise: they are the position a different set of donors put
    the same solvent at, which is exactly what an alternate location is, so they
    make a genuinely different submission rather than a reshuffle of the same
    list.
    """

    kept: list[SolventCluster]
    rejected: dict[str, int]
    runners_up: list[SolventCluster]

    def __iter__(self):  # type: ignore[no-untyped-def]
        """Unpack as ``kept, rejected`` so existing call sites keep working."""
        return iter((self.kept, self.rejected))


def _scaffold_atoms(scaffold: gemmi.Structure) -> list[tuple[gemmi.Position, int]]:
    return [
        (atom.pos, int(residue.seqid.num or 0))
        for chain in scaffold[0]
        for residue in chain
        if residue.het_flag != "H"
        for atom in residue
        if atom.element != gemmi.Element("H")
    ]


def apply_geometry_filter(
    clusters: list[SolventCluster],
    scaffold: gemmi.Structure,
    *,
    contact_limits_a: dict[str, tuple[float, float]] | None = None,
    network_support_a: float = NETWORK_SUPPORT_A,
) -> FilterResult:
    """Drop clashing, floating, or duplicated sites; annotate contact and residue.

    Support is decided in two passes. A site that contacts the scaffold is kept
    outright; one that does not is held back and admitted only if it turns out to
    hydrogen-bond to a site that was kept, which is what a second-shell water does.
    """
    limits = contact_limits_a or CONTACT_LIMITS_A
    scaffold_atoms = _scaffold_atoms(scaffold)
    rejected: dict[str, int] = {"clash": 0, "unsupported": 0, "overlap": 0}
    runners_up: list[SolventCluster] = []

    annotated: list[tuple[SolventCluster, float]] = []
    for cluster in clusters:
        position = gemmi.Position(cluster.x, cluster.y, cluster.z)
        nearest, seqid = min(
            ((position.dist(p), num) for p, num in scaffold_atoms), key=lambda t: t[0]
        )
        clash_below, support_beyond = limits.get(cluster.species, (2.2, 5.0))
        if nearest < clash_below:
            rejected["clash"] += 1
            continue
        annotated.append(
            (
                SolventCluster(
                    species=cluster.species,
                    x=cluster.x,
                    y=cluster.y,
                    z=cluster.z,
                    donors=cluster.donors,
                    n_members=cluster.n_members,
                    score=cluster.score,
                    spread_a=cluster.spread_a,
                    nearest_contact_a=nearest,
                    nearest_residue=seqid,
                ),
                support_beyond,
            )
        )

    def _too_close(cluster: SolventCluster, kept: list[SolventCluster]) -> bool:
        position = gemmi.Position(cluster.x, cluster.y, cluster.z)
        return any(
            position.dist(gemmi.Position(k.x, k.y, k.z))
            < min_separation_a(cluster.species, k.species)
            for k in kept
        )

    kept: list[SolventCluster] = []
    deferred: list[SolventCluster] = []
    for cluster, support_beyond in sorted(annotated, key=lambda t: -t[0].score):
        if _too_close(cluster, kept):
            rejected["overlap"] += 1
            runners_up.append(cluster)
            continue
        if cluster.nearest_contact_a > support_beyond:
            deferred.append(cluster)
            continue
        kept.append(cluster)

    for cluster in deferred:
        position = gemmi.Position(cluster.x, cluster.y, cluster.z)
        if any(
            position.dist(gemmi.Position(k.x, k.y, k.z)) <= network_support_a for k in kept
        ):
            kept.append(cluster)
        else:
            rejected["unsupported"] += 1
    return FilterResult(kept=kept, rejected=rejected, runners_up=runners_up)


def filter_with_alternates(
    clusters: list[SolventCluster],
    scaffold: gemmi.Structure,
    *,
    tiers: int = 3,
    contact_limits_a: dict[str, tuple[float, float]] | None = None,
    network_support_a: float = NETWORK_SUPPORT_A,
) -> tuple[list[SolventCluster], list[SolventCluster]]:
    """Kept sites, plus the alternate positions the separation rule displaced.

    The separation cut-offs are the distances at which two solvent atoms cannot
    both be real *in one structure*. Our candidate positions carry roughly an
    angstrom of transfer error, so two candidates 2 A apart are often two
    distinct ordered sites seen through that error rather than one site counted
    twice, and dropping the lower-scored one throws away a real position.

    Leave-one-donor-out over seven held-out donors, scoring the same 500-site
    budget: 245 hits with no alternates, 323 with one round, 340 with two, 342
    with three. It saturates at two extra rounds, which is the default. Each
    round is re-filtered against the scaffold, so an alternate is still a
    chemically placed site — it just is not mutually exclusive with the one that
    displaced it.
    """
    result = apply_geometry_filter(
        clusters,
        scaffold,
        contact_limits_a=contact_limits_a,
        network_support_a=network_support_a,
    )
    alternates: list[SolventCluster] = []
    pending = result.runners_up
    for _ in range(max(0, tiers - 1)):
        if not pending:
            break
        round_result = apply_geometry_filter(
            pending,
            scaffold,
            contact_limits_a=contact_limits_a,
            network_support_a=network_support_a,
        )
        alternates.extend(round_result.kept)
        pending = round_result.runners_up
    return result.kept, alternates


__all__ = [
    "CONTACT_LIMITS_A",
    "IONS",
    "ION_SEPARATION_A",
    "MERGE_RADIUS_A",
    "NETWORK_SUPPORT_A",
    "PAIR_SEPARATION_A",
    "FilterResult",
    "SolventCluster",
    "apply_geometry_filter",
    "cluster_sites",
    "donor_weight",
    "filter_with_alternates",
    "min_separation_a",
]
