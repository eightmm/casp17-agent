"""Solvent transfer, consensus, and TS coordinate rendering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import gemmi
import pytest

from casp17.solvent.consensus import (
    SolventCluster,
    apply_geometry_filter,
    cluster_sites,
    donor_weight,
    filter_with_alternates,
    min_separation_a,
)
from casp17.solvent.model import load_template, render_solvent
from casp17.solvent.select import (
    compose_models,
    expand_ranges,
    parse_ranges,
    rank_sites,
)
from casp17.solvent.transfer import SURROGATE_COMPONENTS, SolventSite


@dataclass(frozen=True)
class _Cluster:
    species: str
    x: float
    y: float
    z: float
    donors: tuple[str, ...]
    n_members: int
    score: float
    spread_a: float = 0.0
    nearest_contact_a: float = 3.0

    @property
    def n_donors(self) -> int:
        return len(self.donors)


def _site(
    species: str,
    x: float,
    donor: str,
    resolution: float,
    method: str = "X-RAY DIFFRACTION",
) -> SolventSite:
    return SolventSite(
        species=species,
        x=x,
        y=0.0,
        z=0.0,
        donor=donor,
        donor_resolution=resolution,
        donor_method=method,
        source_component=species,
        b_iso=30.0,
        occupancy=1.0,
        frame_rmsd_a=0.4,
        frame_atoms=30,
    )


def test_surrogate_map_folds_congeners_onto_predicted_species() -> None:
    assert SURROGATE_COMPONENTS["TL"] == "K"
    assert SURROGATE_COMPONENTS["RB"] == "K"
    assert SURROGATE_COMPONENTS["CA"] == "MG"
    assert "EPE" not in SURROGATE_COMPONENTS
    assert "SPM" not in SURROGATE_COMPONENTS


def test_donor_weight_falls_with_resolution() -> None:
    assert donor_weight(2.0) == 1.0
    assert donor_weight(3.5) == pytest.approx(0.3)
    assert donor_weight(3.0) == pytest.approx(0.65)
    assert donor_weight(None) == 0.4
    assert donor_weight(2.9) > donor_weight(3.2)


def test_cluster_merges_nearby_sites_and_counts_distinct_donors() -> None:
    sites = [
        _site("MG", 0.0, "AAAA", 2.5),
        _site("MG", 0.4, "BBBB", 2.6),
        _site("MG", 0.8, "AAAA", 2.5),
        _site("MG", 9.0, "CCCC", 3.0),
    ]
    clusters = cluster_sites(sites)
    assert len(clusters) == 2
    merged = max(clusters, key=lambda c: c.n_members)
    assert merged.n_members == 3
    assert merged.n_donors == 2  # the repeat donor is counted once
    # Score is the family's share of supporting donor weight, not a raw sum, so
    # a numerous donor family cannot outvote a small one on count alone.
    total = donor_weight(2.5) + donor_weight(2.6) + donor_weight(3.0)
    assert merged.score == pytest.approx((donor_weight(2.5) + donor_weight(2.6)) / total)


def test_method_prior_lets_a_small_matching_family_outrank_a_large_one() -> None:
    # Four crystal donors agree on one site; a single cryoEM donor sees another.
    # Against a cryoEM target the cryoEM site must rank first even though it is
    # outnumbered 4 to 1 — the failure mode measured on R2386's Mg sites.
    sites = [
        *(_site("MG", 0.0, f"X{i}", 2.6) for i in range(4)),
        _site("MG", 9.0, "EMEM", 2.6, "ELECTRON MICROSCOPY"),
    ]
    plain = cluster_sites(sites)
    assert max(plain, key=lambda c: c.score).x == pytest.approx(0.0)

    prioritized = cluster_sites(sites, target_method="ELECTRON MICROSCOPY")
    assert max(prioritized, key=lambda c: c.score).x == pytest.approx(9.0)


def test_cluster_keeps_species_apart() -> None:
    clusters = cluster_sites([_site("MG", 0.0, "AAAA", 2.5), _site("K", 0.1, "BBBB", 2.5)])
    assert {c.species for c in clusters} == {"MG", "K"}


def _scaffold() -> gemmi.Structure:
    block = "\n".join(
        [
            "ATOM      1  P     G 0   1       0.000   0.000   0.000  1.00 50.00           P",
            "ATOM      2  OP1   G 0   1       6.000   0.000   0.000  1.00 50.00           O",
            "TER",
        ]
    )
    structure = gemmi.read_pdb_string(block)
    structure.setup_entities()
    return structure


def test_geometry_filter_drops_clashes_unsupported_and_overlaps() -> None:
    clusters = [
        _Cluster("MG", 2.0, 0.0, 0.0, ("A", "B"), 2, 2.0),  # kept: 2.0 A from P
        _Cluster("MG", 0.5, 0.0, 0.0, ("A",), 1, 1.0),  # clash: 0.5 A from P
        _Cluster("HOH", 40.0, 0.0, 0.0, ("A",), 1, 1.0),  # unsupported
        _Cluster("HOH", 3.5, 0.0, 0.0, ("A",), 1, 0.5),  # overlaps the kept Mg
    ]
    kept, rejected = apply_geometry_filter(clusters, _scaffold())
    assert [c.score for c in kept] == [2.0]
    assert rejected == {"clash": 1, "unsupported": 1, "overlap": 1}
    assert kept[0].nearest_contact_a == pytest.approx(2.0)


def test_render_solvent_emits_pdb_columns_best_first() -> None:
    text = render_solvent(
        [
            _Cluster("HOH", 1.0, 2.0, 3.0, ("A",), 1, 0.5),
            _Cluster("MG", 4.0, 5.0, 6.0, ("A", "B"), 2, 2.0),
        ],
        chain="0",
        first_seqid=418,
        max_score=2.0,
    )
    lines = text.splitlines()
    assert lines[0].startswith("HETATM")
    assert lines[0][17:20].strip() == "MG"  # highest score first
    assert lines[0][12:16] == "MG  "  # two-letter element starts at column 13
    assert lines[0][21] == "0"
    assert lines[0][22:26].strip() == "418"
    assert lines[0][76:78].strip() == "MG"
    assert lines[1][12:16] == " O  "
    assert float(lines[1][60:66]) < float(lines[0][60:66])


def test_load_template_reads_organizer_layout(tmp_path: Path) -> None:
    path = tmp_path / "template.pdb"
    path.write_text(
        "REMARK Template for target W2386\n"
        "MODEL        1\n"
        "ATOM      1  P     G 0   1       0.000   0.000   0.000  1.00  0.00           P\n"
        "ATOM      2  OP1   G 0   1       0.000   0.000   0.000  1.00  0.00           O\n"
        "ATOM      3  P     U 0   2       0.000   0.000   0.000  1.00  0.00           P\n",
        encoding="utf-8",
    )
    entries = load_template(path)
    assert [e.seqid for e in entries] == [1, 2]
    assert entries[0].atoms == ("P", "OP1")
    assert entries[0].chain == "0"
    assert entries[1].name == "U"


def test_min_separation_follows_coordination_distance() -> None:
    # A water in the octahedral shell of Mg2+ sits at 2.07 A and must survive.
    assert min_separation_a("HOH", "MG") < 2.07 < min_separation_a("HOH", "K")
    assert min_separation_a("MG", "HOH") == min_separation_a("HOH", "MG")
    assert min_separation_a("MG", "K") == 3.0  # two metals never coordinate each other
    assert min_separation_a("HOH", "HOH") == 2.4


def test_geometry_filter_keeps_the_magnesium_hydration_shell() -> None:
    clusters = [
        _Cluster("MG", 2.0, 0.0, 0.0, ("A", "B"), 2, 2.0),
        _Cluster("HOH", 2.0, 2.07, 0.0, ("A",), 1, 0.5),  # inner-sphere water
    ]
    kept, rejected = apply_geometry_filter(clusters, _scaffold())
    assert {c.species for c in kept} == {"MG", "HOH"}
    assert rejected["overlap"] == 0


def test_geometry_filter_admits_second_shell_via_network_support() -> None:
    clusters = [
        _Cluster("MG", 3.0, 1.0, 0.0, ("A", "B"), 2, 2.0),
        # 5.0 A from every scaffold atom, so only the kept Mg holds it in place.
        _Cluster("HOH", 3.0, 4.0, 0.0, ("A",), 1, 0.5),
    ]
    kept, rejected = apply_geometry_filter(clusters, _scaffold())
    assert len(kept) == 2
    assert rejected["unsupported"] == 0
    assert kept[-1].species == "HOH"


def test_parse_ranges_expands_inclusive_bounds() -> None:
    assert parse_ranges("6-7,56-60") == ((6, 7), (56, 60))
    assert parse_ranges("12") == ((12, 12),)
    assert expand_ranges(((6, 7), (10, 10))) == frozenset({6, 7, 10})


def _cluster(species: str, score: float, residue: int) -> SolventCluster:
    return SolventCluster(
        species=species,
        x=float(residue),
        y=0.0,
        z=0.0,
        donors=("A",),
        n_members=1,
        score=score,
        spread_a=0.0,
        nearest_contact_a=3.0,
        nearest_residue=residue,
    )


def test_rank_sites_puts_assessed_region_before_ignored_region() -> None:
    ranked = rank_sites(
        [_cluster("MG", 9.0, 400), _cluster("HOH", 0.1, 10)], frozenset({400})
    )
    assert [c.nearest_residue for c in ranked] == [10, 400]


def test_every_model_fills_the_budget() -> None:
    # A model short of the organizers' 500 has its maximum score scaled down by
    # the shortfall, so no variant may trade size for purity.
    pool = [_cluster("MG", 5.0, i) for i in range(1, 21)]
    pool += [_cluster("HOH", 1.0, i) for i in range(21, 221)]
    models = compose_models(pool, budget=100, non_core=frozenset())
    assert all(len(m.sites) == 100 for m in models)


def test_short_alternate_pools_are_padded_to_the_budget() -> None:
    pool = [_cluster("MG", 5.0, i) for i in range(1, 21)]
    alt = [_cluster("K", 4.0, i) for i in range(100, 103)]
    models = compose_models(pool, budget=10, alternates=[("3G78", alt)])
    assert [m.label for m in models[-1:]] == ["3G78"]
    assert len(models[-1].sites) == 10
    assert models[-1].counts() == {"K": 3, "MG": 7}  # its own shell first, then filler


def test_alternate_positions_lead_the_first_model_and_fill_from_consensus() -> None:
    pool = [_cluster("HOH", 5.0 - i / 100, i) for i in range(1, 21)]
    displaced = [_cluster("MG", 0.1, 500 + i) for i in range(3)]
    models = compose_models(pool, budget=10, non_core=frozenset(), alternate_positions=displaced)
    assert models[0].counts() == {"MG": 3, "HOH": 7}  # displaced first, then consensus
    assert models[-1].counts() == {"HOH": 10}  # the conservative model excludes them
    assert all(len(m.sites) == 10 for m in models)


def test_filter_with_alternates_returns_successive_displaced_rounds() -> None:
    clusters = [
        _Cluster("HOH", 2.5, 0.0, 0.0, ("A", "B", "C"), 3, 3.0),
        _Cluster("HOH", 3.0, 0.0, 0.0, ("A", "B"), 2, 2.0),  # displaced by the first
        _Cluster("HOH", 3.5, 0.0, 0.0, ("A",), 1, 1.0),  # displaced by the second
    ]
    kept, alternates = filter_with_alternates(clusters, _scaffold(), tiers=2)
    assert [round(c.x, 1) for c in kept] == [2.5]
    assert [round(c.x, 1) for c in alternates] == [3.0]
    # The default runs another round, so the site displaced twice comes back too.
    _, deeper = filter_with_alternates(clusters, _scaffold())
    assert [round(c.x, 1) for c in deeper] == [3.0, 3.5]


def test_geometry_filter_hands_back_the_sites_it_displaced() -> None:
    # The loser of an overlap is where another donor set put the same solvent,
    # so it is returned for use as an alternate-position model rather than lost.
    clusters = [
        _Cluster("MG", 2.0, 0.0, 0.0, ("A", "B"), 2, 2.0),
        _Cluster("HOH", 3.5, 0.0, 0.0, ("A",), 1, 0.5),  # overlaps the kept Mg
    ]
    result = apply_geometry_filter(clusters, _scaffold())
    assert result.rejected["overlap"] == 1
    assert [c.species for c in result.runners_up] == ["HOH"]
    kept, rejected = result  # still unpacks for callers that only want the pair
    assert [c.species for c in kept] == ["MG"]
    assert rejected["overlap"] == 1


def test_load_template_rejects_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.pdb"
    path.write_text("REMARK nothing here\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_template(path)
