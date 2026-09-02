"""Unit tests for Stages 4-7 scoring modules."""

from __future__ import annotations

from math import isclose, log10

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

from casp17.score.affinity import (
    AffinitySource,
    boltz_log10_ic50_to_kd_nm,
    ensemble_kd,
    vina_to_kd_nm,
)
from casp17.score.consensus import PoseEntry, cluster_poses, pairwise_rmsd
from casp17.score.posebusters import filter_valid, run_posebusters
from casp17.score.ranker import RankerWeights, rank_clusters


def _embed(smi: str, seed: int = 1) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smi)
    assert mol is not None
    mol = Chem.AddHs(mol)
    cid = AllChem.EmbedMolecule(mol, randomSeed=seed)  # type: ignore[no-untyped-call]
    assert cid >= 0
    return mol


def _shifted_copy(mol: Chem.Mol, dx: float = 50.0) -> Chem.Mol:
    """Return a deep copy with every atom translated by ``dx`` along x.

    Translating in space gives a guaranteed-different RMSD, which makes the
    clustering tests deterministic regardless of RDKit ETKDG seed quirks.
    """
    out = Chem.Mol(mol)
    conf = out.GetConformer(0)
    for i in range(out.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, Point3D(p.x + dx, p.y, p.z))
    return out


# ---------- PoseBusters fallback path ----------


def test_quality_score_handles_missing_raw() -> None:
    from casp17.score.posebusters import PoseBustersReport

    rep = PoseBustersReport(pose_id="x", passed_structural=True, soft_warnings=())
    assert rep.quality_score == 1.0


def test_quality_score_counts_failed_checks() -> None:
    from casp17.score.posebusters import PoseBustersReport

    raw = {
        "valences": True,
        "atom_clashes": True,
        "bond_lengths": False,
        "extra_signal": True,
    }
    rep = PoseBustersReport(
        pose_id="x", passed_structural=False, soft_warnings=(), raw=raw
    )
    assert rep.quality_score == 0.75


def test_run_posebusters_falls_back_when_lib_missing(tmp_path) -> None:
    receptor = tmp_path / "rec.pdb"
    receptor.write_text("ATOM  1\n", encoding="utf-8")
    sdfs = [(f"pose_{i}", tmp_path / f"l{i}.sdf") for i in range(2)]
    for _, p in sdfs:
        p.write_text("dummy\n", encoding="utf-8")

    reports = run_posebusters(receptor_pdb=receptor, ligand_sdfs=sdfs)
    assert {r.pose_id for r in reports} == {"pose_0", "pose_1"}
    # In the fallback path PoseBusters is absent, so every pose is "valid".
    assert all(r.is_valid for r in reports)
    # Soft warning surfaces the missing dependency.
    assert all("posebusters-not-installed" in r.soft_warnings for r in reports)
    assert filter_valid(reports) == reports


# ---------- Consensus clustering ----------


def test_pairwise_rmsd_self_is_zero() -> None:
    a = _embed("CCO", seed=1)
    rmsd = pairwise_rmsd(a, a)
    assert rmsd < 1e-6


def test_cluster_poses_groups_identical_seeds() -> None:
    base = _embed("CCO", seed=1)
    a = Chem.Mol(base)  # deep copy of the base conformer
    b = Chem.Mol(base)  # same coordinates as `a`
    far = _shifted_copy(base, dx=50.0)  # 50 A away — guaranteed separate cluster
    poses = [
        PoseEntry(pose_id="a", mol=a, source="boltz2"),
        PoseEntry(pose_id="b", mol=b, source="vina"),
        PoseEntry(pose_id="far", mol=far, source="diffdock"),
    ]
    clusters = cluster_poses(poses, rmsd_cutoff_a=0.5)
    sizes = sorted(len(c.member_ids) for c in clusters)
    assert sizes == [1, 2]


def test_cluster_poses_returns_empty_on_no_input() -> None:
    assert cluster_poses([]) == []


# ---------- Ranker ----------


def test_rank_clusters_largest_cluster_wins() -> None:
    base = _embed("CCO", seed=1)
    a = Chem.Mol(base)
    b = Chem.Mol(base)
    c = Chem.Mol(base)
    far = _shifted_copy(base, dx=50.0)
    poses = [
        PoseEntry(pose_id="a", mol=a, source="boltz2"),
        PoseEntry(pose_id="b", mol=b, source="boltz2x"),
        PoseEntry(pose_id="c", mol=c, source="vina"),
        PoseEntry(pose_id="far", mol=far, source="diffdock"),
    ]
    clusters = cluster_poses(poses, rmsd_cutoff_a=0.5)
    assert len(clusters) == 2
    ranked = rank_clusters(clusters, plddt_pocket_by_pose={"a": 0.9, "far": 0.4})
    assert ranked[0].cluster_size > 1
    assert 0.0 < ranked[0].lscore <= 1.0
    assert ranked[0].lscore > ranked[-1].lscore


def test_ranker_weights_default_sums_to_one() -> None:
    w = RankerWeights()
    assert isclose(w.consensus + w.ranker + w.plddt_pocket, 1.0, abs_tol=1e-9)
    assert isclose(
        w.consensus_size_weight + w.consensus_diversity_weight, 1.0, abs_tol=1e-9
    )


def test_rank_clusters_rewards_lane_diversity() -> None:
    """A 2-pose cluster spanning Lane A + B + C should beat a 2-pose Lane-A-only cluster."""
    base = _embed("CCO", seed=1)
    same_a = Chem.Mol(base)
    same_b = Chem.Mol(base)
    diverse_a = _shifted_copy(base, dx=50.0)
    diverse_b = _shifted_copy(base, dx=50.0)
    diverse_c = _shifted_copy(base, dx=50.0)
    poses = [
        PoseEntry(pose_id="a1", mol=same_a, source="boltz2"),
        PoseEntry(pose_id="a2", mol=same_b, source="chai1"),  # both Lane A
        PoseEntry(pose_id="d1", mol=diverse_a, source="boltz2"),  # Lane A
        PoseEntry(pose_id="d2", mol=diverse_b, source="template_align"),  # Lane B
        PoseEntry(pose_id="d3", mol=diverse_c, source="vina"),  # Lane C
    ]
    clusters = cluster_poses(poses, rmsd_cutoff_a=0.5)
    ranked = rank_clusters(clusters)
    # Two clusters: same-coords {a1, a2} and far-coords {d1, d2, d3}.
    # Equal raw size norm 2/3 vs 3/3, but diverse cluster gets diversity boost
    # AND larger size, so it should rank above the same-Lane-A cluster.
    diverse = next(r for r in ranked if "d1" in r.sources or any(s == "vina" for s in r.sources))
    same = next(r for r in ranked if r is not diverse)
    assert diverse.n_distinct_sources > same.n_distinct_sources
    assert diverse.lscore > same.lscore


# ---------- Affinity ensemble ----------


def test_ensemble_kd_log_space_mean_equals_geometric_mean() -> None:
    sources = [
        AffinitySource(source="boltz2", kd_nm=10.0),
        AffinitySource(source="vina", kd_nm=1000.0),
    ]
    ens = ensemble_kd(sources, sigma_clip=10.0)
    assert ens is not None
    # geometric mean of 10 and 1000 = sqrt(10*1000) = 100
    assert isclose(ens.kd_nm, 100.0, rel_tol=1e-6)
    assert isclose(ens.log10_kd_nm, log10(100.0), rel_tol=1e-6)
    assert ens.n_used == 2


def test_ensemble_kd_drops_outlier() -> None:
    sources = [
        AffinitySource(source="boltz2", kd_nm=10.0),
        AffinitySource(source="boltz2x", kd_nm=12.0),
        AffinitySource(source="vina", kd_nm=1.0e8),  # extreme outlier
    ]
    ens = ensemble_kd(sources, sigma_clip=1.0)
    assert ens is not None
    # The outlier should be dropped, leaving the two close values.
    assert ens.n_used == 2
    assert ens.kd_nm < 1e3


def test_ensemble_kd_returns_none_on_empty() -> None:
    assert ensemble_kd([]) is None


def test_boltz_log10_ic50_round_trip() -> None:
    # log10(IC50_M) = -7  ->  100 nM
    assert isclose(boltz_log10_ic50_to_kd_nm(-7.0), 100.0, rel_tol=1e-9)


def test_vina_to_kd_nm_aligns_with_helper() -> None:
    # Simply confirms the re-export wires through.
    from casp17.dock.vina import affinity_to_kd_nm

    assert isclose(vina_to_kd_nm(-7.0), affinity_to_kd_nm(-7.0), rel_tol=1e-9)
