"""Conformation clustering for CASP ensemble ligand targets."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from casp17.score.conformers import (
    confident_residue_mask,
    kabsch_rmsd,
    read_receptor_ca,
    split_conformations,
)

_N_RES = 60


def _pdb(
    path: Path,
    *,
    shift: float = 0.0,
    plddt: float = 95.0,
    tail_shift: float = 0.0,
    tail_plddt: float = 95.0,
    n_tail: int = 3,
    jitter: float = 0.0,
    seed: int = 0,
) -> Path:
    """Write a CA-only receptor PDB: a rigid helix plus a movable tail."""
    rng = np.random.default_rng(seed)
    lines = []
    for i in range(1, _N_RES + 1):
        is_tail = i <= n_tail
        x = float(i) * 1.5 + (tail_shift if is_tail else shift)
        y = z = 0.0
        if jitter:
            x, y, z = (v + float(rng.normal(0, jitter)) for v in (x, y, z))
        b = tail_plddt if is_tail else plddt
        lines.append(
            f"ATOM  {i * 4:5d}  CA  ALA A{i:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00{b:6.2f}           C"
        )
    path.write_text("\n".join(lines) + "\nTER\n", encoding="utf-8")
    return path


def test_read_receptor_ca_parses_coords_and_plddt(tmp_path: Path) -> None:
    model = read_receptor_ca(_pdb(tmp_path / "r.pdb", plddt=88.5))
    assert len(model.coords) == _N_RES
    assert model.plddt[("A", 10)] == pytest.approx(88.5)
    assert model.coords[("A", 10)][0] == pytest.approx(15.0)


def test_kabsch_rmsd_is_translation_invariant() -> None:
    p = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    assert kabsch_rmsd(p, p + 17.0) == pytest.approx(0.0, abs=1e-9)


def test_confident_mask_drops_low_plddt_residues(tmp_path: Path) -> None:
    models = [
        read_receptor_ca(_pdb(tmp_path / f"m{i}.pdb", tail_plddt=40.0, seed=i))
        for i in range(4)
    ]
    keys = sorted(models[0].coords)
    mask = confident_residue_mask(models, keys, min_plddt=80.0)
    assert len(mask) == _N_RES - 3
    assert ("A", 1) not in mask
    assert ("A", 10) in mask


def test_two_conformations_are_separated(tmp_path: Path) -> None:
    receptors = {}
    for i in range(6):
        conf_shift = 0.0 if i < 3 else 6.0
        receptors[f"pose{i}"] = _pdb(
            tmp_path / f"p{i}.pdb", shift=conf_shift, jitter=0.05, seed=i
        )
    split = split_conformations(receptors, n_conformations=2)
    assert sorted(split.sizes) == [3, 3]
    groups = {label: set() for label in set(split.labels.values())}
    for pose, label in split.labels.items():
        groups[label].add(pose)
    assert {"pose0", "pose1", "pose2"} in groups.values()
    assert {"pose3", "pose4", "pose5"} in groups.values()


def test_single_conformation_is_not_bimodal(tmp_path: Path) -> None:
    # one blob of jittered copies: k=2 still splits it, so the separation
    # statistic is what has to catch it
    receptors = {
        f"pose{i}": _pdb(tmp_path / f"p{i}.pdb", jitter=0.15, seed=i) for i in range(8)
    }
    split = split_conformations(receptors, n_conformations=2)
    assert not split.is_bimodal()
    assert split.separation < 1.5


def test_flapping_low_confidence_tail_does_not_fake_a_split(tmp_path: Path) -> None:
    # The T2412 failure mode: one disordered terminal residue swinging far
    # between samples. With the pLDDT floor it must not create a conformation.
    receptors = {}
    for i in range(8):
        receptors[f"pose{i}"] = _pdb(
            tmp_path / f"p{i}.pdb",
            jitter=0.05,
            tail_shift=0.0 if i % 2 else 25.0,
            tail_plddt=55.0,
            seed=i,
        )
    split = split_conformations(receptors, n_conformations=2)
    assert not split.is_bimodal()


def test_flapping_tail_would_fake_a_split_without_the_floor(tmp_path: Path) -> None:
    # Same data, floor disabled: proves the floor is what suppresses the artifact
    # rather than the geometry being harmless.
    receptors = {}
    for i in range(8):
        receptors[f"pose{i}"] = _pdb(
            tmp_path / f"p{i}.pdb",
            jitter=0.05,
            tail_shift=0.0 if i % 2 else 25.0,
            tail_plddt=55.0,
            seed=i,
        )
    split = split_conformations(receptors, n_conformations=2, min_plddt=0.0)
    assert split.is_bimodal()


def test_largest_cluster_is_conformation_zero(tmp_path: Path) -> None:
    receptors = {}
    for i in range(7):
        receptors[f"pose{i}"] = _pdb(
            tmp_path / f"p{i}.pdb", shift=0.0 if i < 5 else 8.0, jitter=0.05, seed=i
        )
    split = split_conformations(receptors, n_conformations=2)
    assert split.sizes[0] == 5
    assert split.sizes[1] == 2
    assert split.labels["pose0"] == 0
    assert split.labels["pose6"] == 1


def test_too_few_receptors_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="need at least 2 receptors"):
        split_conformations({"only": _pdb(tmp_path / "a.pdb")}, n_conformations=2)


def test_disjoint_residue_sets_are_rejected(tmp_path: Path) -> None:
    a = tmp_path / "a.pdb"
    b = tmp_path / "b.pdb"
    a.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 99.00\n")
    b.write_text("ATOM      1  CA  ALA A 500       0.000   0.000   0.000  1.00 99.00\n")
    with pytest.raises(ValueError, match="no common CA residues"):
        split_conformations({"a": a, "b": b}, n_conformations=2)


def test_separation_handles_degenerate_clusters(tmp_path: Path) -> None:
    receptors = {
        "a": _pdb(tmp_path / "a.pdb", shift=0.0),
        "b": _pdb(tmp_path / "b.pdb", shift=9.0),
    }
    split = split_conformations(receptors, n_conformations=2)
    # both clusters are singletons, so intra-spread is 0 and separation is infinite
    assert split.sizes == (1, 1)
    assert math.isinf(split.separation)
    assert split.is_bimodal()
