"""Unit tests for the Vina wrapper (no Vina binary required)."""

from __future__ import annotations

from pathlib import Path

import pytest

from casp17.dock.vina import (
    VinaConfig,
    VinaPose,
    affinity_to_kd_nm,
    build_vina_cmd,
    parse_vina_pdbqt,
)


def test_build_vina_cmd_includes_box_and_knobs(tmp_path: Path) -> None:
    cfg = VinaConfig(exhaustiveness=16, num_modes=5, energy_range=2.5, seed=42)
    cmd = build_vina_cmd(
        Path("/repo/external/bin/vina"),
        receptor_pdbqt=tmp_path / "rec.pdbqt",
        ligand_pdbqt=tmp_path / "lig.pdbqt",
        out_pdbqt=tmp_path / "out.pdbqt",
        center=(1.0, 2.0, 3.0),
        size=(20.0, 20.0, 20.0),
        config=cfg,
    )
    assert cmd[0] == "/repo/external/bin/vina"
    assert "--center_x" in cmd and "1.0000" in cmd
    assert "--size_y" in cmd and "20.0000" in cmd
    assert "--exhaustiveness" in cmd and "16" in cmd
    assert "--num_modes" in cmd and "5" in cmd
    assert "--energy_range" in cmd and "2.5" in cmd
    assert "--seed" in cmd and "42" in cmd


def test_build_vina_cmd_omits_seed_when_none(tmp_path: Path) -> None:
    cfg = VinaConfig(seed=None)
    cmd = build_vina_cmd(
        Path("/x/vina"),
        receptor_pdbqt=tmp_path / "r.pdbqt",
        ligand_pdbqt=tmp_path / "l.pdbqt",
        out_pdbqt=tmp_path / "o.pdbqt",
        center=(0, 0, 0),
        size=(20, 20, 20),
        config=cfg,
    )
    assert "--seed" not in cmd


def test_build_vina_cmd_rejects_bad_box(tmp_path: Path) -> None:
    cfg = VinaConfig()
    with pytest.raises(ValueError, match="length-3"):
        build_vina_cmd(
            Path("/x/vina"),
            receptor_pdbqt=tmp_path / "r",
            ligand_pdbqt=tmp_path / "l",
            out_pdbqt=tmp_path / "o",
            center=(0, 0),  # type: ignore[arg-type]
            size=(20, 20, 20),
            config=cfg,
        )


_VINA_FIXTURE = """\
MODEL 1
REMARK VINA RESULT:    -8.2      0.000      0.000
ATOM  1  C   LIG A   1       0.000   0.000   0.000
ENDMDL
MODEL 2
REMARK VINA RESULT:    -7.6      1.234      2.345
ATOM  1  C   LIG A   1       0.000   0.000   0.000
ENDMDL
MODEL 3
REMARK VINA RESULT:    -6.5      2.000      3.000
ATOM  1  C   LIG A   1       0.000   0.000   0.000
ENDMDL
"""


def test_parse_vina_pdbqt_reads_modes(tmp_path: Path) -> None:
    path = tmp_path / "out.pdbqt"
    path.write_text(_VINA_FIXTURE, encoding="utf-8")
    poses = parse_vina_pdbqt(path)

    assert poses == [
        VinaPose(mode=1, affinity_kcal_mol=-8.2, rmsd_lb=0.0, rmsd_ub=0.0),
        VinaPose(mode=2, affinity_kcal_mol=-7.6, rmsd_lb=1.234, rmsd_ub=2.345),
        VinaPose(mode=3, affinity_kcal_mol=-6.5, rmsd_lb=2.0, rmsd_ub=3.0),
    ]


def test_parse_vina_pdbqt_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        parse_vina_pdbqt(tmp_path / "missing.pdbqt")


def test_affinity_to_kd_nm_monotonic_in_dG() -> None:
    # ΔG = -10 kcal/mol -> tighter (smaller Kd) than -7 kcal/mol.
    tight = affinity_to_kd_nm(-10.0)
    loose = affinity_to_kd_nm(-7.0)
    assert tight < loose
    assert tight > 0
