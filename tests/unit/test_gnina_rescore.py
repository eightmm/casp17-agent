"""Unit tests for the GNINA rescore wrapper (cmd assembly + stdout parsing)."""

from __future__ import annotations

from pathlib import Path

from casp17.score.gnina_rescore import (
    build_score_only_cmd,
    parse_score_only,
)


def test_build_score_only_cmd_shape(tmp_path: Path) -> None:
    cmd = build_score_only_cmd(
        Path("/p/gnina"),
        receptor_pdb=tmp_path / "r.pdb",
        ligand_path=tmp_path / "l.sdf",
        cnn="default",
    )
    assert cmd[0] == "/p/gnina"
    assert "--score_only" in cmd
    assert "--receptor" in cmd and "--ligand" in cmd
    assert "--cnn" in cmd and "default" in cmd


def test_parse_score_only_extracts_signals() -> None:
    stdout = (
        "...\n"
        "Affinity: -7.234 (kcal/mol)\n"
        "CNNscore: 0.78135\n"
        "CNNaffinity: 6.12345\n"
        "CNNvariance: 0.04211\n"
        "...\n"
    )
    s = parse_score_only(stdout, pose_id="pose_1")
    assert s.pose_id == "pose_1"
    assert s.affinity_kcal_mol == -7.234
    assert abs((s.cnn_score or 0) - 0.78135) < 1e-9
    assert abs((s.cnn_affinity or 0) - 6.12345) < 1e-9
    assert abs((s.cnn_variance or 0) - 0.04211) < 1e-9


def test_parse_score_only_missing_fields_ok() -> None:
    s = parse_score_only("nothing matches here\n", pose_id="x")
    assert s.affinity_kcal_mol is None
    assert s.cnn_score is None
    assert s.cnn_affinity is None
    assert s.cnn_variance is None
