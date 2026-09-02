"""Unit tests for the P2Rank pocket-detector wrapper."""

from __future__ import annotations

from pathlib import Path

from casp17.dock.p2rank import (
    P2rankPocket,
    build_predict_cmd,
    parse_predictions_csv,
    to_pocket_candidates,
)


def test_build_predict_cmd_basic(tmp_path: Path) -> None:
    cmd = build_predict_cmd(
        Path("/p/prank"),
        receptor_pdb=tmp_path / "rec.pdb",
        out_dir=tmp_path / "out",
        threads=4,
    )
    assert cmd[0:3] == ["/p/prank", "predict", "-f"]
    assert "-o" in cmd
    assert "-threads" in cmd and "4" in cmd


def test_parse_predictions_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "rec_predictions.csv"
    csv_path.write_text(
        "name,rank,score,probability,sas_points,surf_atoms,center_x,center_y,center_z\n"
        "pocket1,1,12.5,0.92,18,42,1.0,2.0,3.0\n"
        "pocket2,2,7.3,0.55,12,30,4.5,-1.0,0.5\n",
        encoding="utf-8",
    )
    pockets = parse_predictions_csv(csv_path)
    assert len(pockets) == 2
    assert pockets[0].name == "pocket1"
    assert pockets[0].rank == 1
    assert pockets[0].center == (1.0, 2.0, 3.0)
    assert pockets[1].probability == 0.55


def test_to_pocket_candidates_marks_source() -> None:
    p = P2rankPocket(
        name="pocket1", rank=1, score=10.0, probability=0.9, center=(1.0, 2.0, 3.0)
    )
    cands = to_pocket_candidates([p])
    assert len(cands) == 1
    assert cands[0].source == "p2rank"
    assert cands[0].center == (1.0, 2.0, 3.0)
    assert cands[0].confidence == 0.9
