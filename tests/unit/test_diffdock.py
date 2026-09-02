"""Unit tests for the DiffDock-L wrapper (csv + cmd + output parser)."""

from __future__ import annotations

from pathlib import Path

from casp17.dock.diffdock import (
    DiffDockConfig,
    build_inference_cmd,
    parse_outputs,
    write_input_csv,
)


def test_write_input_csv_round_trip(tmp_path: Path) -> None:
    csv_path = write_input_csv(
        complex_name="L1234",
        receptor_pdb=tmp_path / "rec.pdb",
        ligand_smiles="CC(=O)Oc1ccccc1C(=O)O",
        out_csv=tmp_path / "input.csv",
    )
    body = csv_path.read_text(encoding="utf-8")
    assert "complex_name,protein_path,ligand_description,protein_sequence" in body
    assert "L1234" in body
    assert "CC(=O)Oc1ccccc1C(=O)O" in body


def test_build_inference_cmd_includes_knobs(tmp_path: Path) -> None:
    cmd = build_inference_cmd(
        venv_py=Path("/v/bin/python"),
        src_dir=tmp_path / "src",
        input_csv=tmp_path / "input.csv",
        out_dir=tmp_path / "out",
        config=DiffDockConfig(
            samples_per_complex=8, inference_steps=18, actual_steps=16
        ),
    )
    assert cmd[0] == "/v/bin/python"
    joined = " ".join(cmd)
    assert "inference.py" in joined
    assert "--samples_per_complex 8" in joined
    assert "--inference_steps 18" in joined
    assert "--actual_steps 16" in joined
    assert "--no_final_step_noise" in cmd


def test_parse_outputs_extracts_rank_and_confidence(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    cdir = out_dir / "L1234"
    cdir.mkdir(parents=True)
    (cdir / "rank1_confidence-1.23.sdf").write_text("M  END\n", encoding="utf-8")
    (cdir / "rank2_confidence-2.45.sdf").write_text("M  END\n", encoding="utf-8")
    (cdir / "rank3.sdf").write_text("M  END\n", encoding="utf-8")
    poses = parse_outputs(out_dir, complex_name="L1234")
    assert [p.rank for p in poses] == [1, 2, 3]
    assert poses[0].confidence == -1.23
    assert poses[2].confidence is None
