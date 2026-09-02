"""Unit tests for the Chai-1 wrapper (input prep + argv assembly)."""

from __future__ import annotations

from pathlib import Path

from casp17.fold.chai1 import Chai1Config, build_predict_cmd, prepare_input
from casp17.io.target import Target


def _example_target() -> Target:
    return Target.model_validate(
        {
            "target_id": "T1",
            "chains": [{"chain_id": "A", "sequence": "AGFLGKVEGK"}],
            "ligands": [
                {"index": 1, "name": "LG1", "smiles": "CC(=O)Oc1ccccc1C(=O)O"}
            ],
        }
    )


def test_prepare_input_writes_protein_and_ligand_blocks(tmp_path: Path) -> None:
    out = prepare_input(_example_target(), tmp_path / "input.fasta")
    body = out.read_text(encoding="utf-8")
    assert ">protein|name=chain_A" in body
    assert "AGFLGKVEGK" in body
    assert ">ligand|name=L1" in body
    assert "CC(=O)Oc1ccccc1C(=O)O" in body


def test_build_predict_cmd_basic_shape(tmp_path: Path) -> None:
    cfg = Chai1Config(num_diffn_samples=3, num_trunk_recycles=2, seed=7)
    cmd = build_predict_cmd(
        venv_py=Path("/v/bin/python"),
        fasta_path=tmp_path / "in.fasta",
        out_dir=tmp_path / "out",
        config=cfg,
    )
    assert cmd[0:2] == ["/v/bin/chai-lab", "fold"]
    joined = " ".join(cmd)
    assert "--num-diffn-samples 3" in joined
    assert "--num-trunk-recycles 2" in joined
    assert "--seed 7" in joined


def test_build_predict_cmd_msa_server_flag(tmp_path: Path) -> None:
    cmd = build_predict_cmd(
        venv_py=Path("/v/bin/python"),
        fasta_path=tmp_path / "in.fasta",
        out_dir=tmp_path / "out",
        config=Chai1Config(use_msa_server=True),
    )
    assert "--use-msa-server" in cmd
