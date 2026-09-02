"""Unit tests for the Protenix wrapper (input prep + argv assembly)."""

from __future__ import annotations

import json
from pathlib import Path

from casp17.fold.protenix import (
    ProtenixConfig,
    build_predict_cmd,
    prepare_input,
)
from casp17.io.target import Target


def _example_target() -> Target:
    return Target.model_validate(
        {
            "target_id": "T1",
            "chains": [{"chain_id": "A", "sequence": "AGFLGKVEGK"}],
            "ligands": [
                {
                    "index": 1,
                    "name": "LG1",
                    "smiles": "CC(=O)Oc1ccccc1C(=O)O",
                    "ccd_code": "AIN",
                }
            ],
        }
    )


def test_prepare_input_writes_protenix_schema(tmp_path: Path) -> None:
    out = prepare_input(_example_target(), tmp_path / "input.json")
    body = json.loads(out.read_text(encoding="utf-8"))
    assert isinstance(body, list) and body[0]["name"] == "T1"
    sequences = body[0]["sequences"]
    assert any("proteinChain" in s for s in sequences)
    ligand_entries = [s for s in sequences if "ligand" in s]
    assert ligand_entries
    assert ligand_entries[0]["ligand"]["ligand"] == "CCD_AIN"


def test_build_predict_cmd_includes_knobs(tmp_path: Path) -> None:
    cmd = build_predict_cmd(
        venv_py=Path("/v/bin/python"),
        input_json=tmp_path / "in.json",
        out_dir=tmp_path / "out",
        config=ProtenixConfig(n_sample=4, n_cycle=8, n_step=150, seed=11),
    )
    assert cmd[0:2] == ["/v/bin/protenix", "predict"]
    joined = " ".join(cmd)
    assert "--n_sample 4" in joined
    assert "--n_cycle 8" in joined
    assert "--n_step 150" in joined
    assert "--seed 11" in joined


def test_msa_server_flag_added(tmp_path: Path) -> None:
    cmd = build_predict_cmd(
        venv_py=Path("/v/bin/python"),
        input_json=tmp_path / "in.json",
        out_dir=tmp_path / "out",
        config=ProtenixConfig(use_msa_server=True),
    )
    assert "--use_msa_server" in cmd
