"""Tests for casp17.fold.af3 (skeleton, no GPU)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from casp17.fold.af3 import (
    Af3Config,
    Af3Sample,
    build_predict_cmd,
    parse_outputs,
    prepare_input,
    run_af3,
)
from casp17.fold.dispatch import SUPPORTED_COFOLDERS, get_spec
from casp17.io.target import Target


def _target() -> Target:
    return Target.model_validate(
        {
            "target_id": "L1234",
            "chains": [{"chain_id": "A", "sequence": "ACDEFG", "copies": 1}],
            "ligands": [{"index": 1, "name": "LG1", "smiles": "CCO"}],
        }
    )


def test_prepare_input_uses_smiles_when_no_ccd(tmp_path: Path) -> None:
    out = prepare_input(_target(), tmp_path / "in.json")
    body = json.loads(out.read_text(encoding="utf-8"))
    assert body["name"] == "L1234"
    assert body["dialect"] == "alphafold3"
    ligand_entries = [s["ligand"] for s in body["sequences"] if "ligand" in s]
    assert ligand_entries[0]["smiles"] == "CCO"


def test_prepare_input_prefers_ccd_when_present(tmp_path: Path) -> None:
    target = Target.model_validate(
        {
            "target_id": "L1",
            "chains": [{"chain_id": "A", "sequence": "ACDEFG", "copies": 1}],
            "ligands": [{"index": 1, "name": "LG1", "smiles": "CCO", "ccd_code": "EOH"}],
        }
    )
    out = prepare_input(target, tmp_path / "in.json")
    body = json.loads(out.read_text(encoding="utf-8"))
    ligand = next(s["ligand"] for s in body["sequences"] if "ligand" in s)
    assert ligand["ccdCodes"] == ["EOH"]
    assert "smiles" not in ligand


def test_build_predict_cmd_includes_required_flags(tmp_path: Path) -> None:
    cmd = build_predict_cmd(
        venv_py=tmp_path / "py",
        src_dir=tmp_path / "src",
        input_json=tmp_path / "in.json",
        out_dir=tmp_path / "out",
        config=Af3Config(num_diffusion_samples=4, num_recycles=8, num_seeds=2, use_msa=False),
    )
    joined = " ".join(cmd)
    assert "--json_path=" in joined
    assert "--num_diffusion_samples=4" in joined
    assert "--num_recycles=8" in joined
    assert "--num_seeds=2" in joined
    assert "--no_msa_search" in joined


def test_run_af3_raises_when_venv_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="AlphaFold3 venv"):
        run_af3(
            target=_target(),
            out_dir=tmp_path / "out",
            venv_py=tmp_path / "no" / "bin" / "python",
            src_dir=tmp_path / "src_missing",
        )


def test_dispatch_registers_af3() -> None:
    assert "af3" in SUPPORTED_COFOLDERS
    spec = get_spec("af3")
    assert spec.venv_tool == "af3"
    assert spec.install_hint.endswith("af3.sh")


def test_parse_outputs_with_ranking_csv(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    target_dir = out_dir / "l1234"
    target_dir.mkdir(parents=True)
    (target_dir / "model_0.cif").write_text("# fake cif\n", encoding="utf-8")
    (target_dir / "model_1.cif").write_text("# fake cif\n", encoding="utf-8")
    (target_dir / "ranking_scores.csv").write_text(
        "sample_idx,ranking_score,plddt,iptm,ptm\n0,0.91,0.82,0.55,0.78\n1,0.84,0.79,0.50,0.74\n",
        encoding="utf-8",
    )
    samples = parse_outputs(out_dir, target_id="L1234")
    assert len(samples) == 2
    assert samples[0].confidence_score == 0.91
    assert samples[0].plddt == 0.82
    assert samples[1].iptm == 0.50


def test_af3_sample_dataclass_basics(tmp_path: Path) -> None:
    s = Af3Sample(
        sample_index=0,
        cif_path=tmp_path / "x.cif",
        confidence_score=0.5,
        plddt=0.8,
        iptm=None,
        ptm=None,
    )
    assert s.confidence_path is None  # default
