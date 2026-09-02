"""Unit tests for the Boltz-2 wrapper (no Boltz install required)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from casp17.fold.boltz2 import (
    Boltz2Config,
    Boltz2Sample,
    build_predict_cmd,
    parse_outputs,
    predictions_subdir,
    prepare_input,
)
from casp17.io.target import Target


def _make_target(**ligand_overrides: object) -> Target:
    body: dict[str, object] = {
        "target_id": "T_TEST",
        "chains": [
            {"chain_id": "A", "sequence": "ACDEFGHIKL", "copies": 1},
        ],
        "ligands": [
            {"index": 1, "name": "LG1", "smiles": "CCO", **ligand_overrides},
        ],
    }
    return Target.model_validate(body)


def test_prepare_input_minimal_smiles_target(tmp_path: Path) -> None:
    target = _make_target()
    out = prepare_input(target, out_yaml=tmp_path / "input.yaml", msa_mode="empty")
    body = yaml.safe_load(out.read_text(encoding="utf-8"))

    assert body["version"] == 1
    seqs = body["sequences"]
    assert seqs[0]["protein"]["id"] == "A"
    assert seqs[0]["protein"]["sequence"] == "ACDEFGHIKL"
    assert seqs[0]["protein"]["msa"] == "empty"
    assert seqs[1]["ligand"]["id"] == "L1"
    assert seqs[1]["ligand"]["smiles"] == "CCO"
    # Affinity defaults on for the (only) organic ligand.
    assert body["properties"] == [{"affinity": {"binder": "L1"}}]


def test_prepare_input_prefers_ccd_when_present(tmp_path: Path) -> None:
    target = _make_target(ccd_code="AIN")
    out = prepare_input(target, out_yaml=tmp_path / "input.yaml")
    body = yaml.safe_load(out.read_text(encoding="utf-8"))
    lig = body["sequences"][1]["ligand"]
    assert lig["ccd"] == "AIN"
    assert "smiles" not in lig


def test_prepare_input_msa_file_requires_path(tmp_path: Path) -> None:
    target = _make_target()
    with pytest.raises(ValueError, match="msa_mode='file'"):
        prepare_input(target, out_yaml=tmp_path / "input.yaml", msa_mode="file")


def test_prepare_input_msa_server_omits_msa_key(tmp_path: Path) -> None:
    target = _make_target()
    out = prepare_input(target, out_yaml=tmp_path / "input.yaml", msa_mode="server")
    body = yaml.safe_load(out.read_text(encoding="utf-8"))
    protein = body["sequences"][0]["protein"]
    assert "msa" not in protein


def test_prepare_input_skips_affinity_for_ions_and_cofactors(tmp_path: Path) -> None:
    body: dict[str, object] = {
        "target_id": "T_ION",
        "chains": [{"chain_id": "A", "sequence": "ACDEFG", "copies": 1}],
        "ligands": [
            {"index": 1, "name": "ZN", "smiles": "[Zn+2]", "is_ion": True},
            {"index": 2, "name": "ATP", "smiles": "Nc1ncnc2c1ncn2C", "is_cofactor": True},
        ],
    }
    target = Target.model_validate(body)
    out = prepare_input(target, out_yaml=tmp_path / "input.yaml")
    parsed = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert "properties" not in parsed


def test_build_predict_cmd_basic(tmp_path: Path) -> None:
    cfg = Boltz2Config(
        variant="boltz2",
        diffusion_samples=3,
        recycling_steps=2,
        sampling_steps=180,
        msa_mode="empty",
    )
    cmd = build_predict_cmd(
        venv_py=Path("/repo/external/.venvs/boltz/bin/python"),
        input_yaml=tmp_path / "input.yaml",
        out_dir=tmp_path / "out",
        config=cfg,
        cache_dir=tmp_path / "cache",
    )
    assert cmd[:2] == [
        "/repo/external/.venvs/boltz/bin/boltz",
        "predict",
    ]
    assert "--diffusion_samples" in cmd and "3" in cmd
    assert "--recycling_steps" in cmd and "2" in cmd
    assert "--sampling_steps" in cmd and "180" in cmd
    assert "--cache" in cmd
    assert "--use_potentials" not in cmd
    assert "--use_msa_server" not in cmd


def test_build_predict_cmd_boltz2x_uses_potentials(tmp_path: Path) -> None:
    cfg = Boltz2Config(variant="boltz2x", msa_mode="server")
    cmd = build_predict_cmd(
        venv_py=Path("/x/python"),
        input_yaml=tmp_path / "in.yaml",
        out_dir=tmp_path / "out",
        config=cfg,
    )
    assert "--use_potentials" in cmd
    assert "--use_msa_server" in cmd


def test_predictions_subdir_falls_back_to_2x_layout(tmp_path: Path) -> None:
    out = tmp_path / "out"
    sub = predictions_subdir(out, tmp_path / "L1000.yaml")
    assert sub == out / "boltz_results_L1000" / "predictions" / "L1000"


def test_predictions_subdir_finds_existing_legacy_path(tmp_path: Path) -> None:
    out = tmp_path / "out"
    legacy = out / "predictions" / "L1000"
    legacy.mkdir(parents=True)
    sub = predictions_subdir(out, tmp_path / "L1000.yaml")
    assert sub == legacy


def _write_fixture(predictions_dir: Path, n_models: int = 2) -> None:
    """Materialize a faked Boltz output tree for parse_outputs to consume."""
    job = predictions_dir.name
    predictions_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(n_models):
        cif = predictions_dir / f"{job}_model_{idx}.cif"
        cif.write_text(f"# fake CIF for model {idx}\n", encoding="utf-8")
        conf = {
            "confidence_score": 0.80 + 0.01 * idx,
            "ptm": 0.85,
            "iptm": 0.70 - 0.01 * idx,
            "complex_plddt": 0.78,
            "chains_ptm": {"A": 0.86, "L1": 0.55},
            "pair_chains_iptm": {"A_L1": 0.62},
        }
        (predictions_dir / f"confidence_{job}_model_{idx}.json").write_text(
            json.dumps(conf), encoding="utf-8"
        )
    affinity = {
        "affinity_pred_value": -7.32,  # log10 IC50
        "affinity_probability_binary": 0.91,
    }
    (predictions_dir / f"affinity_{job}.json").write_text(json.dumps(affinity), encoding="utf-8")


def test_parse_outputs_round_trip(tmp_path: Path) -> None:
    predictions_dir = tmp_path / "predictions" / "L1000"
    _write_fixture(predictions_dir, n_models=3)
    samples = parse_outputs(predictions_dir)

    assert [s.model_index for s in samples] == [0, 1, 2]
    assert all(isinstance(s, Boltz2Sample) for s in samples)
    assert samples[0].confidence_score == pytest.approx(0.80)
    assert samples[2].confidence_score == pytest.approx(0.82)
    assert samples[0].chains_ptm == {"A": 0.86, "L1": 0.55}
    assert samples[0].affinity_pred_value == pytest.approx(-7.32)
    assert samples[0].affinity_probability_binary == pytest.approx(0.91)


def test_parse_outputs_missing_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        parse_outputs(tmp_path / "does-not-exist")


def test_parse_outputs_handles_missing_affinity(tmp_path: Path) -> None:
    predictions_dir = tmp_path / "predictions" / "noaff"
    _write_fixture(predictions_dir, n_models=1)
    (predictions_dir / "affinity_noaff.json").unlink()
    [sample] = parse_outputs(predictions_dir)
    assert sample.affinity_pred_value is None
    assert sample.affinity_probability_binary is None


def test_prepare_input_expands_homodimer_copies(tmp_path: Path) -> None:
    # Boltz models an oligomer only when the record carries a list of chain ids;
    # emitting a bare id silently folded T2451's homodimer as a monomer.
    target = Target.model_validate(
        {
            "target_id": "T2451",
            "chains": [{"chain_id": "A", "sequence": "ELEKDLRDALQR", "copies": 2}],
            "ligands": [{"index": 0, "name": "LIG", "smiles": "CCO"}],
        }
    )
    out = prepare_input(target, out_yaml=tmp_path / "in.yaml")
    body = yaml.safe_load(out.read_text())
    protein = body["sequences"][0]["protein"]
    assert protein["id"] == ["A", "B"]
    # the ligand still has a single copy, which Boltz requires for affinity
    assert body["properties"] == [{"affinity": {"binder": "L0"}}]


def test_prepare_input_single_copy_keeps_scalar_id(tmp_path: Path) -> None:
    target = Target.model_validate(
        {
            "target_id": "T9999",
            "chains": [{"chain_id": "A", "sequence": "ACDEFG", "copies": 1}],
            "ligands": [{"index": 0, "name": "LIG", "smiles": "CCO"}],
        }
    )
    out = prepare_input(target, out_yaml=tmp_path / "in.yaml")
    body = yaml.safe_load(out.read_text())
    assert body["sequences"][0]["protein"]["id"] == "A"


def test_prepare_input_hetero_copies_do_not_collide(tmp_path: Path) -> None:
    target = Target.model_validate(
        {
            "target_id": "T8888",
            "chains": [
                {"chain_id": "A", "sequence": "ACDEFG", "copies": 2},
                {"chain_id": "B", "sequence": "GFEDCA", "copies": 2},
            ],
            "ligands": [{"index": 0, "name": "LIG", "smiles": "CCO"}],
        }
    )
    out = prepare_input(target, out_yaml=tmp_path / "in.yaml")
    body = yaml.safe_load(out.read_text())
    ids = [rec["protein"]["id"] for rec in body["sequences"] if "protein" in rec]
    assert ids == [["A", "C"], ["B", "D"]]
    flat = [i for group in ids for i in group]
    assert len(flat) == len(set(flat))
