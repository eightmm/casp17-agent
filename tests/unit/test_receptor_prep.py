"""Regression tests for audited ligand-series receptor references."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from casp17.dock.receptor_prep import (
    ReferenceStateSpec,
    prepare_reference_ensemble,
)

ROOT = Path(__file__).resolve().parents[2]


def test_l02_reference_ensemble_materializes_observed_and_modelled_states(tmp_path: Path) -> None:
    results = prepare_reference_ensemble(
        target_yaml=ROOT / "data/targets/L02/target.yaml",
        ensemble_yaml=ROOT / "data/targets/L02/receptor_ensembles.yaml",
        out_dir=tmp_path,
    )
    assert [result.state_id for result in results] == [
        "8rbl_a_cso268_sah301",
        "8raq_a_cys268_sam301",
        "8rbl_a_cso268_sah_removed_model",
    ]
    observed = json.loads(results[0].inventory_json.read_text(encoding="utf-8"))
    assert observed["target_sequence_exact_match"] is True
    assert {tuple(item.values()) for item in observed["retained_components"]} == {
        ("CSO", 268),
        ("SAH", 301),
    }
    prep = json.loads(results[0].preparation_json.read_text(encoding="utf-8"))
    assert prep["ligand_docking_allowed"] is False
    assert prep["observed"] is True
    modelled = json.loads(results[2].preparation_json.read_text(encoding="utf-8"))
    assert modelled["observed"] is False
    assert modelled["ligand_docking_allowed"] is False


def test_l01_references_require_metal_aware_method(tmp_path: Path) -> None:
    results = prepare_reference_ensemble(
        target_yaml=ROOT / "data/targets/L01/target.yaml",
        ensemble_yaml=ROOT / "data/targets/L01/receptor_ensembles.yaml",
        out_dir=tmp_path,
    )
    assert len(results) == 2
    for result in results:
        prep = json.loads(result.preparation_json.read_text(encoding="utf-8"))
        assert prep["metal_aware_required"] is True
        assert "HETATM" in result.receptor_pdb.read_text(encoding="utf-8")


def test_cso_sam_hybrid_config_is_rejected() -> None:
    with pytest.raises(ValueError, match="hybrid"):
        ReferenceStateSpec.model_validate(
            {
                "state_id": "invalid_hybrid",
                "pdb_id": "8RBL",
                "cif_path": "x.cif",
                "source_sha256": "0" * 64,
                "chain_id": "A",
                "observed": True,
                "purpose": "invalid",
                "retained_components": [
                    {"resname": "CSO", "seqid": 268, "role": "oxidized"},
                    {"resname": "SAM", "seqid": 301, "role": "hybrid"},
                ],
            }
        )
