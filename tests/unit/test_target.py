"""Unit tests for the Target schema and YAML loader."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from casp17.io.target import Target, load_target


def _minimal_dict(**overrides: object) -> dict[str, object]:
    body: dict[str, object] = {
        "target_id": "T_TEST",
        "chains": [{"chain_id": "A", "sequence": "ACDEFG", "copies": 1}],
        "ligands": [{"index": 1, "name": "LIG", "smiles": "CCO"}],
    }
    body.update(overrides)
    return body


def test_minimal_target_validates() -> None:
    t = Target.model_validate(_minimal_dict())
    assert t.target_id == "T_TEST"
    assert t.chains[0].sequence == "ACDEFG"
    assert t.ligands[0].smiles == "CCO"
    assert t.affinity.required is False


def test_sequence_whitespace_is_collapsed() -> None:
    t = Target.model_validate(
        _minimal_dict(chains=[{"chain_id": "A", "sequence": "ACD\nEFG\n", "copies": 1}])
    )
    assert t.chains[0].sequence == "ACDEFG"


def test_invalid_residue_letter_rejected() -> None:
    with pytest.raises(ValidationError):
        Target.model_validate(
            _minimal_dict(chains=[{"chain_id": "A", "sequence": "ACDZ", "copies": 1}])
        )


def test_duplicate_ligand_index_rejected() -> None:
    with pytest.raises(ValidationError):
        Target.model_validate(
            _minimal_dict(
                ligands=[
                    {"index": 1, "name": "L1", "smiles": "CCO"},
                    {"index": 1, "name": "L2", "smiles": "CCC"},
                ]
            )
        )


def test_duplicate_chain_id_rejected() -> None:
    with pytest.raises(ValidationError):
        Target.model_validate(
            _minimal_dict(
                chains=[
                    {"chain_id": "A", "sequence": "ACDE", "copies": 1},
                    {"chain_id": "A", "sequence": "FGHI", "copies": 1},
                ]
            )
        )


def test_empty_ligands_rejected() -> None:
    with pytest.raises(ValidationError):
        Target.model_validate(_minimal_dict(ligands=[]))


def test_load_target_yaml(tmp_path: Path) -> None:
    body = _minimal_dict()
    target_yaml = tmp_path / "target.yaml"
    target_yaml.write_text(yaml.safe_dump(body), encoding="utf-8")
    t = load_target(target_yaml)
    assert t.target_id == "T_TEST"


def test_load_target_top_level_must_be_mapping(tmp_path: Path) -> None:
    target_yaml = tmp_path / "bad.yaml"
    target_yaml.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="top-level must be a mapping"):
        load_target(target_yaml)


def test_target_accepts_optional_covalent_link() -> None:
    body = _minimal_dict()
    body["ligands"][0]["covalent"] = {
        "chain_id": "A",
        "resi": 145,
        "residue_name": "CYS",
        "receptor_atom": "SG",
        "ligand_atom": "C7",
        "warhead_class": "acrylamide",
    }
    t = Target.model_validate(body)
    cv = t.ligands[0].covalent
    assert cv is not None
    assert cv.chain_id == "A"
    assert cv.resi == 145
    assert cv.warhead_class == "acrylamide"


def test_target_covalent_defaults_when_omitted() -> None:
    t = Target.model_validate(_minimal_dict())
    assert t.ligands[0].covalent is None
