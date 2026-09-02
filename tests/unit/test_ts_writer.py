"""PFRMAT TS serialization and validation."""

from __future__ import annotations

import pytest

from casp17.submit.ts_writer import TsModel, TsSubmission, serialize_ts
from casp17.submit.validator import validate_ts_text

ATOM = "ATOM      1  P     G 0   1     166.355 157.649 155.855  1.00 99.00           P"
HETATM = "HETATM    2 MG    MG 0 418     140.875 165.329 145.164  1.00 88.00          MG"


def _submission(**overrides: object) -> TsSubmission:
    base = {
        "target": "R2386",
        "author_code": "0000-0000-0000",
        "method_lines": ["unit test"],
        "models": [TsModel(atom_records=f"{ATOM}\n{HETATM}\n", parents=("9c6i",))],
    }
    base.update(overrides)
    return TsSubmission(**base)  # type: ignore[arg-type]


def test_serialize_emits_required_records() -> None:
    text = serialize_ts(_submission())
    assert text.splitlines()[0] == "PFRMAT TS"
    assert "TARGET R2386" in text
    assert "AUTHOR 0000-0000-0000" in text
    assert "METHOD unit test" in text
    assert "MODEL 1" in text
    assert "PARENT 9c6i" in text
    assert text.rstrip().endswith("END")


def test_serialize_renumbers_serials_and_closes_with_ter() -> None:
    text = serialize_ts(_submission())
    coordinate_lines = [ln for ln in text.splitlines() if ln.startswith(("ATOM  ", "HETATM"))]
    assert [ln[6:11].strip() for ln in coordinate_lines] == ["1", "2"]
    assert "TER" in text


def test_parent_defaults_to_na() -> None:
    text = serialize_ts(_submission(models=[TsModel(atom_records=ATOM)]))
    assert "PARENT N/A" in text


def test_rejects_empty_or_oversized_submissions() -> None:
    with pytest.raises(ValueError):
        serialize_ts(_submission(models=[]))
    with pytest.raises(ValueError):
        serialize_ts(_submission(method_lines=[]))
    with pytest.raises(ValueError):
        serialize_ts(
            _submission(models=[TsModel(atom_records=ATOM) for _ in range(6)], max_models=5)
        )
    with pytest.raises(ValueError):
        serialize_ts(_submission(models=[TsModel(atom_records="REMARK nothing\n")]))


def test_validator_accepts_serialized_output() -> None:
    assert validate_ts_text(serialize_ts(_submission())).ok


def test_validator_rejects_lg_file() -> None:
    result = validate_ts_text("PFRMAT LG\nTARGET R2386\n")
    assert not result.ok
    assert "PFRMAT TS" in result.errors[0].message


@pytest.mark.parametrize(
    ("body", "fragment"),
    [
        (f"PFRMAT TS\nTARGET T\nAUTHOR A\nMETHOD m\nMODEL 1\n{ATOM}\nTER\nEND\n", "PARENT"),
        (f"PFRMAT TS\nTARGET T\nAUTHOR A\nMETHOD m\nMODEL 1\nPARENT x\n{ATOM}\nEND\n", "TER"),
        ("PFRMAT TS\nTARGET T\nAUTHOR A\nMETHOD m\n", "no MODEL"),
        (f"PFRMAT TS\nAUTHOR A\nMETHOD m\nMODEL 1\nPARENT x\n{ATOM}\nTER\nEND\n", "TARGET"),
    ],
)
def test_validator_flags_missing_records(body: str, fragment: str) -> None:
    result = validate_ts_text(body)
    assert not result.ok
    assert any(fragment in issue.message for issue in result.errors)


def test_validator_rejects_out_of_order_models() -> None:
    body = serialize_ts(
        _submission(models=[TsModel(atom_records=ATOM, parents=("x",)) for _ in range(2)])
    ).replace("MODEL 1", "MODEL 3", 1)
    assert not validate_ts_text(body).ok


def test_validator_rejects_bad_bfactor() -> None:
    bad = ATOM[:60] + "199.00" + ATOM[66:]
    body = serialize_ts(_submission(models=[TsModel(atom_records=bad, parents=("x",))]))
    result = validate_ts_text(body)
    assert not result.ok
    assert any("B-factor" in issue.message for issue in result.errors)
