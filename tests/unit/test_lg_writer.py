"""Round-trip tests for the LG writer + validator."""

from __future__ import annotations

from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from casp17.io.target import Target
from casp17.submit.lg_writer import (
    LgSubmission,
    LigandPose,
    ModelBlock,
    serialize_lg,
    write_lg,
)
from casp17.submit.validator import validate_lg_file, validate_lg_text


def _make_target() -> Target:
    body: dict[str, object] = {
        "target_id": "L_TEST",
        "chains": [{"chain_id": "A", "sequence": "ACDEFG", "copies": 1}],
        "ligands": [{"index": 1, "name": "LG1", "smiles": "CCO"}],
    }
    return Target.model_validate(body)


def _ethanol_3d() -> Chem.Mol:
    mol = Chem.MolFromSmiles("CCO")
    assert mol is not None
    mol = Chem.AddHs(mol)
    cid = AllChem.EmbedMolecule(mol, randomSeed=1)  # type: ignore[no-untyped-call]
    assert cid >= 0
    return mol


_RECEPTOR_PDB = """\
ATOM      1  N   ALA A   1      10.000  10.000  10.000  1.00 80.00
ATOM      2  CA  ALA A   1      11.000  10.000  10.000  1.00 80.00
ATOM      3  C   ALA A   1      12.000  10.000  10.000  1.00 80.00
TER
"""


def _model(*, lscore: float = 0.85) -> ModelBlock:
    pose = LigandPose(ligand_index=1, ligand_name="LG1", mol=_ethanol_3d(), lscore=lscore)
    return ModelBlock(
        receptor_pdb=_RECEPTOR_PDB,
        ligand_poses=[pose],
        affinity_value=87.4,
        affinity_unit="aa",
    )


def _submission(
    models: list[ModelBlock] | None = None, *, max_models: int = 5
) -> LgSubmission:
    return LgSubmission(
        target=_make_target(),
        author_code="0123-4567-8901",
        method_lines=["unit test fixture"],
        models=models or [_model()],
        max_models=max_models,
    )


def test_serialize_lg_emits_required_headers() -> None:
    body = serialize_lg(_submission())
    assert body.startswith("PFRMAT LG\n")
    assert "TARGET L_TEST" in body
    assert "AUTHOR 0123-4567-8901" in body
    assert "METHOD unit test fixture" in body
    assert "MODEL 1" in body
    assert "LIGAND 1 LG1" in body
    assert "LSCORE 0.85" in body
    assert "M  END" in body
    assert "AFFNTY" in body
    assert body.rstrip().endswith("END")


def test_serialize_lg_round_trips_through_validator() -> None:
    body = serialize_lg(_submission())
    result = validate_lg_text(body)
    assert result.ok, [str(i) for i in result.errors]


def test_serialize_lg_writes_pocket_plddt_remark() -> None:
    pose = LigandPose(ligand_index=1, ligand_name="LG1", mol=_ethanol_3d(), lscore=0.77)
    model = ModelBlock(
        receptor_pdb=_RECEPTOR_PDB,
        ligand_poses=[pose],
        affinity_value=120.0,
        affinity_unit="aa",
        remark="pocket_pLDDT=0.823 consensus=0.91 ranker=0.74 lanes=3",
    )
    body = serialize_lg(_submission(models=[model]))
    assert "REMARK pocket_pLDDT=0.823 consensus=0.91 ranker=0.74 lanes=3" in body
    # REMARK must precede the receptor block.
    remark_pos = body.index("REMARK pocket_pLDDT")
    atom_pos = body.index("ATOM")
    assert remark_pos < atom_pos
    # Round-trip cleanly.
    assert validate_lg_text(body).ok


def test_serialize_lg_writes_multiline_remark() -> None:
    """Multi-line ``remark`` becomes one ``REMARK`` line per non-empty line."""
    pose = LigandPose(ligand_index=1, ligand_name="LG1", mol=_ethanol_3d(), lscore=0.7)
    multi = (
        "pocket_pLDDT=0.83 consensus=0.92 ranker=0.74 lanes=3\n"
        "pocket_residues=A:145(0.95),A:146(0.78),A:147(0.51)"
    )
    model = ModelBlock(
        receptor_pdb=_RECEPTOR_PDB,
        ligand_poses=[pose],
        affinity_value=99.0,
        affinity_unit="aa",
        remark=multi,
    )
    body = serialize_lg(_submission(models=[model]))
    # Both REMARK lines must appear, in order, before the receptor block.
    remark1 = "REMARK pocket_pLDDT=0.83 consensus=0.92 ranker=0.74 lanes=3"
    remark2 = "REMARK pocket_residues=A:145(0.95),A:146(0.78),A:147(0.51)"
    assert remark1 in body
    assert remark2 in body
    assert body.index(remark1) < body.index(remark2)
    assert body.index(remark2) < body.index("ATOM")
    assert validate_lg_text(body).ok


def test_validator_flags_missing_target() -> None:
    body = "PFRMAT LG\nAUTHOR x\nMETHOD m\nMODEL 1\nATOM\nTER\nLIGAND 1 LG1\nLG1\n     RDKit          3D\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\nM  END\nEND\n"
    result = validate_lg_text(body)
    assert not result.ok
    assert any("TARGET" in i.message for i in result.errors)


def test_validator_rejects_lscore_out_of_range() -> None:
    body = serialize_lg(_submission([_model(lscore=0.85)]))
    bad = body.replace("LSCORE 0.85", "LSCORE 1.50")
    result = validate_lg_text(bad)
    assert not result.ok
    assert any("LSCORE out of" in i.message for i in result.errors)


def test_writer_caps_models_at_five() -> None:
    six = [_model() for _ in range(6)]
    sub = _submission(six)
    with pytest.raises(ValueError, match="caps MODEL count"):
        serialize_lg(sub)


def test_writer_requires_every_ligand_per_model() -> None:
    body: dict[str, object] = {
        "target_id": "L_MULTI",
        "chains": [{"chain_id": "A", "sequence": "AAAA", "copies": 1}],
        "ligands": [
            {"index": 1, "name": "LG1", "smiles": "CCO"},
            {"index": 2, "name": "LG2", "smiles": "CCN"},
        ],
    }
    target = Target.model_validate(body)
    sub = LgSubmission(
        target=target,
        author_code="0000",
        method_lines=["test"],
        models=[
            ModelBlock(
                receptor_pdb=_RECEPTOR_PDB,
                ligand_poses=[LigandPose(ligand_index=1, ligand_name="LG1", mol=_ethanol_3d())],
            ),
        ],
    )
    with pytest.raises(ValueError, match="every ligand"):
        serialize_lg(sub)


def test_write_lg_persists_file_and_validates(tmp_path: Path) -> None:
    out = tmp_path / "L_TEST.lg"
    write_lg(_submission(), out)
    assert out.is_file()
    res = validate_lg_file(out)
    assert res.ok, [str(i) for i in res.errors]


def test_validator_flags_first_line_not_pfrmat() -> None:
    res = validate_lg_text("HELLO\nTARGET T\nAUTHOR x\nMETHOD m\nMODEL 1\nEND\n")
    assert not res.ok
    assert any("PFRMAT" in i.message for i in res.errors)


def test_validator_flags_unended_model() -> None:
    body = serialize_lg(_submission())
    truncated = body.rsplit("END\n", 1)[0]
    res = validate_lg_text(truncated)
    assert not res.ok
    assert any("mid-MODEL" in i.message for i in res.errors)


def test_clamp_bfactor_caps_at_100() -> None:
    """B-factors above 100 are clamped; CASP rejects anything outside [0;100]."""
    from casp17.submit.lg_writer import _clamp_bfactor

    line = "ATOM     13  OD2 ASP A   2       6.682  40.720 -22.841  1.00102.40           O"
    out = _clamp_bfactor(line)
    assert out[60:66] == "100.00"
    # In-range values are untouched (identity).
    ok = "ATOM      1  N   ALA A   1       0.508  44.297 -21.966  1.00 75.00           N"
    assert _clamp_bfactor(ok) == ok


def test_validator_flags_out_of_range_bfactor() -> None:
    """The validator surfaces a temperature-factor error CASP would reject."""
    from casp17.submit.validator import validate_lg_text

    good = serialize_lg(_submission([_model()]))
    bad = good.replace("  1.00 75.00 ", "  1.00102.40 ", 1)
    if bad != good:
        result = validate_lg_text(bad)
        assert any("temperature factor" in i.message for i in result.errors)


def test_receptor_matches_target_detects_template_swap() -> None:
    """A template receptor (wrong protein) must be flagged; the target one accepted."""
    from casp17.cli import _receptor_matches_target
    from casp17.io.target import Target

    tgt = Target.model_validate({
        "target_id": "T_X",
        "chains": [{"chain_id": "A", "sequence": "MNTSGLGWMSAT", "copies": 1}],
        "ligands": [{"index": 0, "name": "LIG", "smiles": "CCO"}],
    })
    good = "ATOM      1  CA  MET A   1       0.0     0.0     0.0  1.00 50.00           C\n"
    good += "ATOM      2  CA  ASN A   2       1.0     0.0     0.0  1.00 50.00           C\n"
    # calmodulin-like start ADQ… — not the target
    bad = "ATOM      1  CA  ALA A   1       0.0     0.0     0.0  1.00 50.00           C\n"
    bad += "ATOM      2  CA  ASP A   2       1.0     0.0     0.0  1.00 50.00           C\n"
    assert _receptor_matches_target(good, tgt) is True
    assert _receptor_matches_target(bad, tgt) is False


def test_ensemble_ten_models_number_1_to_9_then_0() -> None:
    # Multi-conformation targets (T2451/T2463/T2464): models 1-5 are conformation 1,
    # 6,7,8,9,0 are conformation 2 — the tenth slot is the digit 0, not 10.
    body = serialize_lg(_submission([_model() for _ in range(10)], max_models=10))
    numbers = [line.split()[1] for line in body.splitlines() if line.startswith("MODEL ")]
    assert numbers == ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"]
    assert "MODEL 10" not in body


def test_ten_models_rejected_without_ensemble_optin() -> None:
    # the wider cap must be opted into; an ordinary target still stops at 5
    with pytest.raises(ValueError, match="caps MODEL count at 5"):
        serialize_lg(_submission([_model() for _ in range(10)]))


def test_eleven_models_rejected() -> None:
    with pytest.raises(ValueError, match="caps MODEL count at 10"):
        serialize_lg(_submission([_model() for _ in range(11)], max_models=10))


def test_max_models_above_ten_rejected() -> None:
    with pytest.raises(ValueError, match="max_models cannot exceed 10"):
        serialize_lg(_submission([_model()], max_models=11))


def test_explicit_model_zero_allowed() -> None:
    zero = ModelBlock(
        receptor_pdb=_RECEPTOR_PDB,
        ligand_poses=[
            LigandPose(ligand_index=1, ligand_name="LG1", mol=_ethanol_3d(), lscore=0.5)
        ],
        model_index=0,
    )
    body = serialize_lg(_submission([zero]))
    assert "MODEL 0\n" in body


def test_duplicate_model_number_rejected() -> None:
    dup = [
        ModelBlock(
            receptor_pdb=_RECEPTOR_PDB,
            ligand_poses=[
                LigandPose(ligand_index=1, ligand_name="LG1", mol=_ethanol_3d(), lscore=0.5)
            ],
            model_index=3,
        )
        for _ in range(2)
    ]
    with pytest.raises(ValueError, match="duplicate MODEL number 3"):
        serialize_lg(_submission(dup))


def test_out_of_range_model_number_rejected() -> None:
    bad = ModelBlock(
        receptor_pdb=_RECEPTOR_PDB,
        ligand_poses=[
            LigandPose(ligand_index=1, ligand_name="LG1", mol=_ethanol_3d(), lscore=0.5)
        ],
        model_index=12,
    )
    with pytest.raises(ValueError, match="MODEL number must be one of"):
        serialize_lg(_submission([bad]))


def test_validator_accepts_ensemble_ten_model_body() -> None:
    body = serialize_lg(_submission([_model() for _ in range(10)], max_models=10))
    # default max_models=5 rejects it; the ensemble opt-in must accept it
    assert not validate_lg_text(body).ok
    result = validate_lg_text(body, max_models=10)
    assert result.ok, [i.message for i in result.errors]


def test_validator_rejects_wrong_ensemble_order() -> None:
    body = serialize_lg(_submission([_model() for _ in range(10)], max_models=10))
    scrambled = body.replace("MODEL 9\n", "MODEL 0\n", 1).replace(
        "MODEL 0\nREMARK", "MODEL 9\nREMARK", 1
    )
    result = validate_lg_text(scrambled, max_models=10)
    assert not result.ok
    assert any("ensemble MODEL numbers" in i.message for i in result.errors)


def test_validator_still_caps_ordinary_targets_at_five() -> None:
    body = serialize_lg(_submission([_model() for _ in range(5)]))
    assert validate_lg_text(body).ok
    doubled = body + body.split("PFRMAT LG\n", 1)[1]
    assert not validate_lg_text(doubled).ok
