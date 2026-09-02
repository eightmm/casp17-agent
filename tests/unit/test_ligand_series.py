"""Unit tests for the ligand-series (L-target) lane.

Covers:
- Target schema round-trip with the new experiment/task fields
- rank_ligands ordering and deterministic tie-break
- serialize_lg_series round-trip through the existing validator for P/A/PA modes
- Targetlist regex recognises L01/L02 while T/R/M/D still need 3+ digits
- Dispatch recipe for ligand-series targets
"""

from __future__ import annotations

from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from casp17.cli import _stage_fold
from casp17.io.parse import parse_target
from casp17.io.target import Ligand, ProteinChain, Target
from casp17.score.ligand_screen import LigandScreenInput, rank_ligands
from casp17.submit.lg_writer import (
    LgSeriesSubmission,
    SeriesModelBlock,
    SeriesPose,
    serialize_lg_series,
    write_lg_series,
)
from casp17.submit.validator import validate_lg_text
from casp17.watch.dispatch import build_sbatch_cmd, is_ligand_series, is_nucleic_only
from casp17.watch.targetlist import _NAME_RE, parse_targetlist

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_series_target() -> Target:
    body: dict[str, object] = {
        "target_id": "L01",
        "experiment": "ligand_series",
        "chains": [{"chain_id": "A", "sequence": "ACDEFG", "copies": 1}],
        "ligands": [
            {"index": 1, "name": "LG1", "smiles": "CCO", "task": "PA"},
            {"index": 2, "name": "LG2", "smiles": "CCN", "task": "P"},
            {"index": 3, "name": "LG3", "smiles": "CCC", "task": "A"},
        ],
        "affinity": {"required": True, "unit": "aa"},
    }
    return Target.model_validate(body)


def _mol_3d(smiles: str = "CCO") -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    mol = Chem.AddHs(mol)
    cid = AllChem.EmbedMolecule(mol, randomSeed=42)  # type: ignore[no-untyped-call]
    assert cid >= 0
    return mol


_RECEPTOR_PDB = """\
ATOM      1  N   ALA A   1      10.000  10.000  10.000  1.00 80.00           N
ATOM      2  CA  ALA A   1      11.000  10.000  10.000  1.00 80.00           C
TER
"""


# ---------------------------------------------------------------------------
# Gap 1: Target schema — new experiment and task fields
# ---------------------------------------------------------------------------


def test_target_defaults_to_complex() -> None:
    t = Target.model_validate({
        "target_id": "T1234",
        "chains": [{"chain_id": "A", "sequence": "ACDEFG"}],
        "ligands": [{"index": 1, "name": "LIG", "smiles": "CCO"}],
    })
    assert t.experiment == "complex"
    assert t.ligands[0].task is None


def test_ligand_series_target_roundtrip() -> None:
    t = _make_series_target()
    assert t.experiment == "ligand_series"
    assert t.ligands[0].task == "PA"
    assert t.ligands[1].task == "P"
    assert t.ligands[2].task == "A"


def test_target_schema_accepts_task_none() -> None:
    """Existing target.yaml files without ``task`` must still validate."""
    t = Target.model_validate({
        "target_id": "T2413",
        "chains": [{"chain_id": "A", "sequence": "MKVL"}],
        "ligands": [{"index": 0, "name": "LIG", "smiles": "c1ccccc1"}],
    })
    assert t.ligands[0].task is None
    assert t.experiment == "complex"


def test_target_schema_invalid_task_rejected() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Target.model_validate({
            "target_id": "L01",
            "chains": [{"chain_id": "A", "sequence": "ACDE"}],
            "ligands": [{"index": 1, "name": "LG1", "smiles": "CCO", "task": "X"}],
        })


def test_target_schema_invalid_experiment_rejected() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Target.model_validate({
            "target_id": "L01",
            "experiment": "unknown_mode",
            "chains": [{"chain_id": "A", "sequence": "ACDE"}],
            "ligands": [{"index": 1, "name": "LG1", "smiles": "CCO"}],
        })


# ---------------------------------------------------------------------------
# Gap 4: rank_ligands ordering and tie-break
# ---------------------------------------------------------------------------


def test_rank_ligands_ordering() -> None:
    inputs = {
        1: LigandScreenInput(ligand_index=1, kd_nm=100.0),
        2: LigandScreenInput(ligand_index=2, kd_nm=10.0),
        3: LigandScreenInput(ligand_index=3, kd_nm=1000.0),
    }
    result = rank_ligands(inputs)
    by_index = {r.ligand_index: r for r in result}
    # Smallest Kd = rank 1 (strongest binder)
    assert by_index[2].lr == 1
    assert by_index[1].lr == 2
    assert by_index[3].lr == 3


def test_rank_ligands_tiebreak_by_index() -> None:
    """Equal Kd: lower ligand_index gets the better rank."""
    inputs = {
        5: LigandScreenInput(ligand_index=5, kd_nm=50.0),
        2: LigandScreenInput(ligand_index=2, kd_nm=50.0),
        8: LigandScreenInput(ligand_index=8, kd_nm=50.0),
    }
    result = rank_ligands(inputs)
    by_index = {r.ligand_index: r for r in result}
    assert by_index[2].lr == 1
    assert by_index[5].lr == 2
    assert by_index[8].lr == 3


def test_rank_ligands_empty() -> None:
    assert rank_ligands({}) == []


def test_rank_ligands_single() -> None:
    inputs = {1: LigandScreenInput(ligand_index=1, kd_nm=42.0)}
    result = rank_ligands(inputs)
    assert len(result) == 1
    assert result[0].lr == 1
    assert result[0].kd_nm == 42.0


def test_rank_ligands_kd_preserved() -> None:
    inputs = {
        1: LigandScreenInput(ligand_index=1, kd_nm=7.5),
        2: LigandScreenInput(ligand_index=2, kd_nm=3.2),
    }
    result = rank_ligands(inputs)
    by_index = {r.ligand_index: r for r in result}
    assert by_index[1].kd_nm == 7.5
    assert by_index[2].kd_nm == 3.2


# ---------------------------------------------------------------------------
# Gap 5: serialize_lg_series round-trips through validator
# ---------------------------------------------------------------------------


def _make_submission(task: str, affinity_unit: str = "aa") -> LgSeriesSubmission:
    """Build a 3-ligand series submission where all ligands share the same task."""
    target = Target.model_validate({
        "target_id": "L01",
        "experiment": "ligand_series",
        "chains": [{"chain_id": "A", "sequence": "ACDEFG"}],
        "ligands": [
            {"index": 1, "name": "LG1", "smiles": "CCO", "task": task},
            {"index": 2, "name": "LG2", "smiles": "CCN", "task": task},
            {"index": 3, "name": "LG3", "smiles": "CCC", "task": task},
        ],
        "affinity": {"required": True, "unit": affinity_unit},
    })

    models: list[SeriesModelBlock] = []
    for i, lig in enumerate(target.ligands, start=1):
        lscore = 0.90 - i * 0.05 if task in ("P", "PA") else None
        affinity_value: float | None = None
        affinity_unit_val: str | None = None
        if task in ("A", "PA"):
            affinity_value = float(10 * i)
            affinity_unit_val = affinity_unit
        models.append(
            SeriesModelBlock(
                receptor_pdb=_RECEPTOR_PDB,
                pose=SeriesPose(
                    ligand_index=lig.index,
                    ligand_name=lig.name,
                    mol=_mol_3d(lig.smiles),
                    lscore=lscore,
                ),
                task=task,  # type: ignore[arg-type]
                affinity_value=affinity_value,
                affinity_unit=affinity_unit_val,  # type: ignore[arg-type]
            )
        )
    return LgSeriesSubmission(
        target=target,
        author_code="0000-1111-2222",
        method_lines=["ligand-series unit test"],
        models=models,
    )


def test_serialize_lg_series_P_roundtrip() -> None:
    sub = _make_submission("P")
    body = serialize_lg_series(sub)
    result = validate_lg_text(body)
    assert result.ok, [str(i) for i in result.errors]
    # P mode: no AFFNTY
    assert "AFFNTY" not in body
    # P mode: LSCORE present
    assert "LSCORE" in body
    # 3 MODEL blocks
    assert body.count("MODEL ") == 3


def test_serialize_lg_series_A_roundtrip() -> None:
    sub = _make_submission("A")
    body = serialize_lg_series(sub)
    result = validate_lg_text(body)
    assert result.ok, [str(i) for i in result.errors]
    # A mode: AFFNTY present
    assert "AFFNTY" in body
    # A mode: no LSCORE
    assert "LSCORE" not in body


def test_serialize_lg_series_PA_roundtrip() -> None:
    sub = _make_submission("PA")
    body = serialize_lg_series(sub)
    result = validate_lg_text(body)
    assert result.ok, [str(i) for i in result.errors]
    # PA mode: both LSCORE and AFFNTY
    assert "LSCORE" in body
    assert "AFFNTY" in body


def test_serialize_lg_series_lr_unit() -> None:
    """For ``lr`` unit, AFFNTY value is the integer rank."""
    sub = _make_submission("A", affinity_unit="lr")
    body = serialize_lg_series(sub)
    result = validate_lg_text(body)
    assert result.ok, [str(i) for i in result.errors]
    assert "AFFNTY" in body
    assert "lr" in body


def test_serialize_lg_series_ra_unit() -> None:
    sub = _make_submission("A", affinity_unit="ra")
    body = serialize_lg_series(sub)
    result = validate_lg_text(body)
    assert result.ok, [str(i) for i in result.errors]
    assert "ra" in body


def test_serialize_lg_series_headers() -> None:
    sub = _make_submission("P")
    body = serialize_lg_series(sub)
    assert body.startswith("PFRMAT LG\n")
    assert "TARGET L01" in body
    assert "AUTHOR 0000-1111-2222" in body
    assert "METHOD ligand-series unit test" in body


def test_serialize_lg_series_no_every_ligand_check() -> None:
    """Each MODEL carries ONE ligand — the cross-MODEL check must not fire."""
    sub = _make_submission("P")
    # If the old invariant were applied, MODEL 1 (with only LG1) would fail
    # since the target also has LG2 and LG3.
    body = serialize_lg_series(sub)
    assert "LIGAND 1 LG1" in body
    assert "LIGAND 2 LG2" in body
    assert "LIGAND 3 LG3" in body


def test_write_lg_series_persists_file(tmp_path: Path) -> None:
    sub = _make_submission("PA")
    out = tmp_path / "L01.lg"
    write_lg_series(sub, out)
    assert out.is_file()
    from casp17.submit.validator import validate_lg_file
    res = validate_lg_file(out)
    assert res.ok, [str(i) for i in res.errors]


def test_serialize_lg_series_missing_affinity_value_raises() -> None:
    """A/PA task without affinity_value must raise ValueError."""
    target = Target.model_validate({
        "target_id": "L01",
        "experiment": "ligand_series",
        "chains": [{"chain_id": "A", "sequence": "ACDE"}],
        "ligands": [{"index": 1, "name": "LG1", "smiles": "CCO", "task": "A"}],
        "affinity": {"unit": "aa"},
    })
    sub = LgSeriesSubmission(
        target=target,
        author_code="0000",
        method_lines=["test"],
        models=[
            SeriesModelBlock(
                receptor_pdb=_RECEPTOR_PDB,
                pose=SeriesPose(
                    ligand_index=1, ligand_name="LG1", mol=_mol_3d("CCO")
                ),
                task="A",
                affinity_value=None,  # missing — should raise
            )
        ],
    )
    with pytest.raises(ValueError, match="affinity_value required"):
        serialize_lg_series(sub)


# ---------------------------------------------------------------------------
# Gap 2: targetlist regex recognises L01/L02
# ---------------------------------------------------------------------------


def test_name_re_accepts_l_two_digit() -> None:
    assert _NAME_RE.match("L01") is not None
    assert _NAME_RE.match("L02") is not None
    assert _NAME_RE.match("L99") is not None


def test_name_re_accepts_l_three_digit() -> None:
    assert _NAME_RE.match("L001") is not None


def test_name_re_rejects_l_one_digit() -> None:
    assert _NAME_RE.match("L1") is None


def test_name_re_t_still_requires_three_digits() -> None:
    assert _NAME_RE.match("T123") is not None
    assert _NAME_RE.match("T12") is None
    assert _NAME_RE.match("R123") is not None
    assert _NAME_RE.match("R12") is None


def test_parse_targetlist_recognises_l_targets() -> None:
    """A minimal synthetic HTML snippet with L01 should be parsed."""
    html = """
    <html><body><table>
    <tr>
      <td><a href="target.cgi?id=200">200</a></td>
      <td>L01</td>
      <td>Ligand Series</td>
      <td>300</td>
      <td>1</td>
      <td>2026-07-07</td>
      <td>BFT1 supertarget</td>
    </tr>
    </table></body></html>
    """
    entries = parse_targetlist(html)
    names = {e.name for e in entries}
    assert "L01" in names
    l01 = next(e for e in entries if e.name == "L01")
    assert l01.is_ligand_series
    assert not l01.is_nucleic


# ---------------------------------------------------------------------------
# Gap 2: dispatch recipe for ligand-series
# ---------------------------------------------------------------------------


def _ligand_series_target() -> Target:
    return Target(
        target_id="L01",
        experiment="ligand_series",
        chains=[ProteinChain(chain_id="A", sequence="MKVL", molecule_type="protein")],
        ligands=[Ligand(index=1, name="LG1", smiles="CCO", task="A")],
    )


def test_is_ligand_series_true() -> None:
    assert is_ligand_series(_ligand_series_target())


def test_is_ligand_series_false_for_complex() -> None:
    complex_target = Target(
        target_id="T1234",
        chains=[ProteinChain(chain_id="A", sequence="MKVL")],
        ligands=[Ligand(index=0, name="LIG", smiles="CCO")],
    )
    assert not is_ligand_series(complex_target)


def test_ligand_series_recipe_adds_ligand_series_flag() -> None:
    cmd = build_sbatch_cmd(
        _ligand_series_target(), Path("t.yaml"), sbatch_script=Path("s.sbatch")
    )
    assert "--only" in cmd
    assert "parse,fold,score,submit" in cmd
    assert "--ligand-series" in cmd


def test_ligand_series_recipe_does_not_affect_nucleic() -> None:
    """Nucleic-only targets must not pick up the ligand-series flag."""
    rna_target = Target(
        target_id="R2390",
        chains=[ProteinChain(chain_id="0", sequence="GGUGGG", molecule_type="rna")],
        ligands=[Ligand(index=0, name="NMN", smiles="CCO")],
    )
    assert is_nucleic_only(rna_target)
    cmd = build_sbatch_cmd(rna_target, Path("t.yaml"), sbatch_script=Path("s.sbatch"))
    assert "--ligand-series" not in cmd
    assert "--only" in cmd


def test_stage_fold_ligand_series_dry_run_fans_out_boltz_inputs(tmp_path: Path) -> None:
    target_yaml = tmp_path / "target.yaml"
    target_yaml.write_text(
        """
target_id: L99
experiment: ligand_series
chains:
- chain_id: A
  sequence: ACDEFGHIK
ligands:
- index: 1
  name: LG1
  smiles: CCO
  task: A
- index: 2
  name: LG2
  smiles: CCN
  task: A
affinity:
  required: true
  unit: lr
""".lstrip(),
        encoding="utf-8",
    )
    runs_root = tmp_path / "runs"
    parse_target(target_yaml, runs_root=runs_root, n_conformers=1)

    _stage_fold(
        "L99",
        runs_root=runs_root,
        models="boltz2",
        msa_mode="empty",
        dry_run=True,
        ligand_series=True,
    )

    series_dir = runs_root / "L99" / "fold" / "boltz2" / "series_inputs"
    first = series_dir / "series_L1.yaml"
    second = series_dir / "series_L2.yaml"
    assert first.is_file()
    assert second.is_file()
    assert "binder: L1" in first.read_text(encoding="utf-8")
    assert "binder: L2" in second.read_text(encoding="utf-8")


def test_stage_fold_ligand_series_rejects_non_boltz_cofolder(tmp_path: Path) -> None:
    target_yaml = tmp_path / "target.yaml"
    target_yaml.write_text(
        """
target_id: L98
experiment: ligand_series
chains:
- chain_id: A
  sequence: ACDEFGHIK
ligands:
- index: 1
  name: LG1
  smiles: CCO
  task: A
""".lstrip(),
        encoding="utf-8",
    )
    runs_root = tmp_path / "runs"
    parse_target(target_yaml, runs_root=runs_root, n_conformers=1)

    with pytest.raises(Exception, match="supports only Boltz-family"):
        _stage_fold(
            "L98",
            runs_root=runs_root,
            models="chai1",
            dry_run=True,
            ligand_series=True,
        )
