"""Ligand-series phase-2: complex specs, multi-ligand pose files, tarball layout."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from casp17.io.series_spec import (
    load_complex_specs,
    parse_smiles_txt,
    parse_stage2_csv,
    verify_against_smiles_files,
)
from casp17.submit.lg_writer import LgPoseFile, LigandPose, serialize_lg_pose_file
from casp17.submit.series_stage2 import (
    _cofactor_clash_flags,
    canonical_key,
    model_name,
    pack_tarball,
    resolve_folds,
)
from casp17.submit.validator import validate_lg_text

# Two copies of one fragment plus the catalytic zinc — the shape of Example 6.1.
_STAGE2_CSV = (
    "CASP target,ligand code,canonical_smiles,stoichiometry,"
    "ligand code,canonical_smiles,stoichiometry\n"
    "L010016,HTX00050570,CCO,2,ZN,[Zn++],1\n"
    "L010039,HTX00050980,CCN,1,ZN,[Zn++],1\n"
)
_SMILES_TXT = (
    "ID Name SMILES Task\n"
    "1 HTX00050570 CCO P\n"
    "2 HTX00050570 CCO P\n"
    "3 ZN [Zn++] P\n"
)

_RECEPTOR_PDB = """\
ATOM      1  N   ALA A   1      10.000  10.000  10.000  1.00 80.00
ATOM      2  CA  ALA A   1      11.000  10.000  10.000  1.00 80.00
TER
"""


def _embed(smiles: str, *, seed: int = 1) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=seed) == 0  # type: ignore[no-untyped-call]
    return mol


def test_stage2_csv_expands_stoichiometry_then_appends_the_cofactor() -> None:
    specs = parse_stage2_csv(_STAGE2_CSV)
    assert [s.casp_id for s in specs] == ["L010016", "L010039"]
    first = specs[0]
    assert [(e.mdl_id, e.name, e.is_cofactor) for e in first.entries] == [
        (1, "HTX00050570", False),
        (2, "HTX00050570", False),
        (3, "ZN", True),
    ]
    assert first.copies == 2
    assert [e.name for e in first.cofactors] == ["ZN"]
    assert first.binder.name == "HTX00050570"


def test_cofactors_are_folded_by_ccd_and_fragments_by_smiles() -> None:
    entries = parse_stage2_csv(_STAGE2_CSV)[0].entries
    assert entries[0].ccd_code is None
    assert entries[2].ccd_code == "ZN"


def test_stage2_csv_rejects_a_ragged_row() -> None:
    with pytest.raises(ValueError, match="triples"):
        parse_stage2_csv(
            "CASP target,ligand code,canonical_smiles,stoichiometry\nL010016,HTX,CCO\n"
        )


def test_expansion_is_checked_against_the_shipped_smiles_file(tmp_path: Path) -> None:
    (tmp_path / "L010016.smiles.txt").write_text(_SMILES_TXT, encoding="utf-8")
    (tmp_path / "L010039.smiles.txt").write_text(
        "ID Name SMILES Task\n1 HTX00050980 CCN P\n2 ZN [Zn++] P\n", encoding="utf-8"
    )
    csv_path = tmp_path / "L01.smiles.stage2.csv"
    csv_path.write_text(_STAGE2_CSV, encoding="utf-8")
    assert len(load_complex_specs(csv_path, smiles_dir=tmp_path)) == 2

    # A stoichiometry that disagrees with the shipped file must stop the build:
    # a wrong copy count renumbers every later LIGAND record.
    csv_path.write_text(_STAGE2_CSV.replace("CCO,2", "CCO,3"), encoding="utf-8")
    with pytest.raises(ValueError, match="disagrees with"):
        load_complex_specs(csv_path, smiles_dir=tmp_path)


def test_smiles_txt_parses_the_four_columns() -> None:
    assert parse_smiles_txt(_SMILES_TXT)[0] == (1, "HTX00050570", "CCO", "P")
    assert len(parse_smiles_txt(_SMILES_TXT)) == 3


def test_verify_reports_a_missing_smiles_file(tmp_path: Path) -> None:
    problems = verify_against_smiles_files(parse_stage2_csv(_STAGE2_CSV), tmp_path)
    assert len(problems) == 2
    assert "no L010016.smiles.txt" in problems[0]


def test_canonical_key_strips_counterion() -> None:
    assert canonical_key("Cl.CCN") == canonical_key("CCN")


def test_model_name_is_the_gateway_convention() -> None:
    assert model_name("L010016", 172) == "L010016LG172_1"


def _phase2_fold(root: Path, casp_id: str, *, scores: dict[int, float]) -> None:
    """Materialize a phase-2 fold job with one cif + confidence JSON per sample."""
    pred = (
        root / "phase2_jobs" / casp_id / f"boltz_results_{casp_id}" / "predictions" / casp_id
    )
    pred.mkdir(parents=True)
    for sample, score in scores.items():
        (pred / f"{casp_id}_model_{sample}.cif").write_text("data_stub\n", encoding="utf-8")
        (pred / f"confidence_{casp_id}_model_{sample}.json").write_text(
            json.dumps({"confidence_score": score}), encoding="utf-8"
        )


def test_resolve_folds_orders_samples_by_confidence_and_flags_the_missing(
    tmp_path: Path,
) -> None:
    fold_root = tmp_path / "fold" / "boltz2"
    _phase2_fold(fold_root, "L010016", scores={0: 0.80, 1: 0.91})
    folds = resolve_folds(parse_stage2_csv(_STAGE2_CSV), fold_root)

    hit, missing = folds
    assert hit.resolved
    assert [cif.name for cif, _ in hit.samples] == [
        "L010016_model_1.cif",
        "L010016_model_0.cif",
    ]
    assert not missing.resolved
    assert missing.blocker is not None and "no phase-2 fold" in missing.blocker


def test_pose_file_emits_one_ligand_block_per_copy() -> None:
    spec = parse_stage2_csv(_STAGE2_CSV)[0]
    mols = {1: _embed("CCO", seed=1), 2: _embed("CCO", seed=2), 3: _embed("[Zn++]")}
    body = serialize_lg_pose_file(
        LgPoseFile(
            target_record=spec.casp_id,
            author_code="XXXX-XXXX-XXXX",
            method_lines=["unit test"],
            receptor_pdb=_RECEPTOR_PDB,
            ligands=tuple(
                LigandPose(
                    ligand_index=e.mdl_id, ligand_name=e.name, mol=mols[e.mdl_id], lscore=0.92
                )
                for e in spec.entries
            ),
        )
    )
    lines = body.splitlines()
    assert lines[:3] == ["PFRMAT LG", "TARGET L010016", "AUTHOR XXXX-XXXX-XXXX"]
    assert [line for line in lines if line.startswith("LIGAND ")] == [
        "LIGAND 1 HTX00050570",
        "LIGAND 2 HTX00050570",
        "LIGAND 3 ZN",
    ]
    assert body.count("M  END") == 3
    assert lines[-1] == "END"
    result = validate_lg_text(body, max_models=1)
    assert result.ok, [i.message for i in result.errors]


def test_pose_file_refuses_ligand_ids_that_do_not_start_at_one() -> None:
    # The verifier matches LIGAND ids positionally against its own template, so
    # a 16 here would be looked up as the sixteenth row of a three-row file.
    with pytest.raises(ValueError, match=r"1\.\.N"):
        serialize_lg_pose_file(
            LgPoseFile(
                target_record="L010016",
                author_code="XXXX-XXXX-XXXX",
                method_lines=["unit test"],
                receptor_pdb=_RECEPTOR_PDB,
                ligands=(LigandPose(ligand_index=16, ligand_name="HTX", mol=_embed("CCO")),),
            )
        )


def test_pack_tarball_uses_the_gateway_layout(tmp_path: Path) -> None:
    models_dir = tmp_path / "L01"
    models_dir.mkdir()
    (models_dir / "L010016LG172_1").write_text("PFRMAT LG\n", encoding="utf-8")
    out = pack_tarball(models_dir, tmp_path / "L01LG172.tgz")
    with tarfile.open(out) as tar:
        assert tar.getnames() == ["./L01/L010016LG172_1"]


def test_pack_tarball_refuses_an_empty_directory(tmp_path: Path) -> None:
    empty = tmp_path / "L01"
    empty.mkdir()
    with pytest.raises(ValueError, match="no models to pack"):
        pack_tarball(empty, tmp_path / "L01LG172.tgz")


def _placed(smiles: str, offset: tuple[float, float, float]) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=0xC0FFEE) == 0
    conf = mol.GetConformer()
    for idx in range(mol.GetNumAtoms()):
        p = conf.GetAtomPosition(idx)
        conf.SetAtomPosition(idx, (p.x + offset[0], p.y + offset[1], p.z + offset[2]))
    return mol


def test_binder_driven_into_a_molecular_cofactor_is_flagged() -> None:
    spec = parse_stage2_csv(
        "CASP target,ligand code,canonical_smiles,stoichiometry,"
        "ligand code,canonical_smiles,stoichiometry\n"
        "L020072,HTX00000001,CCN,1,SFG,CSCC[C@H](N)C(=O)O,1\n"
    )[0]
    cofactor = _placed("CSCC[C@H](N)C(=O)O", (0.0, 0.0, 0.0))
    assert _cofactor_clash_flags(spec, {1: _placed("CCN", (30.0, 0.0, 0.0)), 2: cofactor}) == []
    clashing = _cofactor_clash_flags(spec, {1: _placed("CCN", (1.0, 0.0, 0.0)), 2: cofactor})
    assert clashing == ["cofactor_clash:1+2"]


def test_a_coordinated_metal_cofactor_is_never_a_clash() -> None:
    # Zn sits 2.0 A from the atoms it ligates, well inside the organic cut-off.
    spec = parse_stage2_csv(
        "CASP target,ligand code,canonical_smiles,stoichiometry,"
        "ligand code,canonical_smiles,stoichiometry\n"
        "L010016,HTX00050570,CCO,1,ZN,[Zn++],1\n"
    )[0]
    zinc = Chem.MolFromSmiles("[Zn++]")
    zinc = Chem.AddHs(zinc)
    AllChem.EmbedMolecule(zinc, randomSeed=1)
    assert _cofactor_clash_flags(spec, {1: _placed("CCO", (1.0, 0.0, 0.0)), 2: zinc}) == []
