"""Independent phase-2 bundle verification."""

from __future__ import annotations

from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem

from casp17.io.series_spec import parse_stage2_csv
from casp17.submit.lg_writer import LgPoseFile, LigandPose, serialize_lg_pose_file
from casp17.submit.series_phase2_verify import verify_bundle

_STAGE2_CSV = (
    "CASP target,ligand code,canonical_smiles,stoichiometry,"
    "ligand code,canonical_smiles,stoichiometry\n"
    "L010016,HTX00050570,CCO,2,ZN,[Zn++],1\n"
)
_AUTHOR = "XXXX-XXXX-XXXX"
_RECEPTOR_PDB = """\
ATOM      1  N   ALA A   1      10.000  10.000  10.000  1.00 80.00
ATOM      2  CA  ALA A   1      11.000  10.000  10.000  1.00 80.00
TER
"""


def _embed(smiles: str, *, shift: float = 0.0) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=7) == 0  # type: ignore[no-untyped-call]
    conf = mol.GetConformer()
    for idx in range(mol.GetNumAtoms()):
        pos = conf.GetAtomPosition(idx)
        conf.SetAtomPosition(idx, (pos.x + shift, pos.y, pos.z))
    return mol


def _stage(models_dir: Path, *, mols: dict[int, Chem.Mol]) -> None:
    spec = parse_stage2_csv(_STAGE2_CSV)[0]
    models_dir.mkdir(parents=True, exist_ok=True)
    body = serialize_lg_pose_file(
        LgPoseFile(
            target_record=spec.casp_id,
            author_code=_AUTHOR,
            method_lines=["unit test"],
            receptor_pdb=_RECEPTOR_PDB,
            ligands=tuple(
                LigandPose(ligand_index=e.mdl_id, ligand_name=e.name, mol=mols[e.mdl_id])
                for e in spec.entries
            ),
        )
    )
    (models_dir / "L010016LG172_1").write_text(body, encoding="utf-8")


def _report(models_dir: Path):  # type: ignore[no-untyped-def]
    return verify_bundle(
        parse_stage2_csv(_STAGE2_CSV),
        models_dir,
        target_id="L01",
        group=172,
        author_code=_AUTHOR,
    )


def test_a_correct_bundle_verifies(tmp_path: Path) -> None:
    _stage(
        tmp_path / "L01",
        mols={1: _embed("CCO"), 2: _embed("CCO", shift=20.0), 3: _embed("[Zn++]")},
    )
    report = _report(tmp_path / "L01")
    assert report.ok, report.issues
    assert (report.n_checked, report.n_expected) == (1, 1)


def test_missing_and_unexpected_members_are_reported(tmp_path: Path) -> None:
    models_dir = tmp_path / "L01"
    models_dir.mkdir()
    (models_dir / "L019999LG172_1").write_text("PFRMAT LG\n", encoding="utf-8")
    report = _report(models_dir)
    assert not report.ok
    assert any("missing member L010016LG172_1" in m for m in report.issues["_bundle"])
    assert any("unexpected member L019999LG172_1" in m for m in report.issues["_bundle"])


def test_a_swapped_molecule_fails_the_formula_check(tmp_path: Path) -> None:
    # The MDL block holds propane where the published SMILES says ethanol: same
    # heavy-atom count, different formula. This is the id/molecule mis-pairing
    # the check exists for.
    _stage(
        tmp_path / "L01",
        mols={1: _embed("CCC"), 2: _embed("CCO", shift=20.0), 3: _embed("[Zn++]")},
    )
    report = _report(tmp_path / "L01")
    assert not report.ok
    assert any("formula" in m for m in report.issues["L010016LG172_1"])


def test_copies_stacked_on_one_site_fail(tmp_path: Path) -> None:
    _stage(
        tmp_path / "L01",
        mols={1: _embed("CCO"), 2: _embed("CCO"), 3: _embed("[Zn++]")},
    )
    report = _report(tmp_path / "L01")
    assert not report.ok
    assert any("not distinct sites" in m for m in report.issues["L010016LG172_1"])
