"""Tests for the CCD components.cif streaming parser used by the build script."""

from __future__ import annotations

from pathlib import Path

from scripts.build_ligand_db import iter_ccd_components_cif, iter_pdb_ligand_tsv

_CCD_FIXTURE = """\
data_AIN
#
loop_
_pdbx_chem_comp_descriptor.comp_id
_pdbx_chem_comp_descriptor.type
_pdbx_chem_comp_descriptor.program
_pdbx_chem_comp_descriptor.descriptor
AIN SMILES_CANONICAL "OpenEye OEToolkits" "CC(=O)Oc1ccccc1C(=O)O"
AIN SMILES_CANONICAL "CACTVS" "CC(=O)Oc1ccccc1C(O)=O"
AIN InChI "InChI" "1S/C9H8O4/c1-6(10)13-8-5-3-2-4-7(8)9(11)12/h2-5H,1H3,(H,11,12)"
#
data_ATP
#
loop_
_pdbx_chem_comp_descriptor.comp_id
_pdbx_chem_comp_descriptor.type
_pdbx_chem_comp_descriptor.program
_pdbx_chem_comp_descriptor.descriptor
ATP SMILES_CANONICAL "OpenEye OEToolkits" "Nc1ncnc2c1ncn2C"
#
"""


def test_iter_ccd_components_cif(tmp_path: Path) -> None:
    cif_path = tmp_path / "components.cif"
    cif_path.write_text(_CCD_FIXTURE, encoding="utf-8")
    rows = list(iter_ccd_components_cif(cif_path))
    by_code = dict(rows)
    assert by_code["AIN"] == "CC(=O)Oc1ccccc1C(=O)O"  # OE preferred over CACTVS
    assert by_code["ATP"] == "Nc1ncnc2c1ncn2C"


def test_iter_pdb_ligand_tsv(tmp_path: Path) -> None:
    body = (
        "pdb_id\tchain_id\tccd_code\tresolution\tr_free\trelease_date\n"
        "1ABC\tA\tAIN\t1.80\t0.20\t2020-01-01\n"
        "2DEF\tB\tATP\t\t\t\n"
    )
    tsv_path = tmp_path / "pdb_ligand.tsv"
    tsv_path.write_text(body, encoding="utf-8")
    rows = list(iter_pdb_ligand_tsv(tsv_path))
    assert len(rows) == 2
    assert rows[0].pdb_id == "1ABC"
    assert rows[0].resolution == 1.8
    assert rows[1].resolution is None
    assert rows[1].release_date is None
