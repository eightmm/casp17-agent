"""End-to-end smoke test for the CASP17 pipeline (parse -> dock -> score -> submit).

This test exercises the stage helpers directly (skipping the typer CLI layer)
to keep the smoke fast and CI-friendly. It uses a tiny in-tree CCD parquet,
PDB-ligand SQLite, and a hand-crafted mmCIF so we can run on the master node
without GPUs or template DBs.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from casp17.cli import _stage_dock, _stage_parse, _stage_score, _stage_submit
from casp17.search.ligand_db import (
    PdbLigandRow,
    init_pdb_ligand_db,
    insert_pdb_ligand_rows,
    write_ccd_parquet,
)
from casp17.search.merge import write_shortlist

_MINI_CIF = """\
data_TEST
#
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.auth_asym_id
_atom_site.label_seq_id
_atom_site.auth_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.label_alt_id
_atom_site.pdbx_PDB_model_num
ATOM    1  N   N    ALA A A 1 1   0.000  0.000  0.000  1.00 50.00 . 1
ATOM    2  C   CA   ALA A A 1 1   1.500  0.000  0.000  1.00 50.00 . 1
ATOM    3  C   C    ALA A A 1 1   2.300  1.200  0.000  1.00 50.00 . 1
ATOM    4  O   O    ALA A A 1 1   3.200  1.200  0.700  1.00 50.00 . 1
ATOM    5  C   CB   ALA A A 1 1   2.000 -1.300  0.000  1.00 50.00 . 1
ATOM    6  N   N    GLY A A 2 2   1.900  2.300 -0.700  1.00 50.00 . 1
ATOM    7  C   CA   GLY A A 2 2   2.500  3.500 -1.300  1.00 50.00 . 1
ATOM    8  C   C    GLY A A 2 2   1.700  4.700 -0.900  1.00 50.00 . 1
ATOM    9  O   O    GLY A A 2 2   2.300  5.700 -0.500  1.00 50.00 . 1
HETATM  10 C   C1   AIN B B . 1   8.000  0.000  0.000  1.00 25.00 . 1
HETATM  11 C   C2   AIN B B . 1   8.700  1.000  0.500  1.00 25.00 . 1
HETATM  12 O   O1   AIN B B . 1   8.700  2.200  0.300  1.00 25.00 . 1
HETATM  13 O   O2   AIN B B . 1   9.500  0.800  1.500  1.00 25.00 . 1
HETATM  14 C   C3   AIN B B . 1  10.500  1.700  1.700  1.00 25.00 . 1
HETATM  15 O   O3   AIN B B . 1  11.300  1.500  2.700  1.00 25.00 . 1
HETATM  16 C   C4   AIN B B . 1  10.700  2.700  0.700  1.00 25.00 . 1
HETATM  17 C   C5   AIN B B . 1   9.700  2.900 -0.300  1.00 25.00 . 1
HETATM  18 C   C6   AIN B B . 1   9.900  3.900 -1.300  1.00 25.00 . 1
HETATM  19 C   C7   AIN B B . 1  11.100  4.700 -1.300  1.00 25.00 . 1
HETATM  20 C   C8   AIN B B . 1  12.100  4.500 -0.300  1.00 25.00 . 1
HETATM  21 C   C9   AIN B B . 1  11.900  3.500  0.700  1.00 25.00 . 1
#
"""


def _write_target_yaml(path: Path) -> None:
    path.write_text(
        """\
target_id: SMOKE_T1
chains:
  - chain_id: A
    sequence: AGFLGKVEGK
ligands:
  - index: 1
    name: LG1
    smiles: "CC(=O)Oc1ccccc1C(=O)O"
    ccd_code: AIN
""",
        encoding="utf-8",
    )


@pytest.fixture()
def smoke_run(tmp_path: Path) -> dict[str, Path]:
    target_yaml = tmp_path / "target.yaml"
    _write_target_yaml(target_yaml)

    runs_root = tmp_path / "runs"
    templates_dir = tmp_path / "templates"
    holo_dir = tmp_path / "holo_cif"
    templates_dir.mkdir()
    holo_dir.mkdir()

    write_ccd_parquet(
        [("AIN", "CC(=O)Oc1ccccc1C(=O)O")],
        templates_dir / "ccd_fp.parquet",
    )
    conn = init_pdb_ligand_db(templates_dir / "pdb_ligand.sqlite")
    try:
        insert_pdb_ligand_rows(
            conn,
            [PdbLigandRow("1TST", "A", "AIN", resolution=1.5, r_free=0.18)],
        )
    finally:
        conn.close()
    (holo_dir / "1tst.cif").write_text(_MINI_CIF, encoding="utf-8")
    return {
        "target_yaml": target_yaml,
        "runs_root": runs_root,
        "templates_dir": templates_dir,
        "holo_dir": holo_dir,
    }


def test_e2e_parse_dock_score_submit(smoke_run: dict[str, Path]) -> None:
    target = _stage_parse(
        smoke_run["target_yaml"], runs_root=smoke_run["runs_root"], n_conformers=1
    )
    assert target.target_id == "SMOKE_T1"

    # Build a hand-crafted shortlist instead of running axis-S/L: keeps the test
    # offline and deterministic. The shape mirrors what `casp17 search` writes.
    from casp17.search.merge import MergedHit

    hit = MergedHit(
        pdb_id="1TST",
        chain_id="A",
        mcs_ratio=1.0,
        bound_ccd="AIN",
        axes_passed=["L"],
        hit_score=1.0,
        mcs_atom_indices={"target_lig": list(range(13)), "template_lig": list(range(13))},
    )
    write_shortlist(
        smoke_run["runs_root"] / "SMOKE_T1" / "search" / "shortlist.json",
        target_id="SMOKE_T1",
        pass_label="pass1",
        hits=[hit],
    )

    _stage_dock(
        "SMOKE_T1",
        runs_root=smoke_run["runs_root"],
        templates_dir=smoke_run["templates_dir"],
        holo_cif_dir=smoke_run["holo_dir"],
    )
    poses_json = (
        smoke_run["runs_root"] / "SMOKE_T1" / "dock" / "template_align" / "poses.json"
    )
    assert poses_json.is_file()
    import json

    pose_count = len(json.loads(poses_json.read_text(encoding="utf-8"))["poses"])
    assert pose_count >= 1, "Lane B should produce at least one pose"

    _stage_score("SMOKE_T1", runs_root=smoke_run["runs_root"])
    ranked = json.loads(
        (smoke_run["runs_root"] / "SMOKE_T1" / "score" / "ranked.json").read_text(
            encoding="utf-8"
        )
    )
    primary = ranked["ligands"][0]
    assert primary["index"] == 1
    assert len(primary["ranked"]) >= 1

    out_lg = smoke_run["runs_root"] / "SMOKE_T1.lg"
    written = _stage_submit(
        "SMOKE_T1",
        out=out_lg,
        runs_root=smoke_run["runs_root"],
        author_code="0001-0002-0003",
        method_lines=["smoke test"],
    )
    body = written.read_text(encoding="utf-8")
    assert body.startswith("PFRMAT LG\n")
    assert "TARGET SMOKE_T1" in body
    assert "MODEL 1" in body
    assert "LIGAND 1 LG1" in body
    assert "END\n" in body
