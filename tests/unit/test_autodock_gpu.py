"""Unit tests for AutoDock-GPU wrapper (cmd assembly + GPF + DLG parser)."""

from __future__ import annotations

from pathlib import Path

from casp17.dock.autodock_gpu import (
    AutodockGpuConfig,
    ReactiveSpec,
    build_dock_cmd,
    build_grid_cmd,
    parse_dlg,
    reactive_spec_from_covalent,
    write_gpf,
)
from casp17.io.target import CovalentLink


def test_build_grid_cmd_basic(tmp_path: Path) -> None:
    cmd = build_grid_cmd(
        Path("/p/autogrid4"),
        gpf_path=tmp_path / "rec.gpf",
        log_path=tmp_path / "rec.glg",
    )
    assert cmd[0] == "/p/autogrid4"
    assert "-p" in cmd and "-l" in cmd


def test_build_dock_cmd_includes_knobs(tmp_path: Path) -> None:
    cmd = build_dock_cmd(
        Path("/p/autodock_gpu"),
        receptor_maps_fld=tmp_path / "rec.maps.fld",
        ligand_pdbqt=tmp_path / "lig.pdbqt",
        out_basename=tmp_path / "out",
        config=AutodockGpuConfig(nrun=10, nev=1_500_000, seed=42),
    )
    joined = " ".join(cmd)
    assert "--ffile" in joined and "--lfile" in joined and "--resnam" in joined
    assert "--nrun 10" in joined
    assert "--nev 1500000" in joined
    assert "--seed 42" in joined


def test_write_gpf_round_trip(tmp_path: Path) -> None:
    receptor = tmp_path / "rec.pdbqt"
    receptor.write_text("dummy\n", encoding="utf-8")
    out = write_gpf(
        receptor_pdbqt=receptor,
        out_gpf=tmp_path / "rec.gpf",
        center=(1.0, 2.0, 3.0),
        npts=(40, 40, 40),
        spacing=0.5,
    )
    body = out.read_text(encoding="utf-8")
    assert "npts 40 40 40" in body
    assert "gridcenter 1.0000 2.0000 3.0000" in body
    assert "spacing 0.5" in body
    # Ligand atom-type maps are emitted.
    assert any(line.startswith("map") for line in body.splitlines())


def test_parse_dlg_extracts_binding_energies(tmp_path: Path) -> None:
    dlg = tmp_path / "out.dlg"
    dlg.write_text(
        "DOCKED: MODEL    1\n"
        "DOCKED: USER     Estimated Free Energy of Binding   =   -7.234 kcal/mol  [=(1)+(2)+(3)-(4)]\n"
        "DOCKED: ENDMDL\n"
        "DOCKED: MODEL    2\n"
        "DOCKED: USER     Estimated Free Energy of Binding   =   -6.500 kcal/mol\n"
        "DOCKED: ENDMDL\n"
        "Number of conformations =   2\n"
        "   1     1   -7.234     0.00\n"
        "   2     2   -6.500     1.20\n",
        encoding="utf-8",
    )
    poses = parse_dlg(dlg)
    energies = sorted(p.binding_energy_kcal_mol for p in poses)
    assert energies == [-7.234, -6.5]
    assert {p.rank for p in poses} == {1, 2}


# ---------- Reactive (covalent) docking ----------


def test_build_dock_cmd_with_reactive_appends_xray_flags(tmp_path: Path) -> None:
    cmd = build_dock_cmd(
        Path("/p/autodock_gpu"),
        receptor_maps_fld=tmp_path / "rec.maps.fld",
        ligand_pdbqt=tmp_path / "lig.pdbqt",
        out_basename=tmp_path / "out",
        config=AutodockGpuConfig(),
        reactive=ReactiveSpec(
            receptor_chain="A",
            receptor_resi=123,
            receptor_atom="SG",
            ligand_warhead_atom="C12",
            bond_length_a=1.8,
        ),
    )
    joined = " ".join(cmd)
    assert "--xrayrec ON" in joined
    assert "--xraylig ON" in joined
    assert "--xraychain A" in joined
    assert "--xrayres 123" in joined
    assert "--xrayatom SG" in joined
    assert "--xrayligatom C12" in joined
    assert "--xraybond 1.80" in joined


def test_build_dock_cmd_without_reactive_omits_xray_flags(tmp_path: Path) -> None:
    cmd = build_dock_cmd(
        Path("/p/autodock_gpu"),
        receptor_maps_fld=tmp_path / "rec.maps.fld",
        ligand_pdbqt=tmp_path / "lig.pdbqt",
        out_basename=tmp_path / "out",
        config=AutodockGpuConfig(),
    )
    joined = " ".join(cmd)
    assert "--xrayrec" not in joined
    assert "--xraylig" not in joined


def test_reactive_spec_from_covalent_picks_acrylamide_bond_length() -> None:
    cv = CovalentLink(
        chain_id="A",
        resi=145,
        residue_name="CYS",
        receptor_atom="SG",
        ligand_atom="C7",
        warhead_class="acrylamide",
    )
    spec = reactive_spec_from_covalent(cv)
    assert spec.receptor_chain == "A"
    assert spec.receptor_resi == 145
    assert spec.ligand_warhead_atom == "C7"
    assert spec.bond_length_a == 1.8


def test_reactive_spec_from_covalent_handles_epoxide() -> None:
    cv = CovalentLink(
        chain_id="B",
        resi=10,
        residue_name="SER",
        receptor_atom="OG",
        warhead_class="epoxide",
    )
    spec = reactive_spec_from_covalent(cv)
    assert spec.receptor_atom == "OG"
    assert spec.bond_length_a == 1.43


def test_reactive_spec_from_covalent_unknown_warhead_uses_default() -> None:
    cv = CovalentLink(
        chain_id="A", resi=99, residue_name="CYS", warhead_class="something_new"
    )
    spec = reactive_spec_from_covalent(cv)
    assert spec.bond_length_a == 1.8
