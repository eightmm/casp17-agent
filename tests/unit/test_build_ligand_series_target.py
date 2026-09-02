"""Tests for conservative CASP ligand-series library materialization."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from scripts.build_ligand_series_target import (
    LibraryRow,
    build_provenance,
    build_target_body,
    main,
    materialize_library,
    read_library,
    standardize_row,
)

from casp17.io.target import Target


@pytest.mark.parametrize(
    ("raw_smiles", "expected_parent", "expected_removed"),
    [
        ("Cl.c1ccc(C2NCCc3sccc32)cc1", "c1ccc(C2NCCc3sccc32)cc1", ("Cl",)),
        ("Cl.Cl.NCC1=NCCCN1", "NCC1=NCCCN1", ("Cl", "Cl")),
        ("Br.Cc1ccc(=O)[nH]n1", "Cc1ccc(=O)[nH]n1", ("Br",)),
        ("O=S([O-])c1ccccc1.[Na+]", "O=S([O-])c1ccccc1", ("[Na+]",)),
    ],
)
def test_standardize_row_accepts_only_monatomic_counterion_salts(
    raw_smiles: str, expected_parent: str, expected_removed: tuple[str, ...]
) -> None:
    row = LibraryRow(casp_id="L010001", source_index=0, raw_smiles=raw_smiles)
    standardized = standardize_row(row)
    assert standardized.parent_smiles == expected_parent
    assert standardized.canonical_parent_smiles == expected_parent
    assert standardized.removed_counterions == expected_removed


def test_standardize_row_preserves_single_noncarbon_ligand() -> None:
    row = LibraryRow(casp_id="L010202", source_index=201, raw_smiles="[2H]O[2H]")
    standardized = standardize_row(row)
    assert standardized.canonical_parent_smiles == "[2H]O[2H]"
    assert standardized.removed_counterions == ()


@pytest.mark.parametrize(
    "raw_smiles",
    [
        "Cc1cc(C)n(C)n1.O=S(=O)(O)O",  # L011035: sulfuric acid, not monatomic
        "CCO.CCN",  # two organic components
        "CCO.O",  # water is not a counterion
        "CCO.CC(=O)[O-]",  # organic counterion
        "CCO.[Ca+2]",  # non-whitelisted metal
        "not a smiles",
    ],
)
def test_standardize_row_quarantines_ambiguous_or_unsupported_components(raw_smiles: str) -> None:
    row = LibraryRow(casp_id="L010001", source_index=0, raw_smiles=raw_smiles)
    with pytest.raises(ValueError):
        standardize_row(row)


def test_read_library_preserves_casp_identifier_and_source_index(tmp_path: Path) -> None:
    library = tmp_path / "ligands.smi"
    library.write_text(
        "CASP_ID\tCanonical_smiles\nL010001\tCCO\nL010003\tCCN\n", encoding="utf-8"
    )
    rows = read_library(library, target_id="L01")
    assert [(row.casp_id, row.source_index) for row in rows] == [("L010001", 0), ("L010003", 2)]


def test_materialize_library_keeps_quarantined_row_with_raw_smiles() -> None:
    accepted, quarantined = materialize_library(
        [
            LibraryRow("L010001", 0, "CCO"),
            LibraryRow("L011035", 1034, "Cc1cc(C)n(C)n1.O=S(=O)(O)O"),
        ]
    )
    assert len(accepted) == 1
    assert quarantined[0].casp_id == "L011035"
    assert quarantined[0].raw_smiles == "Cc1cc(C)n(C)n1.O=S(=O)(O)O"


def test_build_target_body_and_provenance_keep_raw_to_model_mapping() -> None:
    template = Target.model_validate(
        {
            "target_id": "L01",
            "experiment": "ligand_series",
            "chains": [{"chain_id": "A", "sequence": "ACDE"}],
            "ligands": [{"index": 0, "name": "REP", "smiles": "CCO"}],
            "affinity": {"required": True, "unit": "lr"},
        }
    )
    accepted, quarantined = materialize_library([LibraryRow("L010002", 1, "Cl.CCN")])
    body = build_target_body(template, accepted, source_sha256="abc")
    assert body["ligands"] == [{"index": 1, "name": "L010002", "smiles": "CCN"}]
    provenance = build_provenance(
        target_id="L01",
        library_path=Path("library.smi"),
        source_sha256="abc",
        accepted=accepted,
        quarantined=quarantined,
    )
    assert provenance["accepted"][0]["raw_smiles"] == "Cl.CCN"  # type: ignore[index]
    assert provenance["accepted"][0]["removed_counterions"] == ("Cl",)  # type: ignore[index]


def test_main_requires_explicit_opt_in_to_write_partial_target(tmp_path: Path) -> None:
    template = tmp_path / "target.yaml"
    template.write_text(
        yaml.safe_dump(
            {
                "target_id": "L01",
                "experiment": "ligand_series",
                "chains": [{"chain_id": "A", "sequence": "ACDE"}],
                "ligands": [{"index": 0, "name": "REP", "smiles": "CCO"}],
                "affinity": {"required": True, "unit": "lr"},
            }
        ),
        encoding="utf-8",
    )
    library = tmp_path / "ligands.smi"
    library.write_text(
        "CASP_ID\tCanonical_smiles\nL010001\tCCO\nL011035\tCc1cc(C)n(C)n1.O=S(=O)(O)O\n",
        encoding="utf-8",
    )
    out = tmp_path / "screening.accepted.yaml"
    provenance = tmp_path / "screening.provenance.json"
    args = ["--template", str(template), "--library", str(library), "--out", str(out), "--provenance", str(provenance)]
    assert main(args) == 2
    assert not out.exists()
    assert main([*args, "--allow-quarantine"]) == 0
    parsed = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert parsed["ligands"] == [{"index": 0, "name": "L010001", "smiles": "CCO"}]
    sidecar = json.loads(provenance.read_text(encoding="utf-8"))
    assert sidecar["quarantined"][0]["casp_id"] == "L011035"
