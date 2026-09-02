"""Tests for the research-informed pocket prior (fail-open + residue parsing)."""

from __future__ import annotations

import json
from pathlib import Path

from casp17.io.target import Target
from casp17.research import pocket_prior as pp

_PROT = Target.model_validate({
    "target_id": "T_X",
    "chains": [{"chain_id": "A", "sequence": "MNTSGLGW", "copies": 1}],
    "ligands": [{"index": 0, "name": "LIG", "smiles": "CCO"}],
})
_RNA = Target.model_validate({
    "target_id": "R_X",
    "chains": [{"chain_id": "0", "sequence": "ACGU", "copies": 1, "molecule_type": "rna"}],
    "ligands": [{"index": 0, "name": "LIG", "smiles": "CCO"}],
})


def test_parse_residue_forms() -> None:
    assert pp._parse_residue("Ser157") == ("SER", 157)
    assert pp._parse_residue("S157") == ("SER", 157)
    assert pp._parse_residue("157") == (None, 157)
    assert pp._parse_residue("junk") is None


def test_fail_open_without_research_json(tmp_path: Path) -> None:
    (tmp_path / "runs" / "T_X").mkdir(parents=True)
    assert pp.research_pocket_candidates(tmp_path / "runs" / "T_X", _PROT) == []


def test_fail_open_rna_target(tmp_path: Path) -> None:
    rd = tmp_path / "runs" / "R_X" / "research"
    rd.mkdir(parents=True)
    (rd / "research.json").write_text(json.dumps(
        {"protein": {"catalytic_residues_target_numbering": ["Ser157"]}}), encoding="utf-8")
    assert pp.research_pocket_candidates(rd.parent, _RNA) == []


def test_fail_open_no_catalytic_residues(tmp_path: Path) -> None:
    rd = tmp_path / "runs" / "T_X" / "research"
    rd.mkdir(parents=True)
    (rd / "research.json").write_text(json.dumps({"protein": {}}), encoding="utf-8")
    assert pp.research_pocket_candidates(rd.parent, _PROT) == []
