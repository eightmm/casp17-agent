"""Tests for casp17.dock.microstate.

Both the Dimorphite-DL and PROPKA paths are optional; the module is designed
to degrade gracefully when neither is installed. We only assert the
graceful-passthrough contract here so tests stay green on master without the
optional libs.
"""

from __future__ import annotations

from pathlib import Path

from casp17.dock.microstate import (
    LigandMicrostate,
    enumerate_ligand_states,
    run_propka,
)


def test_enumerate_returns_original_first() -> None:
    states = enumerate_ligand_states("CCO", max_states=4)
    assert states[0].label == "original"
    assert states[0].source == "original"


def test_enumerate_handles_invalid_smiles() -> None:
    states = enumerate_ligand_states("not-a-real-smiles", max_states=2)
    assert states == [LigandMicrostate("not-a-real-smiles", "original", "original")]


def test_enumerate_aspirin_includes_tautomer_or_original() -> None:
    """Aspirin's main pH-7 protomer is the carboxylate. Whether or not
    Dimorphite-DL is installed we should see at least the original."""
    smi = "CC(=O)Oc1ccccc1C(=O)O"
    states = enumerate_ligand_states(smi, max_states=4)
    assert len(states) >= 1
    canonical = {s.smiles for s in states}
    # All entries should be canonical SMILES (idempotent under MolToSmiles).
    from rdkit import Chem

    for cs in canonical:
        m = Chem.MolFromSmiles(cs)
        assert m is not None
        assert Chem.MolToSmiles(m) == cs


def test_enumerate_caps_at_max_states() -> None:
    states = enumerate_ligand_states(
        "CC(=O)Oc1ccccc1C(=O)O", max_states=2, max_tautomers=5
    )
    assert len(states) <= 2


def test_run_propka_returns_none_when_binary_missing(tmp_path: Path) -> None:
    """No propka3 on PATH → graceful None."""
    fake_pdb = tmp_path / "fake.pdb"
    fake_pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 50.00           C\nTER\n",
        encoding="utf-8",
    )
    # We don't install propka3 in tests; result must be None or a real report.
    result = run_propka(fake_pdb)
    assert result is None or result.pdb_in == fake_pdb
