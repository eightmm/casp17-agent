"""Dispatch recipe selection, state persistence, and submit-command staging."""

from __future__ import annotations

from pathlib import Path

from casp17.io.target import Ligand, ProteinChain, Target
from casp17.watch.dispatch import build_sbatch_cmd, is_nucleic_only
from casp17.watch.notify import build_submit_cmd
from casp17.watch.state import TargetRecord, WatchState


def _rna_target() -> Target:
    return Target(
        target_id="R2390",
        chains=[ProteinChain(chain_id="0", sequence="GGUGGG", molecule_type="rna")],
        ligands=[Ligand(index=0, name="NMN", smiles="CCO")],
    )


def _protein_target() -> Target:
    return Target(
        target_id="T1234",
        chains=[ProteinChain(chain_id="A", sequence="MKVL", molecule_type="protein")],
        ligands=[Ligand(index=0, name="LIG", smiles="CCO")],
    )


def test_nucleic_only_detection() -> None:
    assert is_nucleic_only(_rna_target())
    assert not is_nucleic_only(_protein_target())


def test_rna_recipe_adds_only_flag() -> None:
    cmd = build_sbatch_cmd(
        _rna_target(), Path("t.yaml"), sbatch_script=Path("s.sbatch"), preset="quality"
    )
    assert "--only" in cmd
    assert "parse,fold,score,submit" in cmd


def test_protein_recipe_is_full() -> None:
    cmd = build_sbatch_cmd(
        _protein_target(), Path("t.yaml"), sbatch_script=Path("s.sbatch")
    )
    assert "--only" not in cmd


def test_state_roundtrip(tmp_path: Path) -> None:
    state = WatchState()
    state.upsert(TargetRecord(name="R2390", numeric_id=154, type_class="h NucA/Ligand"))
    path = tmp_path / "watch_state.json"
    state.save(path)

    loaded = WatchState.load(path)
    assert loaded.known("R2390")
    assert not loaded.known("R9999")
    assert loaded.targets["R2390"].numeric_id == 154


def test_submit_cmd_format() -> None:
    cmd = build_submit_cmd(Path("submissions/R2390.lg"), "sjm0775@snu.ac.kr")
    assert cmd.startswith("curl -sS -F email=sjm0775@snu.ac.kr")
    assert '-F prediction_file="@submissions/R2390.lg"' in cmd
    assert cmd.endswith("https://predictioncenter.org/casp17/submit")
