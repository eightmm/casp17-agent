"""Smoke test: parse the example target and verify the run tree."""

from __future__ import annotations

import json
from pathlib import Path

from casp17.io.parse import parse_target


def test_parse_example_target(tmp_path: Path, example_target_yaml: Path) -> None:
    runs_root = tmp_path / "runs"
    result = parse_target(example_target_yaml, runs_root=runs_root, n_conformers=2)

    run_dir = runs_root / result.target.target_id
    input_dir = run_dir / "input"

    # All expected artefacts are present.
    assert (run_dir / "manifest.json").is_file()
    assert (input_dir / "target.json").is_file()
    assert (input_dir / "ligands.json").is_file()
    assert len(result.fasta_paths) == len(result.target.chains)
    assert len(result.smi_paths) == len(result.target.ligands)
    assert len(result.sdf_paths) == len(result.target.ligands)

    # FASTA round-trips with the input sequence.
    fasta_body = result.fasta_paths[0].read_text(encoding="utf-8")
    assert fasta_body.startswith(">")
    sequence_in_file = "".join(fasta_body.splitlines()[1:])
    assert sequence_in_file == result.target.chains[0].sequence

    # Each SDF has at least one M END terminator.
    for sdf in result.sdf_paths:
        assert "M  END" in sdf.read_text(encoding="utf-8")

    # Manifest carries provenance and stage entry.
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] >= 1
    assert "git" in manifest  # Round-6 provenance stamp
    assert manifest["target_id"] == result.target.target_id
    assert "parse" in manifest["stages"]
    parse_stage = manifest["stages"]["parse"]
    assert parse_stage["n_chains"] == len(result.target.chains)
    assert parse_stage["n_ligands"] == len(result.target.ligands)
    assert "tools" in parse_stage and "rdkit" in parse_stage["tools"]
