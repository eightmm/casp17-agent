"""Tests for casp17.dock.reactive (covalent docking orchestrator)."""

from __future__ import annotations

import json
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem

from casp17.dock.lane_c import VinaPoseRecord
from casp17.dock.reactive import write_reactive_manifest
from casp17.io.target import Target
from casp17.score.collect import collect_reactive


def _embed_sdf(smiles: str, out: Path) -> Path:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, randomSeed=42)
    AllChem.MMFFOptimizeMolecule(mol)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(out))
    writer.write(mol)
    writer.close()
    return out


def test_write_reactive_manifest_round_trips(tmp_path: Path) -> None:
    sdf = _embed_sdf("CCO", tmp_path / "p1.sdf")
    receptor = tmp_path / "p1.receptor.pdb"
    receptor.write_text("ATOM\nTER\n", encoding="utf-8")
    poses = [
        VinaPoseRecord(
            pose_id="p1",
            sdf_path=sdf,
            receptor_pdb_path=receptor,
            ligand_index=1,
            ligand_name="LG1",
            pocket_rank=0,
            affinity_kcal_mol=-7.0,
            kd_nm=12.3,
            mode=1,
            microstate_label="reactive",
        )
    ]
    out = tmp_path / "poses.json"
    write_reactive_manifest(out, poses)
    body = json.loads(out.read_text(encoding="utf-8"))
    assert body["poses"][0]["pose_id"] == "p1"
    assert body["poses"][0]["microstate_label"] == "reactive"


def test_collect_reactive_reads_manifest(tmp_path: Path) -> None:
    target = Target.model_validate(
        {
            "target_id": "T1",
            "chains": [{"chain_id": "A", "sequence": "ACDEFG", "copies": 1}],
            "ligands": [{"index": 1, "name": "LG1", "smiles": "CCO"}],
        }
    )
    rdir = tmp_path / "runs" / "T1"
    out_dir = rdir / "dock" / "reactive"
    out_dir.mkdir(parents=True)
    sdf = _embed_sdf("CCO", out_dir / "p1.sdf")
    receptor = out_dir / "p1.receptor.pdb"
    receptor.write_text("ATOM\nTER\n", encoding="utf-8")
    (out_dir / "poses.json").write_text(
        json.dumps(
            {
                "poses": [
                    {
                        "pose_id": "p1",
                        "sdf": sdf.name,
                        "receptor_pdb": receptor.name,
                        "ligand_index": 1,
                        "ligand_name": "LG1",
                        "pocket_rank": 0,
                        "mode": 1,
                        "affinity_kcal_mol": -7.0,
                        "kd_nm": 12.3,
                        "microstate_label": "reactive",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    records = collect_reactive(rdir, target=target)
    assert len(records) == 1
    assert records[0].source == "autodock_reactive"
    assert records[0].affinity_kd_nm == 12.3


def test_run_reactive_dock_no_covalent_returns_empty(tmp_path: Path) -> None:
    from casp17.dock.reactive import run_reactive_dock

    target = Target.model_validate(
        {
            "target_id": "T1",
            "chains": [{"chain_id": "A", "sequence": "ACDEFG", "copies": 1}],
            "ligands": [{"index": 1, "name": "LG1", "smiles": "CCO"}],
        }
    )
    poses = run_reactive_dock(
        target=target,
        pockets=[],
        out_dir=tmp_path / "out",
        run_dir=tmp_path / "run",
    )
    assert poses == []
