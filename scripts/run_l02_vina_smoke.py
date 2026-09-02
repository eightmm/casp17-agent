"""Run the preregistered L02 SAH redocking gate with local AutoDock Vina.

This is deliberately a *calibration* command, not a ligand-series ranker.  It
uses the modelled 8RBL receptor in which the deposited SAH is removed, docks
the deposited SAH back into its own centroid-defined box, and writes all inputs
and results to one audit directory.  A downstream library screen is allowed
only if the emitted ``gate.passed`` is true.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rdkit import Chem
from rdkit.Chem import rdMolAlign

from casp17.dock.pdbqt import ligand_to_pdbqt, pdbqt_to_sdf, receptor_to_pdbqt
from casp17.dock.vina import VinaConfig, run_vina
from casp17.io.pdb_ligand import extract_template_ligand
from casp17.runtime.env import find_bin

SAH_SMILES = "c1nc(c2c(n1)n(cn2)[C@H]3[C@@H]([C@@H]([C@H](O3)CSCC[C@@H](C(=O)O)N)O)O)N"
DEFAULT_SEEDS = (20260715, 20260716, 20260717)
DEFAULT_BOX_SIZE_A = 22.0
DEFAULT_EXHAUSTIVENESS = 32
DEFAULT_NUM_MODES = 9


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_sdf(mol: Chem.Mol, path: Path) -> None:
    writer = Chem.SDWriter(str(path))
    try:
        writer.write(mol)
    finally:
        writer.close()


def heavy_atom_centroid(mol: Chem.Mol) -> tuple[float, float, float]:
    if mol.GetNumConformers() == 0:
        raise ValueError("ligand must have a 3D conformer")
    conf = mol.GetConformer()
    positions = [
        conf.GetAtomPosition(atom_idx)
        for atom_idx in range(mol.GetNumAtoms())
        if mol.GetAtomWithIdx(atom_idx).GetAtomicNum() > 1
    ]
    if not positions:
        raise ValueError("ligand has no heavy atoms")
    n_positions = len(positions)
    return tuple(
        sum(getattr(position, axis) for position in positions) / n_positions
        for axis in ("x", "y", "z")
    )


def symmetry_aware_heavy_atom_rmsd(reference: Chem.Mol, probe: Chem.Mol) -> float:
    """Return RMSD after exhaustive symmetry matching of the exact heavy-atom graph."""
    ref = Chem.RemoveHs(reference)
    probe = Chem.RemoveHs(probe)
    if ref.GetNumHeavyAtoms() != probe.GetNumHeavyAtoms():
        raise ValueError(
            "reference/probe heavy-atom counts differ: "
            f"{ref.GetNumHeavyAtoms()} != {probe.GetNumHeavyAtoms()}"
        )
    if not ref.HasSubstructMatch(probe) or not probe.HasSubstructMatch(ref):
        raise ValueError("reference/probe heavy-atom graphs are not identical")
    return float(rdMolAlign.GetBestRMS(ref, probe))


def _vina_version(binary: Path) -> str:
    proc = subprocess.run([str(binary), "--version"], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"could not query Vina version: {proc.stderr.strip()}")
    return (proc.stdout or proc.stderr).strip()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--receptor-pdb",
        type=Path,
        default=Path("runs/L02/receptor/8rbl_a_cso268_sah_removed_model/receptor.pdb"),
    )
    parser.add_argument(
        "--source-cif",
        type=Path,
        default=Path("data/templates/_raw/holo_pdb_cif/8RBL.cif.gz"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts/20260715-l02-vina-smoke-v1"),
    )
    parser.add_argument("--box-size", type=float, default=DEFAULT_BOX_SIZE_A)
    parser.add_argument("--exhaustiveness", type=int, default=DEFAULT_EXHAUSTIVENESS)
    parser.add_argument("--num-modes", type=int, default=DEFAULT_NUM_MODES)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if not args.receptor_pdb.is_file():
        raise FileNotFoundError(f"receptor PDB missing: {args.receptor_pdb}")
    if not args.source_cif.is_file():
        raise FileNotFoundError(f"source mmCIF missing: {args.source_cif}")
    if args.box_size <= 0 or args.exhaustiveness <= 0 or args.num_modes <= 0:
        raise ValueError("box size, exhaustiveness, and num-modes must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("seeds must be unique")

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    reference = extract_template_ligand(
        args.source_cif,
        chain_id="A",
        ccd_code="SAH",
        template_smiles=SAH_SMILES,
    )
    reference_sdf = out_dir / "sah_reference_8rbl.sdf"
    _write_sdf(reference.mol, reference_sdf)
    center = heavy_atom_centroid(reference.mol)

    receptor_pdbqt = receptor_to_pdbqt(args.receptor_pdb, out_dir / "receptor.pdbqt")
    ligand_pdbqt = ligand_to_pdbqt(reference_sdf, out_dir / "sah_input.pdbqt")
    vina_binary = find_bin("vina").path

    records: list[dict[str, Any]] = []
    for seed in args.seeds:
        pose_pdbqt = out_dir / f"sah_seed_{seed}.pdbqt"
        poses = run_vina(
            receptor_pdbqt=receptor_pdbqt,
            ligand_pdbqt=ligand_pdbqt,
            out_pdbqt=pose_pdbqt,
            center=center,
            size=(args.box_size, args.box_size, args.box_size),
            config=VinaConfig(
                exhaustiveness=args.exhaustiveness,
                num_modes=args.num_modes,
                seed=seed,
            ),
            binary_path=vina_binary,
        )
        if not poses:
            raise RuntimeError(f"Vina returned no poses for seed {seed}")
        top_pose = poses[0]
        top_sdf = out_dir / f"sah_seed_{seed}_mode_1.sdf"
        pdbqt_to_sdf(pose_pdbqt, top_sdf, mode_index=top_pose.mode)
        supplied = Chem.SDMolSupplier(str(top_sdf), removeHs=False)
        docked = next((mol for mol in supplied if mol is not None), None)
        if docked is None:
            raise RuntimeError(f"could not read Vina top pose for seed {seed}")
        records.append(
            {
                "seed": seed,
                "top_mode": top_pose.mode,
                "affinity_kcal_mol": top_pose.affinity_kcal_mol,
                "heavy_atom_rmsd_a": symmetry_aware_heavy_atom_rmsd(reference.mol, docked),
                "pose_pdbqt": pose_pdbqt.name,
                "pose_sdf": top_sdf.name,
            }
        )

    rmsds = sorted(record["heavy_atom_rmsd_a"] for record in records)
    passing_runs = sum(rmsd <= 2.0 for rmsd in rmsds)
    median_rmsd = rmsds[len(rmsds) // 2]
    passed = passing_runs >= 2 and median_rmsd <= 2.0
    report = {
        "schema_version": 1,
        "analysis_kind": "L02_SAH_redocking_calibration",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "scope": "modelled 8RBL CSO268 receptor with deposited SAH removed",
        "inputs": {
            "receptor_pdb": str(args.receptor_pdb),
            "receptor_pdb_sha256": sha256(args.receptor_pdb),
            "source_cif": str(args.source_cif),
            "source_cif_sha256": sha256(args.source_cif),
            "reference_ligand": {
                "pdb_id": reference.pdb_id,
                "chain_id": reference.chain_id,
                "ccd_code": reference.ccd_code,
                "altloc": reference.altloc,
                "n_heavy": reference.n_heavy,
                "template_smiles": SAH_SMILES,
            },
        },
        "vina": {
            "binary": str(vina_binary),
            "version": _vina_version(vina_binary),
            "exhaustiveness": args.exhaustiveness,
            "num_modes": args.num_modes,
            "box_center_a": [round(value, 4) for value in center],
            "box_size_a": [args.box_size] * 3,
            "box_definition": "centroid of deposited 8RBL chain-A SAH heavy atoms",
        },
        "runs": records,
        "gate": {
            "criterion": "at least 2 of 3 top poses at <=2.0 A and median <=2.0 A heavy-atom RMSD",
            "n_runs": len(records),
            "n_top_poses_at_or_below_2a": passing_runs,
            "median_top_pose_rmsd_a": median_rmsd,
            "passed": passed,
            "next_action": "allow 40-ligand screen" if passed else "stop; revise receptor/preparation protocol",
        },
        "limitations": [
            "This is a modelled cofactor-removed receptor, not a deposited ligand-free state.",
            "A passed redocking gate validates only this SAH-pocket Vina setup, not CASP submission readiness.",
        ],
    }
    report_path = out_dir / "redocking_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["gate"], indent=2))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
