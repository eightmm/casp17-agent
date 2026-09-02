"""Create chemistry and receptor-state audit tables for the L01/L02 smoke plan."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import gemmi
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdFingerprintGenerator

from casp17.io.target import Ligand, Target, load_target

RUN_DIR = Path(__file__).resolve().parent
ROOT = RUN_DIR.parents[1]
FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
CARBOXYL = Chem.MolFromSmarts("[CX3](=O)[O;H1,-1]")
assert CARBOXYL is not None


@dataclass(frozen=True)
class Candidate:
    target_id: str
    ligand: Ligand
    mol: Chem.Mol
    group: str
    role: str
    paired_to: str | None = None

    @property
    def mw(self) -> float:
        return float(Descriptors.MolWt(self.mol))  # type: ignore[attr-defined]

    @property
    def heavy_atoms(self) -> int:
        return self.mol.GetNumHeavyAtoms()

    @property
    def formal_charge(self) -> int:
        return Chem.GetFormalCharge(self.mol)

    @property
    def hetero_atoms(self) -> int:
        return sum(
            atom.GetAtomicNum() not in (1, 6)
            for atom in self.mol.GetAtoms()  # type: ignore[no-untyped-call]
        )


def _ligand_mol(ligand: Ligand) -> Chem.Mol:
    mol = Chem.MolFromSmiles(ligand.smiles)
    if mol is None:
        raise ValueError(f"{ligand.name}: invalid accepted SMILES")
    return mol


def _diverse_pick(candidates: list[Candidate], n: int) -> list[Candidate]:
    """Deterministic max-min selection; this orders a panel, not binding priority."""
    if n > len(candidates):
        raise ValueError(f"requested {n} candidates from a pool of {len(candidates)}")
    ordered = sorted(candidates, key=lambda candidate: candidate.ligand.name)
    chosen = [ordered[0]]
    fingerprints = {candidate.ligand.name: FP.GetFingerprint(candidate.mol) for candidate in ordered}
    while len(chosen) < n:
        chosen_names = {candidate.ligand.name for candidate in chosen}
        remaining = [candidate for candidate in ordered if candidate.ligand.name not in chosen_names]
        best = max(
            remaining,
            key=lambda candidate: (
                min(
                    1.0 - DataStructs.TanimotoSimilarity(
                        fingerprints[candidate.ligand.name], fingerprints[prior.ligand.name]
                    )
                    for prior in chosen
                ),
                candidate.ligand.name,
            ),
        )
        chosen.append(best)
    return chosen


def _matched_controls(
    prior: list[Candidate], pool: list[Candidate], *, match_formal_charge: bool
) -> list[Candidate]:
    """Match controls on simple label-blind molecular properties, once each."""
    remaining = list(pool)
    controls: list[Candidate] = []
    for candidate in prior:
        control = min(
            remaining,
            key=lambda other: (
                abs(candidate.formal_charge - other.formal_charge) if match_formal_charge else 0,
                abs(candidate.mw - other.mw),
                abs(candidate.heavy_atoms - other.heavy_atoms),
                abs(candidate.hetero_atoms - other.hetero_atoms),
                other.ligand.name,
            ),
        )
        remaining.remove(control)
        controls.append(
            Candidate(
                target_id=control.target_id,
                ligand=control.ligand,
                mol=control.mol,
                group=control.group,
                role="property_matched_control",
                paired_to=candidate.ligand.name,
            )
        )
    return controls


def _build_panel(target: Target) -> tuple[list[Candidate], dict[str, object]]:
    all_candidates = [
        Candidate(target.target_id, ligand, _ligand_mol(ligand), group="all", role="unselected")
        for ligand in target.ligands
    ]
    if target.target_id == "L01":
        group_name = "carboxyl_ZBG_prior"
        prior_pool = [
            Candidate(target.target_id, row.ligand, row.mol, group_name, "chemistry_prior")
            for row in all_candidates
            if row.mol.HasSubstructMatch(CARBOXYL)
        ]
        control_pool = [row for row in all_candidates if not row.mol.HasSubstructMatch(CARBOXYL)]
        rationale = "Carboxyl is a preselected zinc-binding hypothesis; this is not an exhaustive zinc-binding-group classification or a binding label."
    elif target.target_id == "L02":
        group_name = "formally_cationic_channel_prior"
        prior_pool = [
            Candidate(target.target_id, row.ligand, row.mol, group_name, "chemistry_prior")
            for row in all_candidates
            if row.formal_charge > 0
        ]
        control_pool = [row for row in all_candidates if row.formal_charge <= 0]
        rationale = "Supplied formal charge is a heterogeneous input-state comparator, not an assay-pH protonation or causal affinity assertion."
    else:
        raise ValueError(f"unsupported target {target.target_id}")
    prior = _diverse_pick(prior_pool, 20)
    controls = _matched_controls(
        prior, control_pool, match_formal_charge=target.target_id == "L01"
    )
    return prior + controls, {
        "group": group_name,
        "prior_pool_size": len(prior_pool),
        "control_pool_size": len(control_pool),
        "panel_size": len(prior) + len(controls),
        "rationale": rationale,
        "selection": (
            "lexicographic seed plus deterministic Morgan-radius-2 max-min diversity; "
            "controls matched greedily by MW, heavy atoms, and hetero atoms"
            + (", and formal charge for L01" if target.target_id == "L01" else "")
        ),
    }


def _audit_library(target: Target, provenance: dict[str, object], panel_metadata: dict[str, object]) -> dict[str, object]:
    mols = [_ligand_mol(ligand) for ligand in target.ligands]
    quarantined = provenance.get("quarantined", [])
    if not isinstance(quarantined, list):
        raise ValueError("provenance quarantined field must be a list")
    charges = [Chem.GetFormalCharge(mol) for mol in mols]
    heavy = [mol.GetNumHeavyAtoms() for mol in mols]
    mw = [float(Descriptors.MolWt(mol)) for mol in mols]  # type: ignore[attr-defined]
    return {
        "target_id": target.target_id,
        "accepted_ligands": len(target.ligands),
        "quarantined_ligands": len(quarantined),
        "task_codes_set": sum(ligand.task is not None for ligand in target.ligands),
        "formal_charge_counts": dict(sorted(Counter(charges).items())),
        "heavy_atom_min_median_max": [min(heavy), sorted(heavy)[len(heavy) // 2], max(heavy)],
        "mw_min_median_max": [round(min(mw), 3), round(sorted(mw)[len(mw) // 2], 3), round(max(mw), 3)],
        "d2o_controls": [ligand.name for ligand in target.ligands if ligand.smiles == "[2H]O[2H]"],
        "panel": panel_metadata,
    }


def _audit_structure(pdb_id: str) -> dict[str, object]:
    path = ROOT / "data" / "templates" / "_raw" / "holo_pdb_cif" / f"{pdb_id}.cif.gz"
    structure = gemmi.read_structure(str(path))
    target_residues: list[dict[str, object]] = []
    names = {"ZN", "SAM", "SAH", "SFG", "CSO", "CYS"}
    for model in structure:
        for chain in model:
            for residue in chain:
                if residue.name in names:
                    target_residues.append(
                        {"chain": chain.name, "resname": residue.name, "seqid": residue.seqid.num}
                    )
    counts = Counter(item["resname"] for item in target_residues)
    return {
        "pdb_id": pdb_id,
        "path": str(path.relative_to(ROOT)),
        "residue_counts": dict(sorted(counts.items())),
        "relevant_residues": target_residues,
    }


def _write_l02_mapping(target: Target) -> dict[str, object]:
    """Map the 271-residue CASP L02 sequence to deposited MmaA1 residue IDs."""
    path = ROOT / "data" / "templates" / "_raw" / "holo_pdb_cif" / "8RBL.cif.gz"
    chain = gemmi.read_structure(str(path))[0]["A"]
    polymer = list(chain.get_polymer())
    deposited_sequence = gemmi.one_letter_code([residue.name for residue in polymer])
    # Gemmi encodes the oxidized cysteine residue CSO as X. For sequence
    # alignment only, restore its parent amino-acid identity while retaining the
    # deposited CSO annotation in the emitted mapping table.
    pdb_sequence = "".join(
        "C" if residue.name == "CSO" else letter
        for residue, letter in zip(polymer, deposited_sequence, strict=True)
    )
    target_sequence = target.chains[0].sequence
    if pdb_sequence != target_sequence:
        raise ValueError("L02 target sequence does not exactly match 8RBL chain A polymer sequence")
    out = RUN_DIR / "l02_target_to_8rbl_mapping.tsv"
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["target_position", "target_residue", "pdb_chain", "pdb_resname", "pdb_seqid", "pdb_icode"],
            delimiter="\t",
        )
        writer.writeheader()
        for position, (target_residue, pdb_residue) in enumerate(
            zip(target_sequence, polymer, strict=True), start=1
        ):
            writer.writerow(
                {
                    "target_position": position,
                    "target_residue": target_residue,
                    "pdb_chain": chain.name,
                    "pdb_resname": pdb_residue.name,
                    "pdb_seqid": pdb_residue.seqid.num,
                    "pdb_icode": pdb_residue.seqid.icode.strip(),
                }
            )
    residue = polymer[252]
    return {
        "target_chain": "A",
        "sequence_identity": 1.0,
        "normalization": "CSO is treated as cysteine for sequence identity only; deposited residue identity remains CSO.",
        "target_position": 253,
        "target_residue": target_sequence[252],
        "pdb_id": "8RBL",
        "pdb_chain": chain.name,
        "pdb_resname": residue.name,
        "pdb_seqid": residue.seqid.num,
        "pdb_icode": residue.seqid.icode.strip(),
    }


def _entry_date(target_id: str) -> str:
    page = (RUN_DIR / f"target_{target_id.lower()}_official.html").read_text(encoding="utf-8")
    match = re.search(r"Entry Date:</b></td>\s*<td>(\d{4}-\d{2}-\d{2})</td>", page)
    if match is None:
        raise ValueError(f"could not parse Entry Date from {target_id} target snapshot")
    return match.group(1)


def _release_audit() -> dict[str, object]:
    target_dates = {target_id: _entry_date(target_id) for target_id in ("L01", "L02")}
    pdb_dates: dict[str, str] = {}
    for pdb_id in ("8WEM", "9XVH", "8RAQ", "8RBL"):
        metadata = json.loads((RUN_DIR / f"pdb_{pdb_id}_metadata.json").read_text(encoding="utf-8"))
        pdb_dates[pdb_id] = metadata["rcsb_accession_info"]["initial_release_date"][:10]
    return {
        "target_entry_dates": target_dates,
        "pdb_release_dates": pdb_dates,
        "eligible_before_both_target_entries": {
            pdb_id: all(release_date < entry_date for entry_date in target_dates.values())
            for pdb_id, release_date in pdb_dates.items()
        },
        "comparison_rule": "PDB initial release date must be strictly earlier than the CASP target entry date.",
    }


def _write_panel(rows: list[Candidate]) -> None:
    path = RUN_DIR / "candidate_panels.tsv"
    fieldnames = [
        "target_id", "role", "group", "paired_to", "casp_id", "ligand_index", "smiles",
        "mw", "heavy_atoms", "formal_charge", "hetero_atoms",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "target_id": row.target_id,
                    "role": row.role,
                    "group": row.group,
                    "paired_to": row.paired_to or "",
                    "casp_id": row.ligand.name,
                    "ligand_index": row.ligand.index,
                    "smiles": row.ligand.smiles,
                    "mw": f"{row.mw:.3f}",
                    "heavy_atoms": row.heavy_atoms,
                    "formal_charge": row.formal_charge,
                    "hetero_atoms": row.hetero_atoms,
                }
            )


def main() -> None:
    targets: dict[str, Target] = {}
    provenance: dict[str, dict[str, object]] = {}
    panels: list[Candidate] = []
    library_audit: dict[str, object] = {}
    for target_id in ("L01", "L02"):
        target_dir = ROOT / "data" / "targets" / target_id
        target = load_target(target_dir / "screening.accepted.yaml")
        prov = json.loads((target_dir / "screening.provenance.json").read_text(encoding="utf-8"))
        panel, panel_metadata = _build_panel(target)
        targets[target_id] = target
        provenance[target_id] = prov
        panels.extend(panel)
        library_audit[target_id] = _audit_library(target, prov, panel_metadata)

    _write_panel(panels)
    (RUN_DIR / "library_audit.json").write_text(
        json.dumps(library_audit, indent=2) + "\n", encoding="utf-8"
    )
    receptor_audit = {
        pdb_id: _audit_structure(pdb_id) for pdb_id in ("8WEM", "9XVH", "8RAQ", "8RBL")
    }
    (RUN_DIR / "receptor_audit.json").write_text(
        json.dumps(receptor_audit, indent=2) + "\n", encoding="utf-8"
    )
    result = {
        "decision": "No immediate ligand-docking screen is selected. L02 is the first receptor-calibration route using observed CSO268+SAH 8RBL; 8RAQ CYS268+SAM is a sensitivity/redocking state, not a hybrid receptor component.",
        "reason": [
            "The exact sequence mapping places target C253 at 8RBL chain A CSO268; 8RBL also contains SAH, an experimentally observed cofactor state.",
            "Retained SAH occupies the observed cofactor state, so a ligand docking site and cofactor-overlap rule must be specified before screening the prepared 40-ligand panel.",
            "8RAQ is a 1.4-Angstrom MmaA1-SAM experimental structure with CYS268 and is reserved as a sensitivity state plus SAM redocking control.",
            "L01 has exact experimental structures with catalytic ZN, but unconstrained Vina energy is not a metal-coordination-aware affinity surrogate.",
        ],
        "decision_rubric": {
            "experimental_target_state_available": {"L01": 2, "L02": 2},
            "positive_control_available": {"L01": 0, "L02": 2},
            "standard_docking_score_interpretability": {"L01": 0, "L02": 1},
            "pre_entry_release_eligibility": {"L01": 2, "L02": 2},
            "total": {"L01": 4, "L02": 7},
            "interpretation": "Operational receptor-calibration prioritization only; these are not biological evidence of ligandability or authorization for ligand docking."
        },
        "non_claim": "No docking, cofolding, affinity prediction, ligand ranking, or ligand-docking protocol was executed by this run.",
        "sources": [
            {"id": "PDB:8RAQ", "url": "https://www.rcsb.org/structure/8RAQ"},
            {"id": "PDB:8RBL", "url": "https://www.rcsb.org/structure/8RBL"},
            {"id": "PDB:8WEM", "url": "https://www.rcsb.org/structure/8WEM"},
            {"id": "PDB:9XVH", "url": "https://www.rcsb.org/structure/9XVH"},
            {"id": "CASP17:L01", "url": "https://predictioncenter.org/casp17/target.cgi?id=221&view=ligand"},
            {"id": "CASP17:L02", "url": "https://predictioncenter.org/casp17/target.cgi?id=222&view=all"},
        ],
    }
    (RUN_DIR / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (RUN_DIR / "release_audit.json").write_text(
        json.dumps(_release_audit(), indent=2) + "\n", encoding="utf-8"
    )
    (RUN_DIR / "l02_mapping_summary.json").write_text(
        json.dumps(_write_l02_mapping(targets["L02"]), indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
