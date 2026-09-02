"""Deterministic experimental-receptor materialization for ligand-series work.

This module deliberately stops before PDBQT conversion.  Standard Vina
preparation cannot be assumed to preserve zinc coordination, oxidized cysteine,
or a retained SAM/SAH cofactor.  The output is an auditable PDB reference plus
an inventory that records every retained non-polymer component.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import gemmi
import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel, Field, field_validator, model_validator

from casp17.io.target import Target, load_target


class ComponentSpec(BaseModel):
    resname: str = Field(min_length=1, max_length=3)
    seqid: int
    role: str = Field(min_length=1)

    @field_validator("resname")
    @classmethod
    def _upper(cls, value: str) -> str:
        return value.upper()


class TargetResidueSpec(BaseModel):
    target_position: int = Field(ge=1)
    target_resname: str = Field(min_length=1, max_length=1)
    pdb_seqid: int
    pdb_resname: str = Field(min_length=1, max_length=3)

    @field_validator("target_resname", "pdb_resname")
    @classmethod
    def _upper(cls, value: str) -> str:
        return value.upper()


class ReferenceStateSpec(BaseModel):
    state_id: str = Field(pattern=r"^[a-z0-9_]+$")
    pdb_id: str = Field(pattern=r"^[0-9A-Za-z]{4}$")
    cif_path: str
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    model: int = Field(default=1, ge=1)
    chain_id: str = Field(min_length=1)
    retained_components: list[ComponentSpec] = Field(default_factory=list)
    observed: bool
    purpose: str = Field(min_length=1)
    ligand_docking_allowed: bool = False
    metal_aware_required: bool = False
    target_residue: TargetResidueSpec | None = None
    limitations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _guard_science_boundary(self) -> ReferenceStateSpec:
        components = {(item.resname, item.seqid) for item in self.retained_components}
        if self.ligand_docking_allowed:
            raise ValueError("reference-state manifests cannot authorize ligand docking")
        if ("CSO", 268) in components and any(item.resname == "SAM" for item in self.retained_components):
            raise ValueError("CSO268+SAM hybrid reference state is prohibited")
        if self.metal_aware_required and not any(item.resname == "ZN" for item in self.retained_components):
            raise ValueError("metal_aware_required state must retain a ZN component")
        return self


class ReferenceEnsemble(BaseModel):
    schema_version: int = 1
    target_id: str
    states: list[ReferenceStateSpec] = Field(min_length=1)


@dataclass(frozen=True)
class PreparedReferenceState:
    state_id: str
    receptor_pdb: Path
    inventory_json: Path
    preparation_json: Path


_THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "CSO": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L",
    "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T",
    "TRP": "W", "TYR": "Y", "VAL": "V",
}


def load_reference_ensemble(path: Path) -> ReferenceEnsemble:
    return ReferenceEnsemble.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def prepare_reference_ensemble(
    *, target_yaml: Path, ensemble_yaml: Path, out_dir: Path
) -> list[PreparedReferenceState]:
    """Materialize audited reference receptors without invoking a docking backend."""
    target = load_target(target_yaml)
    ensemble = load_reference_ensemble(ensemble_yaml)
    if ensemble.target_id != target.target_id:
        raise ValueError(
            f"ensemble target_id {ensemble.target_id!r} does not match target {target.target_id!r}"
        )
    results: list[PreparedReferenceState] = []
    for state in ensemble.states:
        source = (ensemble_yaml.parent / state.cif_path).resolve()
        data_root = ensemble_yaml.parents[2].resolve()
        allowed_root = (data_root / "templates" / "_raw" / "holo_pdb_cif").resolve()
        if not source.is_relative_to(allowed_root):
            raise ValueError(f"{state.state_id}: source CIF must stay under {allowed_root}")
        results.append(_prepare_state(target=target, state=state, source=source, out_dir=out_dir))
    return results


def _prepare_state(
    *, target: Target, state: ReferenceStateSpec, source: Path, out_dir: Path
) -> PreparedReferenceState:
    if not source.is_file():
        raise FileNotFoundError(f"{state.state_id}: source CIF missing: {source}")
    source_sha = _sha256(source)
    if source_sha != state.source_sha256:
        raise ValueError(f"{state.state_id}: source CIF SHA-256 does not match config")
    structure = gemmi.read_structure(str(source))
    if state.model > len(structure):
        raise ValueError(f"{state.state_id}: model {state.model} not present in {source.name}")
    model = structure[state.model - 1]
    try:
        chain = model[state.chain_id]
    except KeyError as exc:
        raise ValueError(f"{state.state_id}: chain {state.chain_id!r} not present") from exc

    polymer = list(chain.get_polymer())
    if not polymer:
        raise ValueError(f"{state.state_id}: selected chain has no polymer residues")
    target_sequence = target.chains[0].sequence
    normalized_sequence = "".join(_THREE_TO_ONE.get(residue.name, "X") for residue in polymer)
    sequence_match = normalized_sequence == target_sequence
    if state.target_residue is not None:
        _validate_target_residue(target_sequence, polymer, state.target_residue, state.state_id)
        if not sequence_match:
            raise ValueError(f"{state.state_id}: target sequence does not exactly match selected polymer")

    polymer_keys = {(residue.name, residue.seqid.num, residue.seqid.icode) for residue in polymer}
    retained = {(component.resname, component.seqid) for component in state.retained_components}
    actual_components = {(residue.name, residue.seqid.num) for residue in chain}
    missing = retained - actual_components
    if missing:
        raise ValueError(f"{state.state_id}: requested retained components missing: {sorted(missing)}")

    state_dir = out_dir / state.state_id
    state_dir.mkdir(parents=True, exist_ok=True)
    receptor_pdb = state_dir / "receptor.pdb"
    inventory_json = state_dir / "inventory.json"
    preparation_json = state_dir / "preparation.json"
    selected_residues = [
        residue
        for residue in chain
        if (residue.name, residue.seqid.num, residue.seqid.icode) in polymer_keys
        or (residue.name, residue.seqid.num) in retained
    ]
    receptor_pdb.write_text(_render_pdb(chain.name, selected_residues), encoding="utf-8")

    inventory = {
        "pdb_id": state.pdb_id.upper(),
        "model": state.model,
        "chain": chain.name,
        "polymer_residue_count": len(polymer),
        "normalized_polymer_sequence": normalized_sequence,
        "target_sequence_exact_match": sequence_match,
        "retained_components": [
            {"resname": residue.name, "seqid": residue.seqid.num}
            for residue in chain
            if (residue.name, residue.seqid.num) in retained
        ],
    }
    inventory_json.write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    preparation = {
        "schema_version": 1,
        "state_id": state.state_id,
        "source": {"path": str(source), "sha256": source_sha, "pdb_id": state.pdb_id.upper()},
        "selection": {"model": state.model, "chain": chain.name, "water_removed": True},
        "observed": state.observed,
        "purpose": state.purpose,
        "ligand_docking_allowed": state.ligand_docking_allowed,
        "metal_aware_required": state.metal_aware_required,
        "limitations": state.limitations,
        "outputs": {
            "receptor_pdb": receptor_pdb.name,
            "receptor_pdb_sha256": _sha256(receptor_pdb),
            "inventory": inventory_json.name,
        },
    }
    preparation_json.write_text(json.dumps(preparation, indent=2) + "\n", encoding="utf-8")
    return PreparedReferenceState(state.state_id, receptor_pdb, inventory_json, preparation_json)


def _validate_target_residue(
    target_sequence: str, polymer: list[gemmi.Residue], residue: TargetResidueSpec, state_id: str
) -> None:
    if residue.target_position > len(target_sequence):
        raise ValueError(f"{state_id}: target residue position exceeds target sequence")
    selected = polymer[residue.target_position - 1]
    if target_sequence[residue.target_position - 1] != residue.target_resname:
        raise ValueError(f"{state_id}: target residue identity does not match config")
    if selected.name != residue.pdb_resname or selected.seqid.num != residue.pdb_seqid:
        raise ValueError(f"{state_id}: PDB residue mapping does not match config")


def _render_pdb(chain_id: str, residues: list[gemmi.Residue]) -> str:
    lines: list[str] = []
    serial = 1
    emitted_polymer = False
    for residue in residues:
        record = "ATOM  " if residue.name in _THREE_TO_ONE else "HETATM"
        if record == "HETATM" and emitted_polymer:
            lines.append("TER")
            emitted_polymer = False
        if record == "ATOM  ":
            emitted_polymer = True
        for atom in _highest_occupancy_atoms(residue):
            element = atom.element.name.strip() or atom.name.strip()[:1]
            icode = residue.seqid.icode.strip() or " "
            lines.append(
                f"{record}{serial:5d} {atom.name:>4} {residue.name:>3} {chain_id[:1]:1}"
                f"{residue.seqid.num:4d}{icode:1}   {atom.pos.x:8.3f}{atom.pos.y:8.3f}"
                f"{atom.pos.z:8.3f}{atom.occ:6.2f}{atom.b_iso:6.2f}          {element:>2}"
            )
            serial += 1
    if emitted_polymer:
        lines.append("TER")
    return "\n".join(lines) + "\n"


def _highest_occupancy_atoms(residue: gemmi.Residue) -> list[gemmi.Atom]:
    best: dict[str, gemmi.Atom] = {}
    for atom in residue:
        existing = best.get(atom.name)
        if existing is None or atom.occ > existing.occ:
            best[atom.name] = atom
    return [best[name] for name in sorted(best)]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


__all__ = [
    "PreparedReferenceState",
    "ReferenceEnsemble",
    "ReferenceStateSpec",
    "load_reference_ensemble",
    "prepare_reference_ensemble",
]
