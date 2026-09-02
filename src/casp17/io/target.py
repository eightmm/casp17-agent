"""Target spec data model.

A target.yaml on disk maps to a `Target` pydantic model. Validation happens at
load time; downstream stages only ever consume validated `Target` instances.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

# Standard 1-letter alphabets. Protein keeps the canonical 20 + X; RNA/DNA carry
# their nucleotide letters and the IUPAC ambiguity code N. The validator picks
# the right alphabet from `molecule_type`.
_AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
_RNA_ALPHABET = "ACGUN"
_DNA_ALPHABET = "ACGTN"
_AA_RE = re.compile(rf"^[{_AA_ALPHABET}]+$")
_RNA_RE = re.compile(rf"^[{_RNA_ALPHABET}]+$")
_DNA_RE = re.compile(rf"^[{_DNA_ALPHABET}]+$")

MoleculeType = Literal["protein", "rna", "dna"]


class ProteinChain(BaseModel):
    """A single receptor chain (protein or nucleic acid).

    Class name is historical — the schema also carries RNA/DNA chains for
    nucleic-acid targets (e.g. CASP17 RNA-ligand riboswitches). ``molecule_type``
    selects the alphabet validator and downstream cofolder block type.
    """

    chain_id: str = Field(..., min_length=1, max_length=2)
    sequence: str = Field(..., min_length=1)
    copies: int = Field(1, ge=1)
    molecule_type: MoleculeType = "protein"

    @field_validator("sequence", mode="before")
    @classmethod
    def _strip_sequence(cls, v: str) -> str:
        # YAML block scalars deliver the sequence with line breaks; collapse them.
        return "".join(v.split()).upper()

    @model_validator(mode="after")
    def _validate_alphabet(self) -> ProteinChain:
        if self.molecule_type == "protein":
            regex, allowed = _AA_RE, _AA_ALPHABET
        elif self.molecule_type == "rna":
            regex, allowed = _RNA_RE, _RNA_ALPHABET
        else:
            regex, allowed = _DNA_RE, _DNA_ALPHABET
        if not regex.match(self.sequence):
            bad = sorted(set(self.sequence) - set(allowed))
            raise ValueError(
                f"non-standard residue letters for molecule_type={self.molecule_type}: {bad}"
            )
        return self


class CovalentLink(BaseModel):
    """Optional covalent attachment specification for reactive docking.

    Lets the user declare that the ligand binds via a covalent bond to a
    specific receptor residue (e.g. CYS123 SG). Lane C's reactive docking mode
    consumes this to mark the receptor's reactive atom and constrain the
    ligand's warhead atom into bonding distance.
    """

    chain_id: str = Field(..., min_length=1, max_length=2)
    resi: int = Field(..., ge=1)
    residue_name: str = Field(..., min_length=1, max_length=4)
    receptor_atom: str = Field(default="SG", min_length=1, max_length=4)
    # The ligand's warhead atom name (in the SDF) — set when the SMILES has
    # multiple electrophilic centres and the user wants to disambiguate.
    ligand_atom: str | None = None
    warhead_class: str | None = None  # e.g. "acrylamide", "epoxide", "boronate"


class Ligand(BaseModel):
    """A small-molecule ligand instance.

    `index` is the 1-based position from the CASP-provided SMILES file and is the
    value emitted in the LG `LIGAND <index> <name>` record.

    `task` is the per-ligand task code from the SMILES file column (ligand-series only):
    ``P`` = pose, ``A`` = affinity, ``PA`` = both. ``None`` for complex targets.
    """

    index: int = Field(..., ge=0)
    name: str = Field(..., min_length=1, max_length=10)
    smiles: str = Field(..., min_length=1)
    ccd_code: str | None = None
    is_ion: bool = False
    is_cofactor: bool = False
    covalent: CovalentLink | None = None
    task: Literal["P", "A", "PA"] | None = None


class AffinitySpec(BaseModel):
    """Affinity reporting requirement for this target, if any."""

    required: bool = False
    unit: Literal["aa", "ra", "lr"] = "aa"


class Target(BaseModel):
    """Full target spec."""

    target_id: str = Field(..., min_length=1)
    chains: list[ProteinChain] = Field(..., min_length=1)
    ligands: list[Ligand] = Field(..., min_length=1)
    affinity: AffinitySpec = AffinitySpec()
    notes: str | None = None
    # ``complex``: all ligands are co-bound (existing path).
    # ``ligand_series``: each ligand is an independent receptor+1-ligand job.
    experiment: Literal["complex", "ligand_series"] = "complex"

    @model_validator(mode="after")
    def _check_unique_indices(self) -> Target:
        seen: set[int] = set()
        for lig in self.ligands:
            if lig.index in seen:
                raise ValueError(f"duplicate ligand index {lig.index}")
            seen.add(lig.index)
        chains: set[str] = set()
        for ch in self.chains:
            if ch.chain_id in chains:
                raise ValueError(f"duplicate chain_id {ch.chain_id}")
            chains.add(ch.chain_id)
        return self


def load_target(path: Path) -> Target:
    """Load a target.yaml from disk, validate, and return a `Target`."""
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top-level must be a mapping")
    return Target.model_validate(raw)
