"""Phase-2 ligand-series complex specs, as released 2026-08-07 (news "Updates for R2386 and L01/L02").

The organizers replaced the flat binder list with one line per *complex*::

    CASP target,ligand code,canonical_smiles,stoichiometry,ligand code,canonical_smiles,stoichiometry
    L010016,HTX00050570,Cn1c(CC[NH3+])nc2c(F)cccc21,2,ZN,[Zn++],1

The second triple is the receptor's constitutive cofactor — a catalytic Zn for
every BFT1 structure (L01), an SFG for every MmaA1 co-crystal (L02) — and the
first triple's stoichiometry is how many copies of the fragment sit in that
structure. Expanded, one row becomes the per-target SMILES file the organizers
ship in ``L0x.smiles.tgz`` and the ``LIGAND`` records of Example 6.1::

    ID Name SMILES Task
    1 HTX00050570 Cn1c(CC[NH3+])nc2c(F)cccc21 P
    2 HTX00050570 Cn1c(CC[NH3+])nc2c(F)cccc21 P
    3 ZN [Zn++] P

so the expansion here IS the submission's ligand block order: copies first,
cofactor last, ``mdl_id`` counting from 1 across both.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

#: Cofactor names that are PDB chemical-component ids. Folding these by CCD
#: rather than SMILES keeps the metal's formal charge and coordination geometry
#: out of the SMILES round-trip, which drops both.
COFACTOR_CCD: frozenset[str] = frozenset({"ZN", "SFG"})

_HEADER_PREFIX = "CASP target"


@dataclass(frozen=True)
class LigandEntry:
    """One ``LIGAND`` record of a phase-2 complex, in submission order."""

    mdl_id: int
    name: str
    smiles: str
    is_cofactor: bool

    @property
    def ccd_code(self) -> str | None:
        """CCD code to fold this entry by, or None when it must go in as SMILES."""
        return self.name if self.name in COFACTOR_CCD else None


@dataclass(frozen=True)
class ComplexSpec:
    """One phase-2 target: a receptor plus every ligand copy bound in it."""

    casp_id: str
    entries: tuple[LigandEntry, ...]

    @property
    def binder(self) -> LigandEntry:
        """The library fragment being assessed (all copies share its identity)."""
        return self.entries[0]

    @property
    def copies(self) -> int:
        return sum(1 for e in self.entries if not e.is_cofactor)

    @property
    def cofactors(self) -> tuple[LigandEntry, ...]:
        return tuple(e for e in self.entries if e.is_cofactor)


def parse_stage2_csv(text: str) -> list[ComplexSpec]:
    """Parse ``L0x.smiles.stage2.csv`` into one :class:`ComplexSpec` per row.

    Columns are read positionally: the header repeats ``ligand code`` /
    ``canonical_smiles`` / ``stoichiometry`` for every component block, so names
    cannot disambiguate them. Any number of trailing blocks is accepted; every
    block after the first is treated as a cofactor.
    """
    rows = list(csv.reader(StringIO(text)))
    if not rows or not rows[0] or not rows[0][0].startswith(_HEADER_PREFIX):
        raise ValueError(f"not a phase-2 stage-2 CSV: header={rows[0] if rows else None!r}")

    specs: list[ComplexSpec] = []
    for row in rows[1:]:
        if not row or not row[0].strip():
            continue
        casp_id = row[0].strip()
        blocks = row[1:]
        if len(blocks) % 3 or not blocks:
            raise ValueError(f"{casp_id}: expected triples of (code, smiles, stoichiometry), got {row!r}")
        entries: list[LigandEntry] = []
        mdl_id = 1
        for block_index in range(len(blocks) // 3):
            name, smiles, count = (c.strip() for c in blocks[block_index * 3 : block_index * 3 + 3])
            if not count.isdigit() or int(count) < 1:
                raise ValueError(f"{casp_id}: bad stoichiometry {count!r} for {name!r}")
            for _ in range(int(count)):
                entries.append(
                    LigandEntry(
                        mdl_id=mdl_id,
                        name=name,
                        smiles=smiles,
                        is_cofactor=block_index > 0,
                    )
                )
                mdl_id += 1
        specs.append(ComplexSpec(casp_id=casp_id, entries=tuple(entries)))
    return specs


def parse_smiles_txt(text: str) -> tuple[tuple[int, str, str, str], ...]:
    """Parse a per-target ``<casp_id>.smiles.txt`` into ``(ID, Name, SMILES, Task)`` rows."""
    rows: list[tuple[int, str, str, str]] = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) != 4 or fields[0] == "ID":
            continue
        rows.append((int(fields[0]), fields[1], fields[2], fields[3]))
    return tuple(rows)


def verify_against_smiles_files(specs: list[ComplexSpec], smiles_dir: Path) -> list[str]:
    """Cross-check every spec against the organizers' per-target SMILES file.

    Returns one message per disagreement; an empty list means the CSV expansion
    reproduces the shipped files exactly, which is the only evidence that our
    ``LIGAND`` numbering matches what the verifier will look up.
    """
    problems: list[str] = []
    for spec in specs:
        path = smiles_dir / f"{spec.casp_id}.smiles.txt"
        if not path.is_file():
            problems.append(f"{spec.casp_id}: no {path.name} in {smiles_dir}")
            continue
        shipped = parse_smiles_txt(path.read_text(encoding="utf-8"))
        ours = tuple((e.mdl_id, e.name, e.smiles) for e in spec.entries)
        theirs = tuple((mdl_id, name, smiles) for mdl_id, name, smiles, _ in shipped)
        if ours != theirs:
            problems.append(f"{spec.casp_id}: CSV expands to {ours} but {path.name} has {theirs}")
    return problems


def load_complex_specs(csv_path: Path, *, smiles_dir: Path | None = None) -> list[ComplexSpec]:
    """Read the stage-2 CSV, verifying it against the shipped SMILES files when available."""
    specs = parse_stage2_csv(csv_path.read_text(encoding="utf-8"))
    if smiles_dir is not None:
        problems = verify_against_smiles_files(specs, smiles_dir)
        if problems:
            raise ValueError(
                f"{csv_path.name} disagrees with {smiles_dir}:\n  " + "\n  ".join(problems[:5])
            )
    return specs


__all__ = [
    "COFACTOR_CCD",
    "ComplexSpec",
    "LigandEntry",
    "load_complex_specs",
    "parse_smiles_txt",
    "parse_stage2_csv",
    "verify_against_smiles_files",
]
