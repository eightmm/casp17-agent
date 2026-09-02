"""LG submission validator (Stage 8 sibling).

Re-parses an LG file and verifies it against the on-disk spec
(``docs/lg_format.md``). Used both pre-flight (writer round-trip check) and
post-flight (sanity-check the file we're about to upload).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_AFFNTY_RE = re.compile(
    r"^AFFNTY\s+(?P<value>-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s+(?P<unit>aa|ra|lr)\s*$"
)
_LSCORE_RE = re.compile(r"^LSCORE\s+(?P<value>-?\d+(?:\.\d+)?)\s*$")
_LIGAND_RE = re.compile(r"^LIGAND\s+(?P<idx>\d+)\s+(?P<name>\S+)\s*$")
_MODEL_RE = re.compile(r"^MODEL\s+(?P<n>\d+)\s*$")
# Multi-conformation targets: 1-5 then 6,7,8,9,0 (tenth slot is the digit 0).
ENSEMBLE_MODEL_ORDER: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9, 0)
_COUNTS_RE = re.compile(r"^\s*(?P<atoms>\d+)\s+(?P<bonds>\d+)")


@dataclass(frozen=True)
class ValidationIssue:
    severity: str  # "error" | "warning"
    line_no: int  # 1-based; 0 for global issues
    message: str

    def __str__(self) -> str:
        return f"[{self.severity}] line {self.line_no}: {self.message}"


@dataclass(frozen=True)
class ValidationResult:
    issues: list[ValidationIssue]

    @property
    def ok(self) -> bool:
        return all(i.severity != "error" for i in self.issues)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "error"]


def validate_ts_text(text: str, *, max_models: int = 5) -> ValidationResult:
    """Validate a PFRMAT TS body: header records, MODEL/PARENT/TER/END, coordinates.

    TS carries no LIGAND/LSCORE/MDL section, so this is a separate parser rather
    than a mode of :func:`validate_lg_text`. HETATM is accepted alongside ATOM
    because solvent targets ask for the predicted ions and waters in the same
    file.
    """
    lines = text.splitlines()
    issues: list[ValidationIssue] = []

    def err(lineno: int, msg: str) -> None:
        issues.append(ValidationIssue("error", lineno, msg))

    if not lines:
        err(0, "file is empty")
        return ValidationResult(issues)
    if lines[0].rstrip() != "PFRMAT TS":
        err(1, f"first line must be 'PFRMAT TS'; got {lines[0]!r}")
        return ValidationResult(issues)

    target_seen = author_seen = method_seen = False
    model_numbers: list[int] = []
    in_model = False
    parent_seen = False
    atoms_in_model = 0
    ter_seen = False

    for i, raw in enumerate(lines[1:], start=2):
        line = raw.rstrip()
        if not line:
            continue
        if line.startswith("TARGET "):
            target_seen = True
        elif line.startswith("AUTHOR "):
            author_seen = True
        elif line.startswith("METHOD"):
            method_seen = True
        elif line.startswith("REMARK"):
            continue
        elif (m := _MODEL_RE.match(line)) is not None:
            if in_model:
                err(i, "MODEL opened while the previous MODEL was not closed by END")
            in_model = True
            parent_seen = False
            atoms_in_model = 0
            ter_seen = False
            model_numbers.append(int(m.group("n")))
        elif line.startswith("PARENT"):
            if not in_model:
                err(i, "PARENT outside a MODEL")
            parent_seen = True
        elif line.startswith(("ATOM  ", "HETATM")):
            if not in_model:
                err(i, "coordinate record outside a MODEL")
            atoms_in_model += 1
            b_factor = line[60:66].strip()
            if b_factor:
                try:
                    value = float(b_factor)
                except ValueError:
                    err(i, f"unparseable B-factor {b_factor!r}")
                else:
                    if not 0.0 <= value <= 100.0:
                        err(i, f"B-factor {value} outside [0, 100]")
        elif line.startswith("TER"):
            ter_seen = True
        elif line in {"END", "ENDMDL"}:
            if not in_model:
                err(i, "END outside a MODEL")
            else:
                if not parent_seen:
                    err(i, "MODEL ended without a PARENT record")
                if atoms_in_model == 0:
                    err(i, "MODEL ended without coordinates")
                if not ter_seen:
                    err(i, "MODEL ended without a TER record")
            in_model = False
        else:
            err(i, f"unrecognized record: {line[:40]!r}")

    if in_model:
        err(len(lines), "file ended inside a MODEL")
    if not target_seen:
        err(0, "missing TARGET record")
    if not author_seen:
        err(0, "missing AUTHOR record")
    if not method_seen:
        err(0, "missing METHOD record")
    if not model_numbers:
        err(0, "no MODEL blocks found")
    if len(model_numbers) > max_models:
        err(0, f"TS caps MODEL count at {max_models}; saw {len(model_numbers)}")
    if len(set(model_numbers)) != len(model_numbers):
        err(0, f"duplicate MODEL numbers: {model_numbers}")
    if model_numbers and model_numbers != list(range(1, len(model_numbers) + 1)):
        err(0, f"MODEL numbers must run 1..n in order; saw {model_numbers}")
    return ValidationResult(issues)


def validate_ts_file(path: Path, *, max_models: int = 5) -> ValidationResult:
    """Validate a TS file on disk."""
    return validate_ts_text(path.read_text(encoding="utf-8"), max_models=max_models)


def validate_lg_text(text: str, *, max_models: int = 5) -> ValidationResult:
    """Validate the LG body in memory. Returns one :class:`ValidationResult`.

    ``max_models`` is 10 for multi-conformation ("Ensmbl") targets, whose model
    numbers run 1-5 then 6,7,8,9,0 — the tenth slot is the literal digit 0, so
    the sequence is deliberately not contiguous at the end.
    """
    lines = text.splitlines()
    issues: list[ValidationIssue] = []
    expected_order = ENSEMBLE_MODEL_ORDER[:max_models] if max_models > 5 else None

    def err(lineno: int, msg: str) -> None:
        issues.append(ValidationIssue("error", lineno, msg))

    if not lines:
        err(0, "file is empty")
        return ValidationResult(issues)
    if lines[0].rstrip() != "PFRMAT LG":
        err(1, f"first line must be 'PFRMAT LG'; got {lines[0]!r}")
        return ValidationResult(issues)

    target_seen = author_seen = False
    method_seen = False
    model_indices: list[int] = []
    in_model = False
    in_mdl = False
    mdl_header_lines = 0
    mdl_atom_count = mdl_bond_count = 0
    mdl_atoms_read = mdl_bonds_read = 0
    expected_atoms = expected_bonds = 0
    saw_ter_in_model = False
    saw_ligand_in_model = False
    last_record_was_ligand = False
    mdl_finished = True
    current_lscore_seen = False

    for raw_idx, raw in enumerate(lines, start=1):
        line = raw.rstrip()
        # ---- File-level / pre-MODEL records ----
        if not in_model:
            if line.startswith("TARGET "):
                target_seen = True
                continue
            if line.startswith("AUTHOR "):
                author_seen = True
                continue
            if line.startswith("METHOD "):
                method_seen = True
                continue
            if line.startswith("PFRMAT "):
                if raw_idx != 1:
                    err(raw_idx, "PFRMAT must appear only on line 1")
                continue
            m = _MODEL_RE.match(line)
            if m:
                in_model = True
                idx = int(m.group("n"))
                if expected_order is not None:
                    pos = len(model_indices)
                    if pos < len(expected_order) and idx != expected_order[pos]:
                        err(
                            raw_idx,
                            f"ensemble MODEL numbers must follow "
                            f"{list(expected_order)}; got {idx} at position {pos + 1}",
                        )
                elif model_indices and idx != model_indices[-1] + 1:
                    err(
                        raw_idx,
                        f"MODEL numbers must be contiguous; got {idx} after {model_indices[-1]}",
                    )
                model_indices.append(idx)
                saw_ter_in_model = False
                saw_ligand_in_model = False
                last_record_was_ligand = False
                continue
            if line == "":
                continue
            if line == "END":  # trailing file-level END after all MODELs
                continue
            err(raw_idx, f"unexpected pre-MODEL line: {line!r}")
            continue

        # ---- Inside a MODEL block ----
        if line.startswith("REMARK ") or line.startswith("PARENT "):
            continue
        if line.startswith("ATOM ") or line.startswith("HETATM") or line.startswith("TER"):
            if line.startswith("TER"):
                saw_ter_in_model = True
            else:
                if saw_ligand_in_model:
                    err(raw_idx, "receptor ATOM/HETATM after LIGAND record")
                if len(line) >= 66:
                    try:
                        bfac = float(line[60:66])
                    except ValueError:
                        pass
                    else:
                        if not 0.0 <= bfac <= 100.0:
                            err(raw_idx, f"temperature factor {bfac} outside [0;100] (CASP rejects)")
            continue
        m = _LIGAND_RE.match(line)
        if m:
            if not saw_ter_in_model:
                err(raw_idx, "LIGAND seen before TER closes the receptor block")
            saw_ligand_in_model = True
            last_record_was_ligand = True
            current_lscore_seen = False
            mdl_finished = False
            in_mdl = False
            mdl_header_lines = 0
            mdl_atoms_read = mdl_bonds_read = 0
            continue
        m = _LSCORE_RE.match(line)
        if m:
            if not last_record_was_ligand:
                err(raw_idx, "LSCORE must follow LIGAND immediately")
            value = float(m.group("value"))
            if not (0.0 <= value <= 1.0):
                err(raw_idx, f"LSCORE out of [0, 1]: {value}")
            current_lscore_seen = True
            continue
        if last_record_was_ligand and not in_mdl and not mdl_finished:
            # Begin MDL block (3 header lines, then counts line).
            mdl_header_lines += 1
            if mdl_header_lines == 3:
                in_mdl = True  # next line should be counts
            continue
        if in_mdl and mdl_atom_count == 0 and mdl_bond_count == 0:
            cm = _COUNTS_RE.match(line)
            if not cm:
                err(raw_idx, f"MDL counts line malformed: {line!r}")
                in_mdl = False
                last_record_was_ligand = False
                continue
            mdl_atom_count = int(cm.group("atoms"))
            mdl_bond_count = int(cm.group("bonds"))
            expected_atoms = mdl_atom_count
            expected_bonds = mdl_bond_count
            mdl_atoms_read = mdl_bonds_read = 0
            continue
        if in_mdl and mdl_atoms_read < expected_atoms:
            mdl_atoms_read += 1
            if mdl_atoms_read == expected_atoms:
                pass
            continue
        if in_mdl and mdl_bonds_read < expected_bonds:
            mdl_bonds_read += 1
            continue
        if (
            in_mdl
            and mdl_bonds_read == expected_bonds
            and line.startswith("M  ")
            and line != "M  END"
        ):
            continue
        if in_mdl and line == "M  END":
            if mdl_atoms_read != expected_atoms:
                err(
                    raw_idx,
                    f"MDL atom count mismatch: read {mdl_atoms_read}, expected {expected_atoms}",
                )
            if mdl_bonds_read != expected_bonds:
                err(
                    raw_idx,
                    f"MDL bond count mismatch: read {mdl_bonds_read}, expected {expected_bonds}",
                )
            in_mdl = False
            last_record_was_ligand = False
            mdl_finished = True
            mdl_atom_count = mdl_bond_count = 0
            current_lscore_seen = current_lscore_seen
            continue
        m = _AFFNTY_RE.match(line)
        if m:
            value = float(m.group("value"))
            if value <= 0:
                err(raw_idx, f"AFFNTY value must be > 0; got {value}")
            continue
        if line == "END" or line == "ENDMDL":
            if not saw_ligand_in_model:
                err(raw_idx, "MODEL ended without a LIGAND record")
            in_model = False
            saw_ter_in_model = False
            saw_ligand_in_model = False
            last_record_was_ligand = False
            mdl_finished = True
            continue
        if line == "":
            continue
        err(raw_idx, f"unrecognized line inside MODEL: {line!r}")

    if not target_seen:
        err(0, "missing TARGET record")
    if not author_seen:
        err(0, "missing AUTHOR record")
    if not method_seen:
        err(0, "missing METHOD record")
    if not model_indices:
        err(0, "no MODEL blocks present")
    elif len(model_indices) > 1 and model_indices[0] != 1:
        err(0, f"multi-MODEL files must start at MODEL 1; first was {model_indices[0]}")
    elif not (1 <= model_indices[0] <= max_models):
        err(0, f"MODEL index must be in [1, {max_models}]; got {model_indices[0]}")
    if len(model_indices) > max_models:
        err(0, f"LG spec caps MODEL count at {max_models}; saw {len(model_indices)}")
    if len(set(model_indices)) != len(model_indices):
        err(0, f"duplicate MODEL numbers: {model_indices}")
    if in_model:
        err(0, "file ended mid-MODEL (no END)")
    return ValidationResult(issues)


def validate_lg_file(path: Path, *, max_models: int = 5) -> ValidationResult:
    return validate_lg_text(path.read_text(encoding="utf-8"), max_models=max_models)
