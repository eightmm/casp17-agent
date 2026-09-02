"""Independent verification of a ligand-series phase-2 bundle.

Every expectation here is re-derived from the organizers' published complex
table, never from the builder's bookkeeping — the point is to catch a builder
that is confidently wrong. The check that earns its keep is the per-copy formula
comparison: it is what detects an id/molecule mis-pairing, and phase 2 renumbers
ids often enough that this has already happened once.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from casp17.io.series_spec import ComplexSpec
from casp17.submit.series_stage2 import (
    MIN_COPY_CENTROID_A,
    MIN_COPY_CONTACT_A,
    model_name,
)
from casp17.submit.validator import validate_lg_text

_LIGAND_RE = re.compile(r"^LIGAND (?P<id>\d+) (?P<name>\S+)\s*$", re.M)
_LIGAND_BLOCK_RE = re.compile(
    r"^LIGAND (?P<id>\d+) (?P<name>\S+)\n(?:LSCORE [0-9.]+\n)?(?P<mdl>.*?^M  END\n)",
    re.S | re.M,
)


@dataclass(frozen=True)
class BundleReport:
    """Per-bundle verification outcome; ``ok`` gates submission."""

    target_id: str
    n_expected: int
    n_checked: int
    issues: dict[str, list[str]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.n_checked == self.n_expected and not self.issues


def verify_bundle(
    specs: list[ComplexSpec],
    models_dir: Path,
    *,
    target_id: str,
    group: int,
    author_code: str,
) -> BundleReport:
    """Check every staged model against the published spec for its complex."""
    issues: dict[str, list[str]] = {}

    expected = {model_name(spec.casp_id, group): spec for spec in specs}
    present = {p.name for p in models_dir.iterdir() if p.is_file()}
    for missing in sorted(set(expected) - present):
        issues.setdefault("_bundle", []).append(f"missing member {missing}")
    for extra in sorted(present - set(expected)):
        issues.setdefault("_bundle", []).append(f"unexpected member {extra}")

    receptors: dict[str, list[str]] = {}
    for name, spec in sorted(expected.items()):
        path = models_dir / name
        if not path.is_file():
            continue
        found = _verify_member(path.read_text(encoding="utf-8"), spec, author_code=author_code)
        receptor_key = found.pop("_receptor", "")
        receptors.setdefault(receptor_key, []).append(name)
        if found:
            issues[name] = sorted(found.values())

    if len(receptors) > 1:
        biggest = max(receptors.values(), key=len)
        for members in receptors.values():
            if members is biggest:
                continue
            for name in members:
                issues.setdefault(name, []).append("receptor differs from the bundle majority")

    return BundleReport(
        target_id=target_id,
        n_expected=len(expected),
        n_checked=len(present & set(expected)),
        issues=issues,
    )


def _verify_member(body: str, spec: ComplexSpec, *, author_code: str) -> dict[str, str]:
    """Return ``{code: message}`` for everything wrong with one LG file."""
    problems: dict[str, str] = {}
    lines = body.splitlines()

    if lines[:1] != ["PFRMAT LG"]:
        problems["pfrmat"] = f"line 1 must be 'PFRMAT LG', got {lines[0]!r}"
    if lines[1:2] != [f"TARGET {spec.casp_id}"]:
        problems["target"] = f"line 2 must be 'TARGET {spec.casp_id}', got {lines[1]!r}"
    if lines[2:3] != [f"AUTHOR {author_code}"]:
        problems["author"] = f"line 3 must be 'AUTHOR {author_code}', got {lines[2]!r}"
    if not any(line.startswith("METHOD ") for line in lines):
        problems["method"] = "no METHOD record"
    if sum(1 for line in lines if line.startswith("MODEL ")) != 1:
        problems["model"] = "phase 2 takes exactly one MODEL per complex"
    if lines[-1:] != ["END"]:
        problems["end"] = "file does not end with END"

    ter = next((i for i, line in enumerate(lines) if line == "TER"), None)
    first_ligand = next((i for i, line in enumerate(lines) if line.startswith("LIGAND ")), None)
    if ter is None:
        problems["ter"] = "no TER closing the receptor block"
    elif first_ligand is not None and ter > first_ligand:
        problems["ter_order"] = "TER must close the receptor before the first LIGAND"

    observed = [(int(m.group("id")), m.group("name")) for m in _LIGAND_RE.finditer(body)]
    wanted = [(e.mdl_id, e.name) for e in spec.entries]
    if observed != wanted:
        problems["ligand_records"] = f"LIGAND records {observed} != published {wanted}"

    problems.update(_verify_ligand_blocks(body, spec))

    result = validate_lg_text(body, max_models=1)
    if not result.ok:
        problems["validator"] = "; ".join(
            f"line {i.line_no}: {i.message}" for i in result.errors[:3]
        )

    for line in lines:
        if line.startswith(("ATOM", "HETATM")) and len(line) >= 66:
            try:
                bfactor = float(line[60:66])
            except ValueError:
                problems["bfactor"] = f"unparseable B-factor: {line[60:66]!r}"
                break
            if not 0.0 <= bfactor <= 100.0:
                problems["bfactor"] = f"B-factor out of [0, 100]: {bfactor}"
                break

    problems["_receptor"] = _receptor_fingerprint(lines)
    return problems


def _verify_ligand_blocks(body: str, spec: ComplexSpec) -> dict[str, str]:
    """Formula identity per copy, plus the copies-are-distinct-sites check."""
    problems: dict[str, str] = {}
    blocks = {int(m.group("id")): m.group("mdl") for m in _LIGAND_BLOCK_RE.finditer(body)}
    mols: dict[int, Chem.Mol] = {}
    for entry in spec.entries:
        block = blocks.get(entry.mdl_id)
        if block is None:
            problems[f"mdl_{entry.mdl_id}"] = f"ligand {entry.mdl_id}: no MDL block"
            continue
        mol = Chem.MolFromMolBlock(block, removeHs=False, sanitize=True)
        if mol is None:
            problems[f"mdl_{entry.mdl_id}"] = f"ligand {entry.mdl_id}: unreadable MDL block"
            continue
        mols[entry.mdl_id] = mol
        published = Chem.MolFromSmiles(entry.smiles)
        if published is None:
            problems[f"smiles_{entry.mdl_id}"] = f"ligand {entry.mdl_id}: unparseable published SMILES"
            continue
        want = rdMolDescriptors.CalcMolFormula(Chem.AddHs(published))
        got = rdMolDescriptors.CalcMolFormula(mol)
        if want != got:
            problems[f"formula_{entry.mdl_id}"] = (
                f"ligand {entry.mdl_id} ({entry.name}): formula {got} != published {want}"
            )

    groups: dict[str, list[int]] = {}
    for entry in spec.entries:
        groups.setdefault(entry.name, []).append(entry.mdl_id)
    for name, ids in groups.items():
        for i, first in enumerate(ids):
            for second in ids[i + 1 :]:
                if first not in mols or second not in mols:
                    continue
                gap = _centroid_gap(mols[first], mols[second])
                contact = _closest_contact(mols[first], mols[second])
                if gap < MIN_COPY_CENTROID_A or contact < MIN_COPY_CONTACT_A:
                    problems[f"copies_{first}_{second}"] = (
                        f"{name} copies {first}/{second} are not distinct sites "
                        f"(centroid {gap:.2f} A, closest contact {contact:.2f} A)"
                    )
    return problems


def _heavy_positions(mol: Chem.Mol) -> list[tuple[float, float, float]]:
    conf = mol.GetConformer(0)
    out: list[tuple[float, float, float]] = []
    for idx in range(mol.GetNumAtoms()):
        if mol.GetAtomWithIdx(idx).GetAtomicNum() <= 1:
            continue
        pos = conf.GetAtomPosition(idx)
        out.append((pos.x, pos.y, pos.z))
    return out


def _centroid_gap(first: Chem.Mol, second: Chem.Mol) -> float:
    import math

    a, b = _heavy_positions(first), _heavy_positions(second)
    if not a or not b:
        return math.inf
    ca = [sum(axis) / len(a) for axis in zip(*a, strict=True)]
    cb = [sum(axis) / len(b) for axis in zip(*b, strict=True)]
    return math.dist(ca, cb)


def _closest_contact(first: Chem.Mol, second: Chem.Mol) -> float:
    import math

    a, b = _heavy_positions(first), _heavy_positions(second)
    if not a or not b:
        return math.inf
    return min(math.dist(p, q) for p in a for q in b)


def _receptor_fingerprint(lines: list[str]) -> str:
    """Residue-level identity of the receptor, so a swapped chain is visible."""
    residues: list[str] = []
    seen: set[str] = set()
    for line in lines:
        if not line.startswith("ATOM") or len(line) < 27:
            continue
        key = line[17:27]
        if key not in seen:
            seen.add(key)
            residues.append(line[17:20].strip())
    return f"{len(residues)}:{''.join(residues)}"


__all__ = ["BundleReport", "verify_bundle"]
