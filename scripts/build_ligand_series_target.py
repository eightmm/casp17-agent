"""Materialize a CASP ligand-series SMILES library as a screened Target spec.

The source CASP identifiers and raw SMILES are preserved in a JSON provenance
sidecar.  A dotted source SMILES is accepted only when it has one
carbon-containing parent and its other components are monatomic counterions.
Ambiguous multi-component rows are quarantined rather than silently modified.

Typical use::

    uv run python scripts/build_ligand_series_target.py \
      --template data/targets/L01/target.yaml \
      --library data/targets/L01/ligands.smi \
      --out data/targets/L01/screening.accepted.yaml \
      --provenance data/targets/L01/screening.provenance.json \
      --allow-quarantine

The resulting YAML is safe for parse/fold preparation but is not a submission
file: task codes and the LG gateway contract remain to be confirmed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import yaml  # type: ignore[import-untyped]
from rdkit import Chem

from casp17.io.target import Target, load_target

_POLICY = "monatomic_counterion_parent_v1"
_MONATOMIC_COUNTERION_ATOMIC_NUMBERS = {
    3,   # Li
    9,   # F
    11,  # Na
    17,  # Cl
    19,  # K
    35,  # Br
    53,  # I
}


@dataclass(frozen=True)
class LibraryRow:
    """One immutable row from the CASP-provided two-column SMILES file."""

    casp_id: str
    source_index: int
    raw_smiles: str


@dataclass(frozen=True)
class StandardizedRow:
    """A row admitted to structure preparation under the explicit salt policy."""

    casp_id: str
    source_index: int
    raw_smiles: str
    parent_smiles: str
    canonical_parent_smiles: str
    removed_counterions: tuple[str, ...]
    policy: str


@dataclass(frozen=True)
class QuarantinedRow:
    """A raw row deliberately excluded from the accepted screening target."""

    casp_id: str
    source_index: int
    raw_smiles: str
    reason: str
    policy: str


def read_library(path: Path, *, target_id: str) -> list[LibraryRow]:
    """Read a CASP ``CASP_ID<TAB>Canonical_smiles`` file without renumbering it."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"{path}: empty ligand library")
    if lines[0].split("\t") != ["CASP_ID", "Canonical_smiles"]:
        raise ValueError(f"{path}: expected header 'CASP_ID<TAB>Canonical_smiles'")

    rows: list[LibraryRow] = []
    seen: set[str] = set()
    for line_no, line in enumerate(lines[1:], start=2):
        cols = line.split("\t")
        if len(cols) != 2 or not all(cols):
            raise ValueError(f"{path}:{line_no}: expected exactly two non-empty tab-separated columns")
        casp_id, raw_smiles = cols
        source_index = _source_index(casp_id, target_id=target_id, path=path, line_no=line_no)
        if casp_id in seen:
            raise ValueError(f"{path}:{line_no}: duplicate CASP_ID {casp_id}")
        seen.add(casp_id)
        rows.append(LibraryRow(casp_id=casp_id, source_index=source_index, raw_smiles=raw_smiles))
    return rows


def standardize_row(row: LibraryRow) -> StandardizedRow:
    """Select a parent under the narrow, deterministic counterion policy.

    This function deliberately performs no charge, tautomer, stereo, or pH
    normalization.  It only removes monatomic inorganic counterions from an
    otherwise unique carbon-containing component.
    """
    mol = Chem.MolFromSmiles(row.raw_smiles)
    if mol is None:
        raise ValueError("unparseable SMILES")
    fragments = Chem.GetMolFrags(mol, asMols=True)
    canonical_fragments = [Chem.MolToSmiles(fragment, isomericSmiles=True, canonical=True) for fragment in fragments]
    if len(fragments) == 1:
        # The library contains deuterated water.  It is a valid single-component
        # source ligand, even though it is not a carbon-containing organic parent.
        parent_smiles = canonical_fragments[0]
        return StandardizedRow(
            casp_id=row.casp_id,
            source_index=row.source_index,
            raw_smiles=row.raw_smiles,
            parent_smiles=parent_smiles,
            canonical_parent_smiles=parent_smiles,
            removed_counterions=(),
            policy=_POLICY,
        )
    carbon_fragments = [
        index
        for index, fragment in enumerate(fragments)
        if any(atom.GetAtomicNum() == 6 for atom in fragment.GetAtoms())
    ]
    if len(carbon_fragments) != 1:
        raise ValueError("requires exactly one carbon-containing parent component")

    parent_index = carbon_fragments[0]
    removed_indices = [index for index in range(len(fragments)) if index != parent_index]
    for index in removed_indices:
        atoms = list(fragments[index].GetAtoms())
        if len(atoms) != 1 or atoms[0].GetAtomicNum() not in _MONATOMIC_COUNTERION_ATOMIC_NUMBERS:
            raise ValueError(
                "non-parent component is not an allowed monatomic counterion "
                f"({canonical_fragments[index]})"
            )

    parent_smiles = canonical_fragments[parent_index]
    return StandardizedRow(
        casp_id=row.casp_id,
        source_index=row.source_index,
        raw_smiles=row.raw_smiles,
        parent_smiles=parent_smiles,
        canonical_parent_smiles=parent_smiles,
        removed_counterions=tuple(canonical_fragments[index] for index in removed_indices),
        policy=_POLICY,
    )


def materialize_library(rows: list[LibraryRow]) -> tuple[list[StandardizedRow], list[QuarantinedRow]]:
    """Apply the policy to each row, preserving rejected rows and their reasons."""
    accepted: list[StandardizedRow] = []
    quarantined: list[QuarantinedRow] = []
    for row in rows:
        try:
            accepted.append(standardize_row(row))
        except ValueError as exc:
            quarantined.append(
                QuarantinedRow(
                    casp_id=row.casp_id,
                    source_index=row.source_index,
                    raw_smiles=row.raw_smiles,
                    reason=str(exc),
                    policy=_POLICY,
                )
            )
    return accepted, quarantined


def build_target_body(template: Target, accepted: list[StandardizedRow], *, source_sha256: str) -> dict[str, object]:
    """Return a validated target body containing only admitted screening ligands."""
    body = cast(dict[str, object], template.model_dump(exclude_none=True))
    body["ligands"] = [
        {
            "index": row.source_index,
            "name": row.casp_id,
            "smiles": row.canonical_parent_smiles,
        }
        for row in accepted
    ]
    body["notes"] = (
        "Accepted CASP ligand-series screening library materialized by "
        f"scripts/build_ligand_series_target.py (policy={_POLICY}, "
        f"source_sha256={source_sha256}). Source task codes were absent and are omitted; "
        "do not serialize an LG submission until they and the gateway contract are confirmed."
    )
    Target.model_validate(body)
    return body


def build_provenance(
    *,
    target_id: str,
    library_path: Path,
    source_sha256: str,
    accepted: list[StandardizedRow],
    quarantined: list[QuarantinedRow],
) -> dict[str, object]:
    """Build a JSON-serializable raw-to-model structure mapping."""
    return {
        "target_id": target_id,
        "source_library": str(library_path),
        "source_sha256": source_sha256,
        "policy": {
            "name": _POLICY,
            "rule": (
                "A dotted SMILES is accepted only if it has exactly one carbon-containing "
                "component and every other component is an allowed monatomic counterion "
                "(Li, F, Na, Cl, K, Br, I). No charge, tautomer, stereo, or pH changes."
            ),
        },
        "accepted": [asdict(row) for row in accepted],
        "quarantined": [asdict(row) for row in quarantined],
    }


def _source_index(casp_id: str, *, target_id: str, path: Path, line_no: int) -> int:
    if not casp_id.startswith(target_id):
        raise ValueError(f"{path}:{line_no}: CASP_ID {casp_id} does not start with {target_id}")
    suffix = casp_id.removeprefix(target_id)
    if len(suffix) != 4 or not suffix.isdecimal() or int(suffix) < 1:
        raise ValueError(f"{path}:{line_no}: CASP_ID {casp_id} must end with a 4-digit positive index")
    return int(suffix) - 1


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True, help="Representative target.yaml")
    parser.add_argument("--library", type=Path, required=True, help="CASP two-column SMILES library")
    parser.add_argument("--out", type=Path, required=True, help="Accepted screening target YAML")
    parser.add_argument("--provenance", type=Path, required=True, help="Raw-to-model provenance JSON")
    parser.add_argument(
        "--allow-quarantine",
        action="store_true",
        help="Write an accepted subset when one or more rows require manual resolution.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Report counts without writing outputs")
    args = parser.parse_args(argv)

    template = load_target(args.template)
    if template.experiment != "ligand_series":
        parser.error("--template must have experiment: ligand_series")
    rows = read_library(args.library, target_id=template.target_id)
    accepted, quarantined = materialize_library(rows)
    source_sha256 = _sha256(args.library)
    print(
        f"[library] target={template.target_id} rows={len(rows)} accepted={len(accepted)} "
        f"quarantined={len(quarantined)} policy={_POLICY}"
    )
    for row in quarantined:
        print(f"[quarantine] {row.casp_id}: {row.reason}")

    if quarantined and not args.allow_quarantine:
        print("Refusing to write a partial target; re-run with --allow-quarantine after review.", file=sys.stderr)
        return 2
    if args.dry_run:
        return 0

    target_body = build_target_body(template, accepted, source_sha256=source_sha256)
    provenance = build_provenance(
        target_id=template.target_id,
        library_path=args.library,
        source_sha256=source_sha256,
        accepted=accepted,
        quarantined=quarantined,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.provenance.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(yaml.safe_dump(target_body, sort_keys=False), encoding="utf-8")
    args.provenance.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"[library] wrote {args.out}")
    print(f"[library] wrote {args.provenance}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
