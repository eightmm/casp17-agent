"""Merge axis-S / axis-F / axis-L hits into a single ranked shortlist.

Per the pipeline spec (`docs/pipeline.md` Stage 2), shortlist ranking uses:

    hit_score = w_S * sigma(seq_id)
              + w_F * sigma(struct_lddt)
              + w_L * sigma(mcs_ratio)
              + lam * max(0, axes_passed - 1)

sigma() is identity here: every per-axis score we feed in is already in
``[0, 1]``. The consensus boost ``lam`` rewards hits that survive multiple
axes -- a single 2-axis hit gets ``+lam`` (default 0.10), a 3-axis hit gets
``+2*lam``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from casp17.search.ligand_anchor import LigandAnchorHit
from casp17.search.sequence import SequenceHit
from casp17.search.structure import StructureHit


@dataclass(frozen=True)
class MergeWeights:
    w_s: float = 0.30
    w_f: float = 0.30
    w_l: float = 0.30
    consensus_lambda: float = 0.10


@dataclass
class MergedHit:
    """One row in the merged shortlist; missing axes carry None per-axis scores."""

    pdb_id: str
    chain_id: str
    seq_id: float | None = None
    struct_lddt: float | None = None
    mcs_ratio: float | None = None
    e_value: float | None = None
    bound_ccd: str | None = None
    resolution: float | None = None
    r_free: float | None = None
    release_date: str | None = None
    mcs_atom_indices: dict[str, list[int]] | None = None
    axes_passed: list[str] = field(default_factory=list)
    hit_score: float = 0.0

    @property
    def key(self) -> tuple[str, str]:
        return (self.pdb_id, self.chain_id)

    def to_record(self) -> dict[str, object]:
        out: dict[str, object] = {
            "pdb_id": self.pdb_id,
            "chain_id": self.chain_id,
            "axes_passed": list(self.axes_passed),
            "hit_score": round(self.hit_score, 4),
        }
        if self.seq_id is not None:
            out["seq_id"] = round(self.seq_id, 4)
        if self.struct_lddt is not None:
            out["struct_lddt"] = round(self.struct_lddt, 4)
        if self.mcs_ratio is not None:
            out["mcs_ratio"] = round(self.mcs_ratio, 4)
        if self.e_value is not None:
            out["e_value"] = self.e_value
        if self.bound_ccd:
            out["bound_ccd"] = self.bound_ccd
        if self.resolution is not None:
            out["resolution"] = self.resolution
        if self.r_free is not None:
            out["r_free"] = self.r_free
        if self.release_date:
            out["release_date"] = self.release_date
        if self.mcs_atom_indices:
            out["mcs_atom_indices"] = self.mcs_atom_indices
        return out


def merge_hits(
    *,
    sequence_hits: Sequence[SequenceHit] = (),
    ligand_hits: Sequence[LigandAnchorHit] = (),
    structure_hits: Sequence[StructureHit] = (),
    weights: MergeWeights = MergeWeights(),
) -> list[MergedHit]:
    """Merge per-axis hits into a single ranked list, dedup'd by ``(pdb_id, chain_id)``."""
    by_key: dict[tuple[str, str], MergedHit] = {}

    for sh in sequence_hits:
        row = by_key.setdefault(
            (sh.pdb_id, sh.chain_id),
            MergedHit(pdb_id=sh.pdb_id, chain_id=sh.chain_id),
        )
        row.seq_id = max(sh.seq_id, row.seq_id or 0.0)
        if row.e_value is None or sh.e_value < row.e_value:
            row.e_value = sh.e_value
        if "S" not in row.axes_passed:
            row.axes_passed.append("S")

    for fh in structure_hits:
        row = by_key.setdefault(
            (fh.pdb_id, fh.chain_id),
            MergedHit(pdb_id=fh.pdb_id, chain_id=fh.chain_id),
        )
        # We use lDDT as the per-axis structure score; alntmscore lives alongside.
        row.struct_lddt = max(fh.lddt, row.struct_lddt or 0.0)
        if row.e_value is None or fh.e_value < row.e_value:
            row.e_value = fh.e_value
        if "F" not in row.axes_passed:
            row.axes_passed.append("F")

    for lh in ligand_hits:
        row = by_key.setdefault(
            (lh.pdb_id, lh.chain_id),
            MergedHit(pdb_id=lh.pdb_id, chain_id=lh.chain_id),
        )
        row.mcs_ratio = max(lh.mcs_ratio, row.mcs_ratio or 0.0)
        row.bound_ccd = row.bound_ccd or lh.bound_ccd
        row.resolution = row.resolution if row.resolution is not None else lh.resolution
        row.r_free = row.r_free if row.r_free is not None else lh.r_free
        row.release_date = row.release_date or lh.release_date
        if lh.mcs_atom_indices and not row.mcs_atom_indices:
            row.mcs_atom_indices = lh.mcs_atom_indices
        if "L" not in row.axes_passed:
            row.axes_passed.append("L")

    for row in by_key.values():
        row.hit_score = _score(row, weights)

    out = sorted(
        by_key.values(),
        key=lambda r: (-r.hit_score, -len(r.axes_passed), r.pdb_id, r.chain_id),
    )
    return out


def _score(row: MergedHit, w: MergeWeights) -> float:
    base = (
        w.w_s * (row.seq_id or 0.0)
        + w.w_f * (row.struct_lddt or 0.0)
        + w.w_l * (row.mcs_ratio or 0.0)
    )
    bonus = w.consensus_lambda * max(0, len(row.axes_passed) - 1)
    return base + bonus


def write_shortlist(
    out_path: Path,
    *,
    target_id: str,
    pass_label: str,
    hits: Iterable[MergedHit],
    keep_top_k: int | None = None,
    weights: MergeWeights = MergeWeights(),
) -> Path:
    """Persist the merged shortlist to JSON. Returns the written path."""
    materialized = list(hits)
    if keep_top_k is not None:
        materialized = materialized[:keep_top_k]
    body = {
        "target_id": target_id,
        "pass": pass_label,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "weights": {
            "w_s": weights.w_s,
            "w_f": weights.w_f,
            "w_l": weights.w_l,
            "consensus_lambda": weights.consensus_lambda,
        },
        "n_hits": len(materialized),
        "hits": [h.to_record() for h in materialized],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    return out_path
