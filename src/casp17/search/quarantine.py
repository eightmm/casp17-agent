"""Date-cutoff template quarantine.

Codex's #1 silent-failure-mode in the gap analysis: if the template DB contains
PDB entries deposited *after* the CASP17 release date for a given target, every
predicted pose for that target is contaminated. The MMseqs/Foldseek/ligand-axis
search has no notion of dates and will happily return the gold-standard holo
structure as the highest-ranked hit.

This module trims a merged shortlist to entries deposited on or before a
target-specific cutoff (the CASP release date). Hits without a known release
date are configurable: by default we **keep** them with a warning, because the
ligand-anchor search emits release dates from the SQLite index but the
sequence/structure axes don't.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from casp17.search.merge import MergedHit


@dataclass(frozen=True)
class QuarantineResult:
    cutoff: str  # ISO date YYYY-MM-DD
    kept: list[MergedHit]
    dropped: list[MergedHit]
    unknown_date: list[MergedHit]

    @property
    def n_kept(self) -> int:
        return len(self.kept)

    @property
    def n_dropped(self) -> int:
        return len(self.dropped)

    @property
    def n_unknown_date(self) -> int:
        return len(self.unknown_date)


def parse_cutoff(cutoff: str) -> date:
    """Parse ``YYYY-MM-DD`` into a ``date``. Raises ValueError on malformed input."""
    return date.fromisoformat(cutoff.strip())


def load_date_index(path: Path) -> dict[str, str]:
    """Load a PDB ID → ISO date map (lowercase keys) emitted by
    ``scripts/build_pdb_date_index.py``. Returns ``{}`` when missing."""
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}
    return {str(k).lower(): str(v) for k, v in raw.items()}


def backfill_dates(
    hits: Iterable[MergedHit], date_index: dict[str, str]
) -> tuple[list[MergedHit], int]:
    """Stamp ``release_date`` from ``date_index`` onto every hit that lacks one.

    Returns ``(hits_in_input_order, n_backfilled)`` for caller logging. The
    list itself is the same hits with mutated ``release_date`` fields — the
    in-place mutation is fine because :class:`MergedHit` is a non-frozen
    dataclass that already accumulates per-axis state through the merge
    pipeline.
    """
    n = 0
    out: list[MergedHit] = []
    for hit in hits:
        if not hit.release_date:
            backfilled = date_index.get(hit.pdb_id.lower())
            if backfilled:
                hit.release_date = backfilled
                n += 1
        out.append(hit)
    return out, n


def _hit_release(hit: MergedHit) -> date | None:
    if not hit.release_date:
        return None
    try:
        return date.fromisoformat(hit.release_date[:10])
    except ValueError:
        return None


def filter_by_cutoff(
    hits: Iterable[MergedHit],
    cutoff: str,
    *,
    drop_unknown: bool = False,
) -> QuarantineResult:
    """Drop hits whose release date is *after* ``cutoff``.

    With ``drop_unknown=True`` hits with no release date are treated as risky
    and dropped too — useful when running with strict provenance, but disabled
    by default because the sequence/structure axes don't surface dates yet.
    """
    cutoff_date = parse_cutoff(cutoff)
    kept: list[MergedHit] = []
    dropped: list[MergedHit] = []
    unknown: list[MergedHit] = []
    for hit in hits:
        rel = _hit_release(hit)
        if rel is None:
            unknown.append(hit)
            if not drop_unknown:
                kept.append(hit)
            else:
                dropped.append(hit)
            continue
        if rel <= cutoff_date:
            kept.append(hit)
        else:
            dropped.append(hit)
    return QuarantineResult(
        cutoff=cutoff_date.isoformat(),
        kept=kept,
        dropped=dropped,
        unknown_date=unknown,
    )


__all__ = [
    "QuarantineResult",
    "backfill_dates",
    "filter_by_cutoff",
    "load_date_index",
    "parse_cutoff",
]
