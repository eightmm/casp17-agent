"""Fetch and parse the CASP17 target list.

The list page renders one HTML table row per target. Each row carries the
numeric ``id`` (used by ``target.cgi?id=N``), the public target name (e.g.
``R2390``), a type/class cell (``h NucA/Ligand``), residue count, stoichiometry,
date columns, and a description. Ligand-bearing targets are the ones whose class
cell contains ``Ligand``.
"""

from __future__ import annotations

import html
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass

TARGETLIST_URL = "https://predictioncenter.org/casp17/targetlist.cgi"

_ROW_RE = re.compile(r"<tr\b.*?</tr>", re.S | re.I)
_CELL_RE = re.compile(r"<t[dh]\b.*?>(.*?)</t[dh]>", re.S | re.I)
_ID_RE = re.compile(r"id=(\d+)")
_TAG_RE = re.compile(r"<[^>]*>")
# T/R/M/D/H require 3+ digits; L-series targets use 2+ digits (L01, L02, ...).
# The optional ``vN`` tail catches re-releases (T2413v1) — CASP issues those as
# separate targets when the original inputs were wrong, and dropping them here
# would silently hide the target from the watcher.
_NAME_RE = re.compile(r"^(?:[THRDML]\d{3,}|L\d{2,})(?:v\d+)?$")
_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
# Stoichiometry cell: "A1" (monomer), "A2" (homodimer), "A2B2" (hetero).
_STOICH_RE = re.compile(r"^(?:[A-Z]\d+)+$")
_STOICH_UNIT_RE = re.compile(r"([A-Z])(\d+)")


@dataclass(frozen=True)
class TargetEntry:
    """One row of the CASP target list."""

    numeric_id: int  # the ``id=`` used by target.cgi
    name: str  # public target name, e.g. "R2390"
    type_class: str  # raw class cell, e.g. "h NucA/Ligand"
    description: str  # free-text description cell
    has_ligand: bool
    deadline: str | None = None  # latest YYYY-MM-DD on the row (submission cutoff)
    stoichiometry: str | None = None  # raw cell, e.g. "A2" for a homodimer

    @property
    def is_nucleic(self) -> bool:
        return "nuca" in self.type_class.lower() or self.name[0] in {"R", "D"}

    @property
    def chain_copies(self) -> dict[str, int]:
        """Chain-id -> copy count from the stoichiometry cell; empty when absent."""
        if not self.stoichiometry:
            return {}
        return {c: int(n) for c, n in _STOICH_UNIT_RE.findall(self.stoichiometry)}

    @property
    def is_ensemble(self) -> bool:
        """True for multi-conformation targets, which accept up to 10 models."""
        return "ensmbl" in self.type_class.lower()

    @property
    def is_ligand_series(self) -> bool:
        """True for L-prefix targets (ligand-series / virtual-screening experiment)."""
        return self.name.startswith("L")

    @property
    def prefix(self) -> str:
        return self.name[0] if self.name else ""


def fetch_targetlist(
    url: str = TARGETLIST_URL,
    *,
    timeout: float = 30.0,
    attempts: int = 3,
    backoff: float = 5.0,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Return the raw target-list HTML, retrying with a widening timeout.

    predictioncenter.org degrades badly under crawler load (organizers flagged
    this on 2026-07-28), and a single timeout used to kill the whole watch tick.
    Each retry doubles the timeout so a slow-but-alive server still answers.
    """
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "casp17-watch/1.0"})
            with urllib.request.urlopen(req, timeout=timeout * (2**attempt)) as resp:
                return str(resp.read().decode("utf-8", errors="replace"))
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = exc
            if attempt + 1 < attempts:
                sleep(backoff * (2**attempt))
    raise RuntimeError(
        f"target list fetch failed after {attempts} attempts: {type(last).__name__}: {last}"
    ) from last


def _cells(row_html: str) -> list[str]:
    out = []
    for raw in _CELL_RE.findall(row_html):
        text = html.unescape(_TAG_RE.sub(" ", raw))
        out.append(" ".join(text.split()))
    return out


def parse_targetlist(page_html: str) -> list[TargetEntry]:
    """Parse the target-list HTML into structured rows.

    Only rows with a recognised target name (``[THRDML]NNN``) and a numeric id
    anchor are kept; header/banner rows are skipped.
    """
    entries: list[TargetEntry] = []
    for row in _ROW_RE.findall(page_html):
        cells = _cells(row)
        if len(cells) < 3:
            continue
        name = cells[1]
        if not _NAME_RE.match(name):
            continue
        id_match = _ID_RE.search(row)
        if not id_match:
            continue
        type_class = cells[2]
        description = cells[-1] if len(cells) >= 10 else ""
        # Column positions shift by target type, so take the latest date on the
        # row as the submission cutoff (robust to layout); None if none found.
        dates = _DATE_RE.findall(" ".join(cells))
        deadline = max(dates) if dates else None
        # Same reason: scan past the name/class/residue cells rather than fixing
        # an index. The residue cell is bare digits so it cannot match.
        stoich = next(
            (c for c in cells[3:] if c != name and _STOICH_RE.match(c)), None
        )
        entries.append(
            TargetEntry(
                numeric_id=int(id_match.group(1)),
                name=name,
                type_class=type_class,
                description=description,
                has_ligand="ligand" in type_class.lower(),
                deadline=deadline,
                stoichiometry=stoich,
            )
        )
    return entries


def ligand_targets(page_html: str) -> list[TargetEntry]:
    """Return only the ligand-bearing targets from the list HTML."""
    return [e for e in parse_targetlist(page_html) if e.has_ligand]
