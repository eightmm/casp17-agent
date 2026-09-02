"""Stage 3c: pocket detection from multiple sources.

Sources, in trust order:

1. ``template`` — heavy-atom centroid of a Lane B aligned template ligand.
   Strongest single prior; the homologous PDB literally binds something
   chemically similar at this site.
2. ``cofolding`` — centroid of a Boltz / AF3 / Chai / Protenix predicted ligand.
3. ``p2rank`` — ML pocket detector run on Lane A's top receptor.
4. ``manual`` — operator override loaded from
   ``data/targets/<id>/pocket_hint.yaml`` (highest trust when present).

Selection rule (per ``docs/pipeline.md``): merge candidates from every source,
single-linkage cluster within ``cluster_cutoff_a``, dedupe across sources within
``cross_source_dedupe_a`` letting the higher-trust source win, then **dock every
surviving pocket** up to ``max_pockets`` (a safety cap, not a quality filter).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

PocketSource = Literal["template", "cofolding", "p2rank", "manual", "research"]
# "research": catalytic/functional residue grounded on the folded model from the
# phase-1 research briefing — ranks just below an operator override (manual) and
# above homology/geometry sources, since it encodes functional knowledge those
# geometry-only sources lack.
_SOURCE_PRIORITY: dict[str, int] = {
    "manual": 0,
    "research": 1,
    "template": 2,
    "cofolding": 3,
    "p2rank": 4,
}


@dataclass(frozen=True)
class PocketCandidate:
    """Raw candidate centre from a single observation, prior to clustering."""

    source: PocketSource
    center: tuple[float, float, float]
    confidence: float = 1.0
    label: str = ""  # e.g. PDB id, sample name


@dataclass(frozen=True)
class Pocket:
    """A surviving pocket after dedupe; what Lane C actually docks against."""

    source: PocketSource
    center: tuple[float, float, float]
    radius: float
    confidence: float
    members: tuple[PocketCandidate, ...]
    priority_rank: int  # 0 = top trust

    def to_record(self) -> dict[str, object]:
        return {
            "source": self.source,
            "center": list(self.center),
            "radius": round(self.radius, 4),
            "confidence": round(self.confidence, 4),
            "priority_rank": self.priority_rank,
            "members": [
                {
                    "source": m.source,
                    "center": list(m.center),
                    "confidence": round(m.confidence, 4),
                    "label": m.label,
                }
                for m in self.members
            ],
        }


def _euclid(a: Sequence[float], b: Sequence[float]) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5


def _cluster_within_source(cands: list[PocketCandidate], cutoff_a: float) -> list[Pocket]:
    """Greedy single-linkage within one source. Sorts by descending confidence first."""
    if not cands:
        return []
    pool = sorted(cands, key=lambda c: (-c.confidence, c.label))
    used = [False] * len(pool)
    pockets: list[Pocket] = []
    for i, seed in enumerate(pool):
        if used[i]:
            continue
        used[i] = True
        members = [seed]
        # Single-linkage growth.
        changed = True
        while changed:
            changed = False
            for j in range(len(pool)):
                if used[j]:
                    continue
                if any(_euclid(pool[j].center, m.center) <= cutoff_a for m in members):
                    used[j] = True
                    members.append(pool[j])
                    changed = True

        n = len(members)
        cx = sum(m.center[0] for m in members) / n
        cy = sum(m.center[1] for m in members) / n
        cz = sum(m.center[2] for m in members) / n
        max_dist = max(_euclid(m.center, (cx, cy, cz)) for m in members) if n > 1 else 0.0
        confidence = max(m.confidence for m in members)
        pockets.append(
            Pocket(
                source=seed.source,
                center=(cx, cy, cz),
                radius=max_dist,
                confidence=confidence,
                members=tuple(members),
                priority_rank=0,  # filled in after cross-source dedupe
            )
        )
    return pockets


def _dedupe_across_sources(pockets: list[Pocket], cross_cutoff_a: float) -> list[Pocket]:
    """Drop pockets that fall within ``cross_cutoff_a`` of a higher-trust pocket."""
    sorted_by_priority = sorted(
        pockets,
        key=lambda p: (_SOURCE_PRIORITY.get(p.source, 99), -p.confidence),
    )
    survivors: list[Pocket] = []
    for cand in sorted_by_priority:
        if any(_euclid(cand.center, s.center) <= cross_cutoff_a for s in survivors):
            continue
        survivors.append(cand)
    return survivors


def detect_pockets(
    *,
    template_centers: Iterable[PocketCandidate] = (),
    cofolding_centers: Iterable[PocketCandidate] = (),
    p2rank_centers: Iterable[PocketCandidate] = (),
    manual_hints: Iterable[PocketCandidate] = (),
    research_centers: Iterable[PocketCandidate] = (),
    cluster_cutoff_a: float = 4.0,
    cross_source_dedupe_a: float = 6.0,
    max_pockets: int = 8,
) -> list[Pocket]:
    """Merge per-source candidates into a final pocket list."""
    pools: dict[PocketSource, list[PocketCandidate]] = {
        "manual": list(manual_hints),
        "research": list(research_centers),
        "template": list(template_centers),
        "cofolding": list(cofolding_centers),
        "p2rank": list(p2rank_centers),
    }
    clustered: list[Pocket] = []
    for src, items in pools.items():
        for c in items:
            if c.source != src:
                raise ValueError(f"PocketCandidate source mismatch: {c.source!r} in {src!r} bucket")
        clustered.extend(_cluster_within_source(items, cluster_cutoff_a))
    deduped = _dedupe_across_sources(clustered, cross_source_dedupe_a)
    deduped.sort(key=lambda p: (_SOURCE_PRIORITY.get(p.source, 99), -p.confidence))
    final = deduped[:max_pockets]
    return [
        Pocket(
            source=p.source,
            center=p.center,
            radius=p.radius,
            confidence=p.confidence,
            members=p.members,
            priority_rank=rank,
        )
        for rank, p in enumerate(final)
    ]


def load_manual_hints(path: Path) -> list[PocketCandidate]:
    """Load per-target manual pocket hints from a YAML file.

    Schema:
    ```yaml
    pockets:
      - center: [x, y, z]
        confidence: 1.0
        label: "operator note"
    ```
    """
    if not path.is_file():
        return []
    body = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out: list[PocketCandidate] = []
    for entry in body.get("pockets", []):
        center = entry.get("center")
        if not center or len(center) != 3:
            continue
        out.append(
            PocketCandidate(
                source="manual",
                center=(float(center[0]), float(center[1]), float(center[2])),
                confidence=float(entry.get("confidence", 1.0)),
                label=str(entry.get("label", "")),
            )
        )
    return out


def write_pockets_json(pockets: Iterable[Pocket], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {"pockets": [p.to_record() for p in pockets]}
    path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    return path
