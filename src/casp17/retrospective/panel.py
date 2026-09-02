"""Retrospective regression panel.

A panel is a small set of *known-answer* targets, one per ligand class, that
the pipeline runs end-to-end so we can compare predicted poses against truth
SDFs across iterations. Codex's gap analysis flagged covalent, metallo,
macrocycle, cryptic-pocket, and RNA/DNA classes as the ones likeliest to
silently regress; this panel makes that regression visible at every CI tick.

The on-disk panel is a YAML file (default ``data/retrospective/panel.yaml``)
with one entry per target::

    targets:
      - target_id: T1
        category: covalent
        target_yaml: data/retrospective/T1/target.yaml
        truth_sdf: data/retrospective/T1/truth.sdf
        primary_ligand_index: 1
        rmsd_pass_threshold_a: 2.5

Categories the panel cares about:

- ``standard``    — typical drug-like, single-pocket, no special chemistry
- ``covalent``    — warhead bound to Cys/Ser
- ``metallo``     — Zn/Mg/Ca/Fe/Mn/Cu coordination
- ``macrocycle``  — ring-size > 8 atoms
- ``cryptic``     — apo→holo with non-trivial pocket opening
- ``rna_dna``     — protein-ligand complex with nucleic-acid context

The :func:`load_panel` function returns a parsed :class:`Panel` instance the
``retrospective_panel`` script consumes.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml  # type: ignore[import-untyped]

PanelCategory = Literal["standard", "covalent", "metallo", "macrocycle", "cryptic", "rna_dna"]


@dataclass(frozen=True)
class PanelTarget:
    target_id: str
    category: PanelCategory
    target_yaml: Path
    truth_sdf: Path
    primary_ligand_index: int = 1
    rmsd_pass_threshold_a: float = 2.5
    notes: str | None = None


@dataclass(frozen=True)
class Panel:
    targets: tuple[PanelTarget, ...]

    @property
    def by_category(self) -> dict[str, tuple[PanelTarget, ...]]:
        out: dict[str, list[PanelTarget]] = {}
        for t in self.targets:
            out.setdefault(t.category, []).append(t)
        return {k: tuple(v) for k, v in out.items()}

    def filter(self, *, category: str | None = None) -> Panel:
        if category is None:
            return self
        return Panel(targets=tuple(t for t in self.targets if t.category == category))


def load_panel(path: Path) -> Panel:
    """Parse a panel YAML and return a :class:`Panel`. Raises ValueError on bad input."""
    if not path.is_file():
        raise FileNotFoundError(f"panel YAML missing: {path}")
    with path.open("r", encoding="utf-8") as fh:
        body = yaml.safe_load(fh)
    if not isinstance(body, dict):
        raise ValueError(f"{path}: top-level must be a mapping")
    raw_targets = body.get("targets", [])
    if not isinstance(raw_targets, list):
        raise ValueError(f"{path}: 'targets' must be a list")

    base_dir = path.parent
    parsed: list[PanelTarget] = []
    for entry in raw_targets:
        if not isinstance(entry, dict):
            raise ValueError(f"{path}: every target must be a mapping; got {entry!r}")
        try:
            target_id = str(entry["target_id"])
            category = str(entry["category"])
            target_yaml = _resolve_path(entry["target_yaml"], base_dir)
            truth_sdf = _resolve_path(entry["truth_sdf"], base_dir)
        except KeyError as exc:
            raise ValueError(f"{path}: missing required field {exc}") from exc
        if category not in {"standard", "covalent", "metallo", "macrocycle", "cryptic", "rna_dna"}:
            raise ValueError(f"{path}: target {target_id} has invalid category {category!r}")
        parsed.append(
            PanelTarget(
                target_id=target_id,
                category=category,  # type: ignore[arg-type]
                target_yaml=target_yaml,
                truth_sdf=truth_sdf,
                primary_ligand_index=int(entry.get("primary_ligand_index", 1)),
                rmsd_pass_threshold_a=float(entry.get("rmsd_pass_threshold_a", 2.5)),
                notes=entry.get("notes"),
            )
        )
    return Panel(targets=tuple(parsed))


def _resolve_path(p: str | Path, base_dir: Path) -> Path:
    pp = Path(p)
    return pp if pp.is_absolute() else (base_dir / pp).resolve()


@dataclass(frozen=True)
class PanelComparison:
    """One row of the retrospective comparison table."""

    target: PanelTarget
    best_rmsd_a: float | None
    n_models: int
    passed: bool
    error: str | None = None


def summarize_comparisons(rows: Iterable[PanelComparison]) -> dict[str, object]:
    """Aggregate per-category pass rates + median best RMSD."""
    rows = list(rows)
    by_cat: dict[str, list[PanelComparison]] = {}
    for r in rows:
        by_cat.setdefault(r.target.category, []).append(r)
    summary: dict[str, object] = {"n_total": len(rows), "n_passed": sum(1 for r in rows if r.passed)}
    cats: dict[str, dict[str, object]] = {}
    for cat, items in by_cat.items():
        rmsds = [r.best_rmsd_a for r in items if r.best_rmsd_a is not None]
        cats[cat] = {
            "n_total": len(items),
            "n_passed": sum(1 for r in items if r.passed),
            "median_rmsd_a": (
                sorted(rmsds)[len(rmsds) // 2] if rmsds else None
            ),
        }
    summary["by_category"] = cats
    return summary


__all__ = [
    "Panel",
    "PanelComparison",
    "PanelTarget",
    "load_panel",
    "summarize_comparisons",
]
