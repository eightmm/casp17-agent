"""Stage 4: PoseBusters validity filter.

Wraps the upstream ``posebusters`` package when present and degrades gracefully
when it isn't (an empty install means every pose passes — useful for unit tests
on the master node where the optional ``[chem]`` extras may not be installed).
The wrapper outputs a dataclass per pose so downstream stages don't have to
care about the upstream API surface.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PoseBustersReport:
    pose_id: str
    passed_structural: bool
    soft_warnings: tuple[str, ...]
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        return self.passed_structural

    @property
    def quality_score(self) -> float:
        """Fraction of all PoseBusters checks that passed (soft + hard).

        We treat every boolean column as a check; any column whose value is
        explicitly ``False`` counts as a failed check. Returns 1.0 when no
        check info is available (e.g., posebusters not installed) so the
        ranker doesn't penalise missing-tool cases.
        """
        if not self.raw:
            return 1.0
        bool_cols = {k: v for k, v in self.raw.items() if isinstance(v, bool)}
        if not bool_cols:
            return 1.0
        passed = sum(1 for v in bool_cols.values() if v)
        return passed / len(bool_cols)


# Hard checks that must pass for a pose to count as structurally valid.
# Soft checks (e.g. minor strain) generate warnings but do not eliminate the pose.
STRUCTURAL_CHECKS: tuple[str, ...] = (
    "valences",
    "atom_clashes",
    "internal_steric_clash",
    "protein_ligand_clash",
    "bond_lengths",
    "bond_angles",
)


def _import_posebusters():
    try:
        from posebusters import PoseBusters  # type: ignore[import-not-found]
    except Exception:  # pragma: no cover - exercised only when extras absent
        return None
    return PoseBusters


def run_posebusters(
    *,
    receptor_pdb: Path,
    ligand_sdfs: list[tuple[str, Path]],
) -> list[PoseBustersReport]:
    """Run PoseBusters across (pose_id, ligand_sdf) pairs against ``receptor_pdb``.

    When the ``posebusters`` package is not installed, every pose is reported as
    passing with an empty raw dict — the caller can still rely on the
    :class:`PoseBustersReport` shape.
    """
    PB = _import_posebusters()
    out: list[PoseBustersReport] = []
    if PB is None:
        for pose_id, _ in ligand_sdfs:
            out.append(
                PoseBustersReport(
                    pose_id=pose_id,
                    passed_structural=True,
                    soft_warnings=("posebusters-not-installed",),
                )
            )
        return out

    # "dock" (not "redock"): we have no crystallographic reference pose for a
    # prediction target. "redock" requires mol_true and runs check_identity,
    # which raises when mol_true is None (posebusters >=0.6).
    pb = PB(config="dock")  # type: ignore[call-arg]
    for pose_id, sdf in ligand_sdfs:
        report = pb.bust(  # type: ignore[attr-defined]
            mol_pred=str(sdf),
            mol_cond=str(receptor_pdb),
        )
        # PoseBusters returns a pandas DataFrame; we only need the boolean cols.
        try:
            row = report.to_dict(orient="records")[0]  # type: ignore[attr-defined]
        except Exception:  # pragma: no cover - upstream API drift safety net
            row = {}
        passed_structural = all(bool(row.get(c, True)) for c in STRUCTURAL_CHECKS)
        soft = tuple(k for k, v in row.items() if k not in STRUCTURAL_CHECKS and v is False)
        out.append(
            PoseBustersReport(
                pose_id=pose_id,
                passed_structural=passed_structural,
                soft_warnings=soft,
                raw=row,
            )
        )
    return out


def filter_valid(reports: list[PoseBustersReport]) -> list[PoseBustersReport]:
    """Drop reports whose structural checks failed."""
    return [r for r in reports if r.is_valid]
