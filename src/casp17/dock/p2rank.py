"""P2Rank pocket-detector wrapper (Stage 3c, third pocket source).

P2Rank predicts ligand-binding pockets from receptor structure alone using a
pre-trained random-forest model. It complements our template / cofold pocket
sources: the template prior dominates when a homolog binds; cofold tells us
where the model thinks the ligand sits; P2Rank fills in for novel folds where
neither has a strong opinion.

The CLI is ``prank predict <receptor.pdb> -o <out_dir>`` and the structured
output we care about is ``<out_dir>/<basename>_predictions.csv`` (one row per
predicted pocket with centre coordinates and a ranking score).
"""

from __future__ import annotations

import csv
import shutil
import subprocess
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from casp17.runtime.env import find_bin

if TYPE_CHECKING:
    from casp17.dock.pocket import PocketCandidate


@dataclass(frozen=True)
class P2rankPocket:
    """One pocket as predicted by P2Rank."""

    name: str
    rank: int
    score: float
    probability: float
    center: tuple[float, float, float]


def build_predict_cmd(
    binary: Path,
    *,
    receptor_pdb: Path,
    out_dir: Path,
    threads: int | None = None,
) -> list[str]:
    """Compose ``prank predict`` argv. Pure."""
    cmd: list[str] = [
        str(binary),
        "predict",
        "-f",
        str(receptor_pdb),
        "-o",
        str(out_dir),
    ]
    if threads is not None:
        cmd += ["-threads", str(threads)]
    return cmd


def parse_predictions_csv(csv_path: Path) -> list[P2rankPocket]:
    """Parse the ``<basename>_predictions.csv`` table P2Rank writes."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"P2Rank predictions CSV missing: {csv_path}")

    out: list[P2rankPocket] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh, skipinitialspace=True)
        rows = list(reader)
    if not rows:
        return out
    headers = [h.strip().lower() for h in rows[0]]
    idx = {name: i for i, name in enumerate(headers)}

    def col(row: list[str], key: str) -> str:
        return row[idx[key]].strip() if key in idx else ""

    for row in rows[1:]:
        if not row or row[0].startswith("#"):
            continue
        try:
            out.append(
                P2rankPocket(
                    name=col(row, "name") or col(row, "pocket"),
                    rank=int(col(row, "rank") or "0"),
                    score=float(col(row, "score") or "0"),
                    probability=float(col(row, "probability") or "0"),
                    center=(
                        float(col(row, "center_x") or "0"),
                        float(col(row, "center_y") or "0"),
                        float(col(row, "center_z") or "0"),
                    ),
                )
            )
        except (KeyError, ValueError):
            continue
    out.sort(key=lambda p: p.rank)
    return out


def run_p2rank(
    receptor_pdb: Path,
    *,
    out_dir: Path | None = None,
    threads: int | None = None,
    binary_path: Path | None = None,
    keep_work_dir: bool = False,
) -> list[P2rankPocket]:
    """Run ``prank predict`` against ``receptor_pdb`` and return ranked pockets."""
    binary = binary_path or find_bin("prank").path

    if out_dir is None:
        work_root = Path(tempfile.mkdtemp(prefix="casp17-p2rank-"))
        out_dir = work_root
    else:
        work_root = None
        out_dir.mkdir(parents=True, exist_ok=True)

    try:
        cmd = build_predict_cmd(
            binary, receptor_pdb=receptor_pdb, out_dir=out_dir, threads=threads
        )
        started = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        elapsed = time.time() - started
        if proc.returncode != 0:
            raise RuntimeError(
                f"prank predict failed (exit {proc.returncode}, {elapsed:.1f}s)\n"
                f"cmd: {' '.join(cmd)}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )

        # P2Rank emits "<receptor_stem>_predictions.csv" under out_dir.
        stem = receptor_pdb.stem
        csv_path = out_dir / f"{stem}_predictions.csv"
        if not csv_path.is_file():
            # Some versions drop the file under a versioned subdirectory; search.
            matches = list(out_dir.rglob("*_predictions.csv"))
            if not matches:
                raise FileNotFoundError(
                    f"prank wrote no predictions under {out_dir}\n"
                    f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
                )
            csv_path = matches[0]
        return parse_predictions_csv(csv_path)
    finally:
        if work_root is not None and not keep_work_dir:
            shutil.rmtree(work_root, ignore_errors=True)


def to_pocket_candidates(pockets: Sequence[P2rankPocket]) -> list[PocketCandidate]:
    """Convert P2Rank rows to ``PocketCandidate`` for ``detect_pockets``."""
    from casp17.dock.pocket import PocketCandidate

    return [
        PocketCandidate(
            source="p2rank",
            center=p.center,
            confidence=float(p.probability or p.score or 0.0),
            label=f"{p.name}#{p.rank}",
        )
        for p in pockets
    ]


__all__ = [
    "P2rankPocket",
    "build_predict_cmd",
    "parse_predictions_csv",
    "run_p2rank",
    "to_pocket_candidates",
]
