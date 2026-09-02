"""GNINA flex-residue refinement of docked poses.

GNINA's `--minimize` mode wraps Vina-style local search around a CNN-scored
ligand placement. With `--flexdist <N>` it lets every receptor side chain
within `N` Å of the input ligand swing during minimization, giving an
induced-fit refinement on top of any rigid-receptor pose source.

This module is the induced-fit lane (Lane D):

- :func:`build_refine_cmd` composes the GNINA argv (pure).
- :func:`refine_pose` runs one minimization, returning the refined SDF and
  the parsed CNN score.
- :func:`run_gnina_refine_lane` orchestrates over a sequence of seed poses
  (typically Lane C top-N) and writes a flat output tree the score collector
  picks up under ``runs/<id>/dock/gnina_refine/``.
"""

from __future__ import annotations

import re
import subprocess
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from casp17.runtime.env import find_bin


@dataclass(frozen=True)
class GninaRefineConfig:
    """GNINA `--minimize` knobs.

    ``flexdist_a`` is the side-chain flexibility radius (Å) around the seed
    ligand; ``cnn_scoring`` controls how heavily the CNN steers the
    minimization (``rescore`` = Vina-min then CNN-rerank, ``refinement`` =
    CNN-driven minimization). ``autobox_add_a`` pads the search box around
    the seed ligand.
    """

    flexdist_a: float = 4.0
    cnn_scoring: str = "rescore"
    cnn: str | None = None  # None = built-in default ensemble (gnina v1.3 fails on "default")
    autobox_add_a: float = 4.0
    flex_max: int = 24
    minimize_iters: int = 0  # 0 = GNINA chooses
    auto_flex: bool = True  # disable flex side-chains when pocket pLDDT is high (rigid pocket)
    auto_flex_plddt_cutoff: float = 85.0
    auto_flex_radius_a: float = 6.0
    extra_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class GninaRefinedPose:
    """One refined pose plus its score signal."""

    pose_id: str
    sdf_path: Path
    receptor_pdb_path: Path
    seed_pose_id: str
    ligand_index: int
    ligand_name: str
    cnn_score: float | None
    cnn_affinity: float | None
    affinity_kcal_mol: float | None


_RE_AFFINITY = re.compile(r"^Affinity:\s+(-?\d+\.?\d*)", re.MULTILINE)
_RE_CNN_SCORE = re.compile(r"^CNNscore:\s+(\d+\.?\d*)", re.MULTILINE)
_RE_CNN_AFFINITY = re.compile(r"^CNNaffinity:\s+(\d+\.?\d*)", re.MULTILINE)


def _match_float(pattern: re.Pattern[str], text: str) -> float | None:
    m = pattern.search(text)
    if m is None:
        return None
    try:
        return float(m.group(1))
    except (TypeError, ValueError):
        return None


def _seed_centroid(sdf: Path) -> tuple[float, float, float] | None:
    """Heavy-atom centroid of the first molecule in ``sdf`` (SDF format only)."""
    try:
        from rdkit import Chem
    except ImportError:
        return None
    suppl = Chem.SDMolSupplier(str(sdf), removeHs=False)
    mol = next((m for m in suppl if m is not None), None)
    if mol is None or mol.GetNumConformers() == 0:
        return None
    conf = mol.GetConformer(0)
    xs = ys = zs = 0.0
    n = 0
    for i in range(mol.GetNumAtoms()):
        if mol.GetAtomWithIdx(i).GetAtomicNum() == 1:
            continue
        p = conf.GetAtomPosition(i)
        xs += p.x
        ys += p.y
        zs += p.z
        n += 1
    if n == 0:
        return None
    return (xs / n, ys / n, zs / n)


def pocket_plddt(receptor_pdb: Path, centroid: tuple[float, float, float], radius_a: float) -> float | None:
    """Mean B-factor of CA atoms within ``radius_a`` of ``centroid``.

    Cofolders write per-residue pLDDT into the PDB B-factor column on a 0-100
    scale, so this doubles as a pocket confidence estimate. Returns ``None``
    when no CA atoms fall within the sphere.
    """
    cx, cy, cz = centroid
    r2 = radius_a * radius_a
    total = 0.0
    n = 0
    try:
        with receptor_pdb.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.startswith(("ATOM  ", "HETATM")):
                    continue
                if line[12:16].strip() != "CA":
                    continue
                try:
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                    b = float(line[60:66])
                except ValueError:
                    continue
                if (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 <= r2:
                    total += b
                    n += 1
    except OSError:
        return None
    return total / n if n else None


def build_refine_cmd(
    binary: Path,
    *,
    receptor_pdb: Path,
    seed_sdf: Path,
    out_sdf: Path,
    out_flex_pdb: Path | None,
    config: GninaRefineConfig,
    flexdist_override: float | None = None,
) -> list[str]:
    """Compose ``gnina --minimize`` argv with flex-residue side chains. Pure.

    Pass ``flexdist_override=0.0`` to drop the flex flags entirely (pure
    rigid minimization), useful when pocket pLDDT is high enough that
    side-chain flex would only introduce drift.
    """
    flexdist = flexdist_override if flexdist_override is not None else config.flexdist_a
    cmd: list[str] = [
        str(binary),
        "--minimize",
        "--receptor",
        str(receptor_pdb),
        "--ligand",
        str(seed_sdf),
        "--autobox_ligand",
        str(seed_sdf),
        "--autobox_add",
        f"{config.autobox_add_a}",
        "--cnn_scoring",
        config.cnn_scoring,
        "--out",
        str(out_sdf),
    ]
    if flexdist > 0:
        cmd += [
            "--flexdist_ligand",
            str(seed_sdf),
            "--flexdist",
            f"{flexdist}",
            "--flex_max",
            str(config.flex_max),
        ]
        if out_flex_pdb is not None:
            cmd += ["--out_flex", str(out_flex_pdb)]
    if config.cnn:
        cmd += ["--cnn", config.cnn]
    if config.minimize_iters > 0:
        cmd += ["--minimize_iters", str(config.minimize_iters)]
    cmd += list(config.extra_args)
    return cmd


def refine_pose(
    *,
    receptor_pdb: Path,
    seed_sdf: Path,
    out_sdf: Path,
    config: GninaRefineConfig | None = None,
    out_flex_pdb: Path | None = None,
    binary_path: Path | None = None,
    timeout: float | None = 600.0,
) -> tuple[Path, dict[str, float | None]]:
    """Run a single GNINA flex-res minimization. Returns (refined SDF, scores)."""
    cfg = config or GninaRefineConfig()
    binary = binary_path or find_bin("gnina").path
    out_sdf.parent.mkdir(parents=True, exist_ok=True)
    if out_flex_pdb is not None:
        out_flex_pdb.parent.mkdir(parents=True, exist_ok=True)
    flexdist_override: float | None = None
    if cfg.auto_flex:
        centroid = _seed_centroid(seed_sdf)
        if centroid is not None:
            mean_plddt = pocket_plddt(receptor_pdb, centroid, cfg.auto_flex_radius_a)
            if mean_plddt is not None and mean_plddt >= cfg.auto_flex_plddt_cutoff:
                flexdist_override = 0.0
    cmd = build_refine_cmd(
        binary,
        receptor_pdb=receptor_pdb,
        seed_sdf=seed_sdf,
        out_sdf=out_sdf,
        out_flex_pdb=out_flex_pdb,
        config=cfg,
        flexdist_override=flexdist_override,
    )
    started = time.time()
    proc = subprocess.run(
        cmd, capture_output=True, text=True, check=False, timeout=timeout
    )
    elapsed = time.time() - started
    if proc.returncode != 0 or not out_sdf.is_file():
        raise RuntimeError(
            f"gnina --minimize failed (exit {proc.returncode}, {elapsed:.1f}s)\n"
            f"cmd: {' '.join(cmd)}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    scores = {
        "affinity_kcal_mol": _match_float(_RE_AFFINITY, proc.stdout),
        "cnn_score": _match_float(_RE_CNN_SCORE, proc.stdout),
        "cnn_affinity": _match_float(_RE_CNN_AFFINITY, proc.stdout),
    }
    return out_sdf, scores


@dataclass(frozen=True)
class GninaSeed:
    """Lightweight protocol: any object with these fields can seed refinement."""

    pose_id: str
    sdf_path: Path
    receptor_pdb_path: Path
    ligand_index: int
    ligand_name: str


def _seeds_from_poses(poses: Sequence[object]) -> list[tuple[GninaSeed, float]]:
    """Adapt VinaPoseRecord-shaped objects into (seed, score) pairs.

    The score is Vina ``affinity_kcal_mol`` when available (lower is better);
    seeds without it sort to the back. Per-ligand top-K filtering should sort
    by this score before truncating so we refine the strongest seeds, not
    arbitrary file-order ones.
    """
    out: list[tuple[GninaSeed, float]] = []
    for p in poses:
        try:
            score = float(getattr(p, "affinity_kcal_mol", 0.0))
        except (TypeError, ValueError):
            score = 0.0
        try:
            out.append(
                (
                    GninaSeed(
                        pose_id=p.pose_id,  # type: ignore[attr-defined]
                        sdf_path=p.sdf_path,  # type: ignore[attr-defined]
                        receptor_pdb_path=p.receptor_pdb_path,  # type: ignore[attr-defined]
                        ligand_index=p.ligand_index,  # type: ignore[attr-defined]
                        ligand_name=p.ligand_name,  # type: ignore[attr-defined]
                    ),
                    score,
                )
            )
        except AttributeError:
            continue
    return out


def run_gnina_refine_lane(
    *,
    seed_poses: Sequence[object],
    out_dir: Path,
    config: GninaRefineConfig | None = None,
    keep_top_per_ligand: int | None = None,
) -> list[GninaRefinedPose]:
    """Refine each seed pose with GNINA flex-res; flatten into a new lane.

    ``seed_poses`` accepts any record exposing ``pose_id``, ``sdf_path``,
    ``receptor_pdb_path``, ``ligand_index``, and ``ligand_name`` (Lane C's
    ``VinaPoseRecord`` qualifies). Per-ligand ``keep_top_per_ligand`` caps
    the seed count after CNN ranking; ``None`` means refine every input.
    """
    cfg = config or GninaRefineConfig()
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds_with_score = _seeds_from_poses(seed_poses)
    if keep_top_per_ligand is not None and keep_top_per_ligand > 0:
        per_lig: dict[int, list[tuple[GninaSeed, float]]] = {}
        for s, score in seeds_with_score:
            per_lig.setdefault(s.ligand_index, []).append((s, score))
        seeds_with_score = []
        for lig_idx in sorted(per_lig):
            # Sort ascending: Vina kcal/mol is more negative = stronger.
            ranked = sorted(per_lig[lig_idx], key=lambda kv: kv[1])
            seeds_with_score.extend(ranked[:keep_top_per_ligand])
    seeds = [s for s, _ in seeds_with_score]

    refined: list[GninaRefinedPose] = []
    for seed in seeds:
        pose_id = f"gninaflex_{seed.pose_id}"
        out_sdf = out_dir / f"{pose_id}.sdf"
        flex_pdb = out_dir / f"{pose_id}.flex.pdb"
        try:
            _, scores = refine_pose(
                receptor_pdb=seed.receptor_pdb_path,
                seed_sdf=seed.sdf_path,
                out_sdf=out_sdf,
                out_flex_pdb=flex_pdb,
                config=cfg,
            )
        except (RuntimeError, FileNotFoundError):
            continue
        receptor_dst = out_dir / f"{pose_id}.receptor.pdb"
        receptor_dst.write_text(
            seed.receptor_pdb_path.read_text(encoding="utf-8"), encoding="utf-8"
        )
        refined.append(
            GninaRefinedPose(
                pose_id=pose_id,
                sdf_path=out_sdf,
                receptor_pdb_path=receptor_dst,
                seed_pose_id=seed.pose_id,
                ligand_index=seed.ligand_index,
                ligand_name=seed.ligand_name,
                cnn_score=scores.get("cnn_score"),
                cnn_affinity=scores.get("cnn_affinity"),
                affinity_kcal_mol=scores.get("affinity_kcal_mol"),
            )
        )
    return refined


def write_refine_manifest(
    out_path: Path, refined: Iterable[GninaRefinedPose]
) -> Path:
    """Write the poses.json the score collector reads."""
    import json

    out_path.parent.mkdir(parents=True, exist_ok=True)
    body = {
        "poses": [
            {
                "pose_id": r.pose_id,
                "sdf": r.sdf_path.name,
                "receptor_pdb": r.receptor_pdb_path.name,
                "seed_pose_id": r.seed_pose_id,
                "ligand_index": r.ligand_index,
                "ligand_name": r.ligand_name,
                "cnn_score": r.cnn_score,
                "cnn_affinity": r.cnn_affinity,
                "affinity_kcal_mol": r.affinity_kcal_mol,
            }
            for r in refined
        ]
    }
    out_path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    return out_path


__all__ = [
    "GninaRefineConfig",
    "GninaRefinedPose",
    "GninaSeed",
    "build_refine_cmd",
    "refine_pose",
    "run_gnina_refine_lane",
    "write_refine_manifest",
]
