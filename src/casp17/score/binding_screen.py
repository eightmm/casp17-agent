"""Ligand-series stage-1 binding-probability screening.

Reads Boltz-2 per-ligand affinity outputs from a completed ligand-series fold
and formats the CASP stage-1 bind.txt deliverable.

Series fold output layout
-------------------------
Produced by ``casp17 fold --ligand-series`` (``_stage_fold`` with
``ligand_series=True``).

Input YAMLs are named ``series_L{index}.yaml`` by
:func:`casp17.fold.boltz2.prepare_series_inputs`.  Each Boltz job writes to:

  job_dir / "boltz_results_series_L{index}" / "predictions" / "series_L{index}" /

where ``job_dir = seed_dir / "series_jobs" / "series_L{index}"``.

*Single-seed* (``--seeds 1``), ``seed_dir == fold_root``::

    <fold_root>/
      series_jobs/series_L{idx}/
        boltz_results_series_L{idx}/predictions/series_L{idx}/
          affinity_series_L{idx}.json
          series_L{idx}_model_0.cif  ...

*Multi-seed* (``--seeds N``), ``seed_dir == fold_root/seed_{NN}``::

    <fold_root>/
      seed_00/series_jobs/series_L{idx}/
        boltz_results_series_L{idx}/predictions/series_L{idx}/
          affinity_series_L{idx}.json ...
      seed_01/...

Affinity JSON structure
-----------------------
Boltz writes one JSON per job containing::

    {
        "affinity_probability_binary": <float>,   # mean over diffusion samples
        "affinity_probability_binary1": <float>,  # sample 1
        ...
    }

The un-numbered key is already Boltz's internal mean over its diffusion samples
for that seed.  :func:`extract_ligand_binding` averages this value across seeds.

CIF selection
-------------
``series_L{index}_model_0.cif`` from the first seed (sorted glob order) is used
for pocket-residue extraction.  Model 0 is Boltz's highest-confidence sample
within a seed run, which is sufficient for 5-Å contact enumeration.
"""

from __future__ import annotations

import contextlib
import json
import logging
from pathlib import Path

from pydantic import BaseModel

from casp17.fold.extract import extract_cofolded_pose
from casp17.score.pocket_plddt import compute_pocket_plddt

log = logging.getLogger(__name__)


class LigandBindingResult(BaseModel):
    """Stage-1 binding prediction for one ligand.

    ``prob`` is the FINAL ranking score written to the bind.txt (in [0, 1]).
    Before :func:`fuse_binding_scores` runs it equals ``raw_prob``; after fusion
    it is the rank-fused blend of ``raw_prob`` and ``iptm``. ``raw_prob`` and
    ``iptm`` are kept for the transparency sidecar.
    """

    ligand_index: int
    casp_id: str
    prob: float
    pocket_residues: list[str]  # sorted ["A75", "A77", ...], deduped
    raw_prob: float = 0.0  # Boltz affinity_probability_binary (mean over seeds)
    iptm: float | None = None  # Boltz ligand_iptm (per-ligand interface confidence)
    cnn_score: float | None = None  # GNINA CNNscore (physics/CNN pose binding prob)


def extract_ligand_binding(
    series_job_dir: Path,
    ligand_index: int,
    casp_id: str,
    ligand_name: str,
    ligand_smiles: str,
    *,
    work_dir: Path,
) -> LigandBindingResult | None:
    """Read Boltz affinity outputs for one ligand; return None when fold is missing.

    ``series_job_dir`` is the fold-backend root (e.g. ``runs/<id>/fold/boltz2``).
    Affinity JSONs are located by a tolerant glob keyed on ``ligand_index``; both
    single-seed and multi-seed layouts are handled transparently.
    ``affinity_probability_binary`` is averaged across all seeds found.
    Pocket residues (5 Å cutoff) are extracted from ``model_0`` of the first seed.
    """
    stem = f"series_L{ligand_index}"
    aff_filename = f"affinity_{stem}.json"

    # Tolerant glob: handles single-seed (series_jobs/…) and multi-seed
    # (seed_NN/series_jobs/…) layouts without hard-coding directory depth.
    affinity_jsons = sorted(series_job_dir.rglob(aff_filename))
    if not affinity_jsons:
        return None

    probs: list[float] = []
    iptms: list[float] = []
    best_cif: Path | None = None

    for aff_json in affinity_jsons:
        try:
            blob = json.loads(aff_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("cannot read %s: %s", aff_json, exc)
            continue
        prob_val = blob.get("affinity_probability_binary")
        if prob_val is not None:
            with contextlib.suppress(TypeError, ValueError):
                probs.append(float(prob_val))
        # Per-ligand interface confidence from the model_0 confidence JSON in the
        # same predictions dir. ``ligand_iptm`` varies per ligand (the receptor is
        # shared, so global pLDDT/ptm are ~constant and non-discriminative); it is
        # orthogonal to the affinity head (empirical corr ~0.5) and improves the
        # ranking blend. Fall back to the generic ``iptm`` key.
        conf_json = aff_json.parent / f"confidence_{stem}_model_0.json"
        if conf_json.is_file():
            with contextlib.suppress(OSError, json.JSONDecodeError):
                cblob = json.loads(conf_json.read_text(encoding="utf-8"))
                iptm_val = cblob.get("ligand_iptm", cblob.get("iptm"))
                if isinstance(iptm_val, (int, float)):
                    iptms.append(float(iptm_val))
        # Look for model_0 CIF in the same predictions directory.
        cif_candidate = aff_json.parent / f"{stem}_model_0.cif"
        if best_cif is None and cif_candidate.is_file():
            best_cif = cif_candidate

    if not probs:
        return None

    mean_prob = sum(probs) / len(probs)
    mean_iptm = sum(iptms) / len(iptms) if iptms else None

    pocket_residues: list[str] = []
    if best_cif is not None:
        try:
            pose = extract_cofolded_pose(
                best_cif,
                ligand_index=ligand_index,
                ligand_name=ligand_name,
                ligand_smiles=ligand_smiles,
                out_dir=work_dir,
                pose_id=f"screen_{casp_id}",
                model_index=0,
            )
            pocket = compute_pocket_plddt(pose.receptor_pdb_path, pose.sdf_path, radius_a=5.0)
            if pocket is not None:
                seen: set[str] = set()
                for res in pocket.residues:  # already sorted by (chain_id, resi)
                    tag = f"{res.chain_id}{res.resi}"
                    if tag not in seen:
                        seen.add(tag)
                        pocket_residues.append(tag)
        except (LookupError, ValueError, FileNotFoundError, OSError) as exc:
            log.warning("pocket extraction failed for %s: %s", casp_id, exc)
        # Fallback: some cofolded poses have distorted geometry RDKit rejects
        # (bad valence), leaving no pocket. Recompute directly from CIF heavy-atom
        # coordinates (no RDKit) — the pocket only needs 5 Å contacts. A score>0
        # row with no pocket is rejected by the CASP validator, so this must not
        # be left empty.
        if not pocket_residues:
            pocket_residues = _pocket_from_cif(best_cif, ligand_index, radius_a=5.0)

    return LigandBindingResult(
        ligand_index=ligand_index,
        casp_id=casp_id,
        prob=mean_prob,  # provisional; fuse_binding_scores overwrites with the blend
        pocket_residues=pocket_residues,
        raw_prob=mean_prob,
        iptm=mean_iptm,
    )


def _pocket_from_cif(cif_path: Path, ligand_index: int, *, radius_a: float = 5.0) -> list[str]:
    """5 Å pocket residues from raw CIF coords (no RDKit) — robust to bad valence.

    Ligand chain is ``L<index>`` (cofolder convention). Returns ``{chain}{resnum}``
    tags for any non-ligand-chain residue with a heavy atom within ``radius_a`` of
    any ligand heavy atom, sorted by (chain, resnum).
    """
    import gemmi

    try:
        st = gemmi.read_structure(str(cif_path))
    except (OSError, RuntimeError, ValueError):
        return []
    if not len(st):
        return []
    model = st[0]
    lig_id = f"L{ligand_index}"
    lig_pos = [
        atom.pos
        for chain in model
        if chain.name == lig_id
        for res in chain
        for atom in res
        if atom.element != gemmi.Element("H")
    ]
    if not lig_pos:
        return []
    seen: set[str] = set()
    tags: list[str] = []
    for chain in model:
        if chain.name == lig_id or (
            len(chain.name) >= 2 and chain.name[0] == "L" and chain.name[1:].isdigit()
        ):
            continue  # skip ligand / other small-molecule chains
        for res in chain:
            contact = any(
                atom.element != gemmi.Element("H") and any(atom.pos.dist(lp) <= radius_a for lp in lig_pos)
                for atom in res
            )
            if contact:
                tag = f"{chain.name[:1]}{res.seqid.num}"
                if tag not in seen:
                    seen.add(tag)
                    tags.append(tag)
    tags.sort(key=lambda t: (t[0], int(t[1:])))
    return tags


def _percentile_ranks(values: list[float]) -> list[float]:
    """Map values to ascending percentile ranks in [0, 1] (highest value -> 1.0)."""
    n = len(values)
    if n == 0:
        return []
    if n == 1:
        return [1.0]
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    for rank, i in enumerate(order):
        ranks[i] = rank / (n - 1)
    return ranks


def _axis_ranks(
    results: list[LigandBindingResult], getter: object
) -> list[float] | None:
    """Percentile ranks for one signal; None if no result carries it.

    Missing values are filled with the median of present values so a ligand
    lacking the signal lands mid-rank (neither rewarded nor penalised).
    """
    vals = [getter(r) for r in results]  # type: ignore[operator]
    present = [v for v in vals if v is not None]
    if not present:
        return None
    median = sorted(present)[len(present) // 2]
    return _percentile_ranks([v if v is not None else median for v in vals])


def fuse_binding_scores(
    results: list[LigandBindingResult],
    *,
    prob_weight: float = 0.5,
    iptm_weight: float = 0.0,
    cnn_weight: float = 0.5,
) -> list[LigandBindingResult]:
    """Blend raw_prob + iptm + GNINA cnn_score by weighted rank-fusion, then remap.

    Default = equal rank-sum of the two ORTHOGONAL binding estimators, ``raw_prob``
    (Boltz affinity head) and ``cnn_score`` (GNINA CNN), which are near-independent
    (empirical corr ~0.08) — a parameter-free Borda consensus, the most defensible
    choice absent labels to tune weights. ``iptm`` is off by default: it is a
    per-ligand confidence proxy, ~0.5-correlated with raw_prob (partly redundant)
    and not a direct binding estimate, so equal-weighting it would dilute the two
    strong signals. It stays available (set ``iptm_weight>0``) for experiments.

    The CASP stage-1 score is ranked, so we rank-fuse (order-only, calibration-free)
    per-ligand signals, each an estimate of binding propensity:

    - ``raw_prob``  — Boltz affinity head (purpose-built binder probability)
    - ``iptm``      — Boltz ligand interface confidence (orthogonal, ~0.5 corr)
    - ``cnn_score`` — GNINA CNN pose-binding probability (orthogonal physics/CNN)

    Weights apply only to signals actually present (renormalised), so this degrades
    gracefully to 2-way (prob+iptm) or prob-only when cnn/iptm are absent. We then
    **quantile-remap** onto the raw_prob distribution: final scores are the raw_prob
    values reassigned in blended order, keeping magnitudes probability-like
    (fragment-appropriate, capped at Boltz's max) while the ranking gains from the
    consensus. Mutates ``prob`` in place; returns the list.
    """
    if not results:
        return results
    axes: list[tuple[float, list[float]]] = []
    # prob axis always present (raw_prob defined for every result)
    if prob_weight > 0:
        axes.append((prob_weight, _percentile_ranks([r.raw_prob for r in results])))
    if iptm_weight > 0:
        pr_iptm = _axis_ranks(results, lambda r: r.iptm)
        if pr_iptm is not None:
            axes.append((iptm_weight, pr_iptm))
    if cnn_weight > 0:
        pr_cnn = _axis_ranks(results, lambda r: r.cnn_score)
        if pr_cnn is not None:
            axes.append((cnn_weight, pr_cnn))
    if not axes:  # all weights zero / signals absent -> fall back to raw_prob
        axes.append((1.0, _percentile_ranks([r.raw_prob for r in results])))

    total_w = sum(w for w, _ in axes)
    fused = [
        sum(w * ax[i] for w, ax in axes) / total_w for i in range(len(results))
    ]
    sorted_raw = sorted(r.raw_prob for r in results)
    order = sorted(range(len(results)), key=lambda i: fused[i])  # ascending by blend
    for pos, i in enumerate(order):
        results[i].prob = sorted_raw[pos]
    return results


def format_bind_txt(results: list[LigandBindingResult]) -> str:
    """Emit CASP stage-1 bind.txt rows, one per ligand in index order.

    Each row: ``<casp_id> <prob:.3f> [<pocket>]``. Three decimals preserve rank
    resolution across the compressed fragment score range (many ties at 2 dp).

    The CASP validator enforces: score>0 REQUIRES a pocket-residue list. A ligand
    whose fold produced no usable pose (no pocket obtainable) therefore cannot be
    emitted as a binder — we write it as a non-binder (``0.000``, no pocket), the
    honest call since there is no binding evidence to report.
    """
    rows: list[str] = []
    for r in sorted(results, key=lambda x: x.ligand_index):
        if r.prob > 0.0 and r.pocket_residues:
            pocket = ",".join(r.pocket_residues)
            rows.append(f"{r.casp_id} {r.prob:.3f} {pocket}")
        else:  # non-binder or no usable pose -> score 0, no pocket (validator-safe)
            rows.append(f"{r.casp_id} 0.000")
    return "\n".join(rows) + "\n" if rows else ""


__all__ = [
    "LigandBindingResult",
    "extract_ligand_binding",
    "format_bind_txt",
    "fuse_binding_scores",
]
