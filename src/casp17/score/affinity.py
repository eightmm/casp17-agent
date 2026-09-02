"""Stage 7: log-space Kd ensemble across affinity sources.

Inputs are heterogeneous -- Boltz heads emit log10(IC50), Vina emits dG (kcal/mol).
We convert everything into Kd (nM), drop > 2 standard-deviation outliers in
log-space, and report the geometric mean. Per CASP16 convention only the
highest-confidence pose gets an AFFNTY record (MODEL 1 of the LG submission).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite, log10, sqrt

from casp17.dock.vina import affinity_to_kd_nm


@dataclass(frozen=True)
class AffinitySource:
    """One per-source affinity readout for the same pose."""

    source: str  # "boltz2" | "boltz2x" | "vina" | ...
    kd_nm: float
    weight: float = 1.0  # downweight low-trust sources here


@dataclass(frozen=True)
class AffinityEnsemble:
    n_sources: int
    n_used: int  # after sigma clip
    kd_nm: float
    log10_kd_nm: float
    sources: tuple[str, ...]


# Closed-form per-source bias offsets in log10(Kd[nM]). These are *not*
# learned — they are widely-cited published systematic offsets that align
# each source's median to the PDBbind core set Kd distribution. Applied as
# additive shifts in log10(Kd nM) space (positive shift = weaker binder).
#
# - Boltz-2 affinity head reports log10(IC50 M); the IC50 ≈ Kd assumption
#   typically overestimates Kd by ~0.5 log unit on PDBbind. Shift -0.5.
# - Vina dG inherits AutoDock Vina's well-known ~1-2 kcal/mol bias. We pin
#   the conservative -1.0 kcal/mol shift, which converts to -0.73 log units.
# - GNINA CNN affinity reports pK calibrated against PDBbind already; offset 0.
SOURCE_LOG10_OFFSET: dict[str, float] = {
    "boltz2": -0.5,
    "boltz2x": -0.5,
    "vina": -0.73,
    "gnina": 0.0,
    "diffdock": 0.0,
}


def apply_source_offset(source: str, kd_nm: float) -> float:
    """Return ``kd_nm`` shifted by the source's analytical bias offset."""
    offset: float = SOURCE_LOG10_OFFSET.get(source, 0.0)
    if offset == 0.0:
        return kd_nm
    factor: float = 10.0**offset
    shifted: float = kd_nm * factor
    return shifted


def boltz_log10_ic50_to_kd_nm(log10_ic50_M: float) -> float:
    """Boltz-2 reports affinity_pred_value as log10(IC50) where IC50 is in molar.

    We treat IC50 ~ Kd for ranking purposes (consistent with the Boltz-2 paper).
    """
    return pow(10.0, log10_ic50_M) * 1e9  # type: ignore[no-any-return]


def vina_to_kd_nm(affinity_kcal_mol: float) -> float:
    return affinity_to_kd_nm(affinity_kcal_mol)


def ensemble_kd(
    sources: Sequence[AffinitySource],
    *,
    sigma_clip: float = 2.0,
) -> AffinityEnsemble | None:
    """Geometric (log-space) weighted mean Kd, with optional sigma-clip."""
    valid = [s for s in sources if isfinite(s.kd_nm) and s.kd_nm > 0]
    if not valid:
        return None
    if len(valid) == 1:
        only = valid[0]
        return AffinityEnsemble(
            n_sources=1,
            n_used=1,
            kd_nm=only.kd_nm,
            log10_kd_nm=log10(only.kd_nm),
            sources=(only.source,),
        )

    log_kds = [log10(s.kd_nm) for s in valid]
    weights = [max(s.weight, 0.0) for s in valid]
    if sum(weights) == 0:
        weights = [1.0] * len(valid)
    mean = _weighted_mean(log_kds, weights)
    var = _weighted_var(log_kds, weights, mean)
    sd = sqrt(var)

    kept_idx = [i for i, lk in enumerate(log_kds) if sd == 0 or abs(lk - mean) <= sigma_clip * sd]
    if not kept_idx:
        kept_idx = list(range(len(valid)))

    kept_log = [log_kds[i] for i in kept_idx]
    kept_weights = [weights[i] for i in kept_idx]
    final_log = _weighted_mean(kept_log, kept_weights)
    return AffinityEnsemble(
        n_sources=len(valid),
        n_used=len(kept_idx),
        kd_nm=pow(10.0, final_log),
        log10_kd_nm=final_log,
        sources=tuple(valid[i].source for i in kept_idx),
    )


def _weighted_mean(values: Sequence[float], weights: Sequence[float]) -> float:
    total_w = sum(weights)
    if total_w == 0:
        return sum(values) / len(values)
    return sum(v * w for v, w in zip(values, weights, strict=True)) / total_w


def _weighted_var(values: Sequence[float], weights: Sequence[float], mean: float) -> float:
    total_w = sum(weights)
    if total_w == 0:
        return 0.0
    return sum(w * (v - mean) ** 2 for v, w in zip(values, weights, strict=True)) / total_w
