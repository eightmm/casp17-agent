"""Multi-seed staging unique-index test (Chai1 + Protenix).

The cofolder loops in ``casp17.cli._stage_fold`` aggregate per-seed sample
lists; without renumbering, ``stage_outputs`` would write
``model_0.cif`` once per seed and silently overwrite. We re-validate the
renumbering scheme here without invoking the GPU runners.
"""

from __future__ import annotations

import dataclasses as _dc
from pathlib import Path

from casp17.fold.chai1 import Chai1Sample
from casp17.fold.chai1 import stage_outputs as chai_stage
from casp17.fold.protenix import ProtenixSample
from casp17.fold.protenix import stage_outputs as protenix_stage


def _write_dummy_cif(p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("# dummy cif\n", encoding="utf-8")
    return p


def test_chai_multiseed_staging_renumbers_unique(tmp_path: Path) -> None:
    seed0 = [
        Chai1Sample(
            sample_index=i,
            cif_path=_write_dummy_cif(tmp_path / f"seed_00/pred.model_idx_{i}.cif"),
            confidence_score=0.5,
            iptm=None,
            ptm=None,
            plddt=None,
        )
        for i in range(3)
    ]
    seed1 = [
        Chai1Sample(
            sample_index=i,  # collides with seed0!
            cif_path=_write_dummy_cif(tmp_path / f"seed_01/pred.model_idx_{i}.cif"),
            confidence_score=0.6,
            iptm=None,
            ptm=None,
            plddt=None,
        )
        for i in range(3)
    ]

    aggregated: list[Chai1Sample] = []
    for seed_samples in (seed0, seed1):
        offset = len(aggregated)
        for s in seed_samples:
            aggregated.append(_dc.replace(s, sample_index=offset))
            offset += 1

    indices = [s.sample_index for s in aggregated]
    assert indices == [0, 1, 2, 3, 4, 5]
    staged = chai_stage(aggregated, tmp_path / "staged")
    assert {p.name for p in staged} == {f"model_{i}.cif" for i in range(6)}


def test_protenix_multiseed_staging_renumbers_unique(tmp_path: Path) -> None:
    seed0 = [
        ProtenixSample(
            sample_index=i,
            cif_path=_write_dummy_cif(tmp_path / f"seed_00/sample_{i}.cif"),
            confidence_score=0.5,
            iptm=None,
            ptm=None,
            plddt=None,
        )
        for i in range(2)
    ]
    seed1 = [
        ProtenixSample(
            sample_index=i,
            cif_path=_write_dummy_cif(tmp_path / f"seed_01/sample_{i}.cif"),
            confidence_score=0.55,
            iptm=None,
            ptm=None,
            plddt=None,
        )
        for i in range(2)
    ]

    aggregated: list[ProtenixSample] = []
    for seed_samples in (seed0, seed1):
        offset = len(aggregated)
        for s in seed_samples:
            aggregated.append(_dc.replace(s, sample_index=offset))
            offset += 1

    staged = protenix_stage(aggregated, tmp_path / "staged")
    assert {p.name for p in staged} == {f"model_{i}.cif" for i in range(4)}
