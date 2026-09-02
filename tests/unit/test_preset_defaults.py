"""Tests for casp17.cli._preset_fold_defaults preset → fold knob mapping."""

from __future__ import annotations

import pytest

from casp17.cli import _preset_fold_defaults


def test_fast_preset_is_single_seed_boltz_only() -> None:
    models, seeds, samples = _preset_fold_defaults("fast")
    assert models == "boltz2"
    assert seeds == 1
    assert samples == 3


def test_balanced_preset_uses_two_seeds() -> None:
    models, seeds, samples = _preset_fold_defaults("balanced")
    assert "boltz2" in models
    assert "chai1" in models
    assert seeds == 2
    assert samples == 5


def test_quality_preset_includes_protenix_and_more_seeds() -> None:
    models, seeds, samples = _preset_fold_defaults("quality")
    assert "protenix" in models
    assert "boltz2x" in models  # variant with potentials
    assert "chai1" in models
    assert seeds == 5
    assert samples == 5


def test_unknown_preset_falls_back_to_balanced() -> None:
    assert _preset_fold_defaults("typo") == _preset_fold_defaults("balanced")


@pytest.mark.parametrize("preset", ["fast", "balanced", "quality"])
def test_preset_seeds_are_strictly_positive(preset: str) -> None:
    _, seeds, samples = _preset_fold_defaults(preset)
    assert seeds >= 1
    assert samples >= 1
