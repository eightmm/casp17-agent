"""Tests for the closed-form per-source affinity offsets (no learning)."""

from __future__ import annotations

from math import isclose

from casp17.score.affinity import (
    SOURCE_LOG10_OFFSET,
    apply_source_offset,
)


def test_unknown_source_returns_input() -> None:
    assert apply_source_offset("never-heard-of-it", 12.34) == 12.34


def test_vina_offset_strengthens_kd() -> None:
    # Vina has a -0.73 log10 offset (i.e. shrinks Kd nM by ~5.4x).
    raw = 1000.0
    shifted = apply_source_offset("vina", raw)
    assert isclose(shifted, raw * 10 ** SOURCE_LOG10_OFFSET["vina"], rel_tol=1e-9)
    assert shifted < raw


def test_gnina_offset_zero() -> None:
    raw = 50.0
    assert apply_source_offset("gnina", raw) == raw


def test_boltz_and_boltz2x_match() -> None:
    raw = 100.0
    assert apply_source_offset("boltz2", raw) == apply_source_offset("boltz2x", raw)
