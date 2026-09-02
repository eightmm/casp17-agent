"""Tests for casp17.search.quarantine."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from casp17.search.merge import MergedHit
from casp17.search.quarantine import (
    backfill_dates,
    filter_by_cutoff,
    load_date_index,
    parse_cutoff,
)


def _hit(pdb_id: str, release_date: str | None) -> MergedHit:
    return MergedHit(pdb_id=pdb_id, chain_id="A", release_date=release_date)


def test_parse_cutoff_accepts_iso_date() -> None:
    d = parse_cutoff("2025-05-01")
    assert d.year == 2025
    assert d.month == 5
    assert d.day == 1


def test_parse_cutoff_rejects_garbage() -> None:
    with pytest.raises(ValueError):
        parse_cutoff("yesterday")


def test_filter_drops_post_cutoff_hits() -> None:
    hits = [
        _hit("1abc", "2020-01-01"),  # kept
        _hit("2def", "2026-01-01"),  # dropped
        _hit("3ghi", "2023-06-15"),  # kept
    ]
    res = filter_by_cutoff(hits, "2025-01-01")
    assert {h.pdb_id for h in res.kept} == {"1abc", "3ghi"}
    assert [h.pdb_id for h in res.dropped] == ["2def"]
    assert res.cutoff == "2025-01-01"


def test_filter_keeps_unknown_date_by_default() -> None:
    hits = [
        _hit("1abc", None),
        _hit("2def", "2026-01-01"),
    ]
    res = filter_by_cutoff(hits, "2025-01-01")
    assert {h.pdb_id for h in res.kept} == {"1abc"}
    assert res.n_unknown_date == 1


def test_filter_drop_unknown_when_strict() -> None:
    hits = [
        _hit("1abc", None),
        _hit("2def", "2020-01-01"),
    ]
    res = filter_by_cutoff(hits, "2025-01-01", drop_unknown=True)
    assert {h.pdb_id for h in res.kept} == {"2def"}
    assert {h.pdb_id for h in res.dropped} == {"1abc"}


def test_filter_handles_truncated_iso_date() -> None:
    hits = [_hit("1abc", "2020-06-15T00:00:00")]  # full ISO, not just date
    res = filter_by_cutoff(hits, "2025-01-01")
    assert res.n_kept == 1


def test_load_date_index_returns_empty_when_missing(tmp_path: Path) -> None:
    assert load_date_index(tmp_path / "nope.json") == {}


def test_load_date_index_lowercases_keys(tmp_path: Path) -> None:
    path = tmp_path / "dates.json"
    path.write_text(json.dumps({"1ABC": "2020-01-01", "2def": "2021-06-15"}), encoding="utf-8")
    idx = load_date_index(path)
    assert idx == {"1abc": "2020-01-01", "2def": "2021-06-15"}


def test_backfill_dates_stamps_missing_only() -> None:
    hits = [
        _hit("1abc", None),
        _hit("2def", "2024-01-01"),  # already has a date — don't touch
        _hit("3ghi", None),
    ]
    idx = {"1abc": "2019-05-05", "3ghi": "2022-06-06"}
    out, n = backfill_dates(hits, idx)
    assert n == 2
    assert out[0].release_date == "2019-05-05"
    assert out[1].release_date == "2024-01-01"
    assert out[2].release_date == "2022-06-06"
