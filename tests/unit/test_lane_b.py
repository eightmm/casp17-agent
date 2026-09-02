"""Unit tests for Lane B orchestration helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from casp17.dock.lane_b import _holo_cif_path


def test_holo_cif_path_lowercase(tmp_path: Path) -> None:
    (tmp_path / "1abc.cif.gz").write_bytes(b"")
    assert _holo_cif_path(tmp_path, "1ABC") == tmp_path / "1abc.cif.gz"


def test_holo_cif_path_uppercase(tmp_path: Path) -> None:
    (tmp_path / "1ABC.cif.gz").write_bytes(b"")
    assert _holo_cif_path(tmp_path, "1abc") == tmp_path / "1ABC.cif.gz"


def test_holo_cif_path_uncompressed(tmp_path: Path) -> None:
    (tmp_path / "1abc.cif").write_bytes(b"")
    assert _holo_cif_path(tmp_path, "1ABC") == tmp_path / "1abc.cif"


def test_holo_cif_path_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _holo_cif_path(tmp_path, "9zzz")
