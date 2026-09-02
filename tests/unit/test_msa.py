"""Unit tests for the JackHMMER MSA wrapper (cmd assembly + Stockholm parser)."""

from __future__ import annotations

from pathlib import Path

from casp17.search.msa import (
    JackhmmerConfig,
    _sequence_cache_key,
    _stockholm_to_a3m_manual,
    build_jackhmmer_cmd,
)


def test_build_jackhmmer_cmd_includes_knobs(tmp_path: Path) -> None:
    cmd = build_jackhmmer_cmd(
        Path("/p/jackhmmer"),
        query_fasta=tmp_path / "q.fa",
        target_db=tmp_path / "db.fa",
        out_sto=tmp_path / "msa.sto",
        config=JackhmmerConfig(n_iter=4, e_value=1e-4, incE=1e-5, cpu=8),
    )
    assert cmd[0] == "/p/jackhmmer"
    joined = " ".join(cmd)
    assert "-N 4" in joined
    assert "-E 0.0001" in joined
    assert "--incE 1e-05" in joined
    assert "--cpu 8" in joined
    assert "--noali" in cmd
    assert "-A" in cmd


def test_cache_key_stable_for_same_inputs(tmp_path: Path) -> None:
    db = tmp_path / "db.fa"
    db.write_text("dummy", encoding="utf-8")
    cfg = JackhmmerConfig(n_iter=3, e_value=1e-3, incE=1e-3)
    a = _sequence_cache_key("MTEYK", db, cfg)
    b = _sequence_cache_key("MTEYK", db, cfg)
    assert a == b
    assert len(a) == 16


def test_cache_key_changes_with_sequence_or_config(tmp_path: Path) -> None:
    db = tmp_path / "db.fa"
    db.write_text("dummy", encoding="utf-8")
    cfg = JackhmmerConfig()
    base = _sequence_cache_key("MTEYK", db, cfg)
    assert _sequence_cache_key("MAEYK", db, cfg) != base  # sequence changed
    assert _sequence_cache_key("MTEYK", db, JackhmmerConfig(n_iter=4)) != base


def test_stockholm_to_a3m_basic_round_trip(tmp_path: Path) -> None:
    sto = tmp_path / "msa.sto"
    sto.write_text(
        "# STOCKHOLM 1.0\n"
        "query/1-10  MTEYKLVVVG\n"
        "hit_a/2-11  MTEYK--VG\n"
        "//\n",
        encoding="utf-8",
    )
    a3m = _stockholm_to_a3m_manual(sto, tmp_path / "msa.a3m")
    body = a3m.read_text(encoding="utf-8")
    assert ">query/1-10" in body
    assert ">hit_a/2-11" in body
    assert "MTEYKLVVVG" in body
