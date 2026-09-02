"""Unit tests for the axis-S wrapper (no MMseqs2 binary required)."""

from __future__ import annotations

from pathlib import Path

import pytest

from casp17.search.sequence import (
    DEFAULT_FORMAT_COLUMNS,
    MmseqsConfig,
    SequenceHit,
    build_convertalis_cmd,
    build_createdb_cmd,
    build_search_cmd,
    dedupe_by_chain,
    parse_blast_tab,
)
from casp17.search.sequence import _split_target_id as split_target_id


def test_split_target_id_round_trip() -> None:
    assert split_target_id("1abc_A") == ("1ABC", "A")
    assert split_target_id("8ZX9_HH") == ("8ZX9", "HH")


def test_split_target_id_rejects_missing_separator() -> None:
    with pytest.raises(ValueError, match="lacks '_'"):
        split_target_id("1ABCA")


def test_parse_blast_tab_one_row() -> None:
    text = "Q01\t1ABC_A\t0.85\t1.2e-30\t180\t512.4\t0.95\t0.92\n"
    hits = parse_blast_tab(text)
    assert hits == [
        SequenceHit(
            pdb_id="1ABC",
            chain_id="A",
            target_raw="1ABC_A",
            seq_id=0.85,
            e_value=1.2e-30,
            aln_len=180,
            bits=512.4,
            q_cov=0.95,
            t_cov=0.92,
        )
    ]


def test_parse_blast_tab_skips_comments_and_blanks() -> None:
    text = "# this is a comment line\n\nQ01\t1ABC_A\t0.42\t1e-3\t100\t120.5\t0.90\t0.80\n"
    hits = parse_blast_tab(text)
    assert len(hits) == 1


def test_parse_blast_tab_rejects_short_row() -> None:
    text = "Q01\t1ABC_A\t0.42\n"
    with pytest.raises(ValueError, match="BLAST tab row has 3 columns"):
        parse_blast_tab(text)


def test_parse_blast_tab_format_must_have_required_columns() -> None:
    with pytest.raises(ValueError, match="missing required column"):
        parse_blast_tab("anything", columns=("foo", "bar"))


def test_dedupe_by_chain_keeps_lowest_evalue() -> None:
    rows = [
        SequenceHit("1ABC", "A", "1ABC_A", 0.30, 1e-2, 100, 120.0, 0.5, 0.5),
        SequenceHit("1ABC", "A", "1ABC_A", 0.80, 1e-30, 200, 510.0, 0.9, 0.9),
        SequenceHit("2DEF", "B", "2DEF_B", 0.50, 1e-10, 150, 310.0, 0.7, 0.7),
    ]
    deduped = dedupe_by_chain(rows)
    assert len(deduped) == 2
    assert deduped[0].pdb_id == "1ABC"
    assert deduped[0].e_value == 1e-30


def test_default_columns_have_expected_shape() -> None:
    assert "target" in DEFAULT_FORMAT_COLUMNS
    assert "pident" in DEFAULT_FORMAT_COLUMNS
    assert len(DEFAULT_FORMAT_COLUMNS) == 8


def test_build_search_cmd_includes_all_knobs(tmp_path: Path) -> None:
    cfg = MmseqsConfig(e_value=1e-4, max_seqs=300, sensitivity=8.5, min_seq_id=0.0)
    cmd = build_search_cmd(
        Path("/repo/external/bin/mmseqs"),
        query_db=tmp_path / "qdb",
        target_db=tmp_path / "tdb",
        result_db=tmp_path / "rdb",
        work_dir=tmp_path / "tmp",
        config=cfg,
        threads=8,
    )
    assert cmd[0] == "/repo/external/bin/mmseqs"
    assert cmd[1] == "search"
    assert "-e" in cmd and "0.0001" in cmd
    assert "--max-seqs" in cmd and "300" in cmd
    assert "-s" in cmd and "8.5" in cmd
    assert "--threads" in cmd and "8" in cmd


def test_build_search_cmd_passes_through_extra_args(tmp_path: Path) -> None:
    cfg = MmseqsConfig(extra_search_args=("--cov-mode", "1"))
    cmd = build_search_cmd(
        Path("/x/mmseqs"),
        query_db=tmp_path / "q",
        target_db=tmp_path / "t",
        result_db=tmp_path / "r",
        work_dir=tmp_path / "w",
        config=cfg,
    )
    assert cmd[-2:] == ["--cov-mode", "1"]


def test_build_createdb_and_convertalis_cmds(tmp_path: Path) -> None:
    create = build_createdb_cmd(Path("/x/mmseqs"), tmp_path / "f.fa", tmp_path / "qdb")
    assert create == ["/x/mmseqs", "createdb", str(tmp_path / "f.fa"), str(tmp_path / "qdb")]

    convert = build_convertalis_cmd(
        Path("/x/mmseqs"),
        query_db=tmp_path / "qdb",
        target_db=tmp_path / "tdb",
        result_db=tmp_path / "rdb",
        output_tsv=tmp_path / "hits.m8",
    )
    assert convert[1] == "convertalis"
    assert "--format-output" in convert
