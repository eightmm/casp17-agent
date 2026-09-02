"""Unit tests for the Foldseek (axis-F) wrapper.

Run-time tests don't shell out — they cover argv assembly + tabular parser.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from casp17.search.structure import (
    DEFAULT_FORMAT_OUTPUT,
    FoldseekConfig,
    StructureHit,
    build_easy_search_cmd,
    dedupe_by_chain,
    parse_foldseek_tab,
)


def test_parse_foldseek_tab_strips_cif_suffix() -> None:
    text = (
        "query.pdb\t1abc.cif.gz_A\t1e-12\t250\t180\t200\t220\t0.85\t0.78\n"
        "query.pdb\t9zzz.cif_B\t1e-05\t180\t140\t200\t180\t0.55\t0.60\n"
    )
    hits = parse_foldseek_tab(text)
    assert [h.pdb_id for h in hits] == ["1ABC", "9ZZZ"]
    assert hits[0].chain_id == "A"
    assert hits[0].aln_tm_score == pytest.approx(0.85)
    assert hits[0].lddt == pytest.approx(0.78)
    assert hits[1].coverage == pytest.approx(140 / 200)


def test_dedupe_keeps_best_tm() -> None:
    a_high = StructureHit(
        pdb_id="1ABC",
        chain_id="A",
        target_raw="1abc.cif_A",
        aln_tm_score=0.90,
        lddt=0.85,
        e_value=1e-30,
        bits=400,
        aln_len=200,
        q_len=210,
        t_len=210,
    )
    a_low = StructureHit(
        pdb_id="1ABC",
        chain_id="A",
        target_raw="1abc.cif_A",
        aln_tm_score=0.30,
        lddt=0.40,
        e_value=1e-3,
        bits=80,
        aln_len=120,
        q_len=210,
        t_len=210,
    )
    deduped = dedupe_by_chain([a_low, a_high])
    assert len(deduped) == 1
    assert deduped[0].aln_tm_score == pytest.approx(0.90)


def test_easy_search_cmd_includes_thresholds(tmp_path: Path) -> None:
    cmd = build_easy_search_cmd(
        Path("foldseek"),
        query=tmp_path / "query.pdb",
        target_db=tmp_path / "target",
        output_tsv=tmp_path / "out.tsv",
        tmp_dir=tmp_path / "tmp",
        config=FoldseekConfig(tm_score_threshold=0.5, lddt_threshold=0.6),
        threads=4,
    )
    joined = " ".join(cmd)
    assert "easy-search" in cmd
    assert "--tmscore-threshold" in joined
    assert "--lddt-threshold" in joined
    assert "--threads" in joined and "4" in cmd
    assert "--format-output" in joined
    assert DEFAULT_FORMAT_OUTPUT in joined
