"""Tests for the holo-FASTA normalizer used by the axis-S DB build."""

from __future__ import annotations

from pathlib import Path

from scripts.build_sequence_db import normalize_fasta

_FIXTURE = """\
>1abc_A description text
MKQLEDKVE
ELLSKNYHL
>2DEF:B chain B with colon separator
SEQHERE
NEXTLINE
>not_a_pdb_header
SHOULDDROPME
>3ghi_x lowercase chain
ASEQ
"""


def test_normalize_fasta_emits_strict_headers(tmp_path: Path) -> None:
    src = tmp_path / "in.fa"
    dst = tmp_path / "out.fa"
    src.write_text(_FIXTURE, encoding="utf-8")

    n = normalize_fasta(src, dst)
    assert n == 3
    body = dst.read_text(encoding="utf-8")
    assert ">1ABC_A\n" in body
    assert ">2DEF_B\n" in body
    assert ">3GHI_x\n" in body  # chain id is preserved verbatim, only PDB id uppercased
    assert ">not_a_pdb_header" not in body
    assert "SHOULDDROPME" not in body
