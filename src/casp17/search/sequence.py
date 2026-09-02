"""axis-S: MMseqs2 sequence search.

The wrapper is intentionally thin — it shells out to the binary at
``external/bin/mmseqs`` (resolved via :mod:`casp17.runtime.env`), parses the
BLAST tabular output, and returns dataclass hits. Argument assembly and result
parsing live as pure functions for unit-testability without the binary.

Target DB convention
--------------------
``scripts/build_sequence_db.py`` writes one entry per holo PDB chain with a
header of the form ``<PDB>_<CHAIN>`` (e.g. ``1ABC_A``). MMseqs2 preserves the
identifier as the ``target`` column, so :func:`parse_blast_tab` can split it
back into ``(pdb_id, chain_id)`` without an extra lookup.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from casp17.runtime.env import ToolNotFoundError, find_bin

DEFAULT_FORMAT_OUTPUT = "query,target,pident,evalue,alnlen,bits,qcov,tcov"
DEFAULT_FORMAT_COLUMNS: tuple[str, ...] = tuple(DEFAULT_FORMAT_OUTPUT.split(","))


@dataclass(frozen=True)
class SequenceHit:
    """One axis-S hit, parsed from MMseqs2 BLAST tab output."""

    pdb_id: str
    chain_id: str
    target_raw: str  # original "<PDB>_<CHAIN>" identifier from the DB header
    seq_id: float  # pident, fraction in [0, 1]
    e_value: float
    aln_len: int
    bits: float
    q_cov: float
    t_cov: float

    def to_record(self) -> dict[str, object]:
        out = asdict(self)
        out["axes_passed"] = ["S"]
        return out


@dataclass(frozen=True)
class MmseqsConfig:
    """Knobs the wrapper passes through to ``mmseqs search``."""

    e_value: float = 1.0e-3
    max_seqs: int = 200
    sensitivity: float = 7.5  # mmseqs default; bump to 8.5 in `quality` preset
    min_seq_id: float = 0.0  # let e_value gate; raise for tighter homology
    extra_search_args: tuple[str, ...] = ()


def parse_blast_tab(
    text: str, columns: Sequence[str] = DEFAULT_FORMAT_COLUMNS
) -> list[SequenceHit]:
    """Parse MMseqs2 BLAST-tabular output into :class:`SequenceHit` rows."""
    out: list[SequenceHit] = []
    col_idx = {name: i for i, name in enumerate(columns)}
    required = ("target", "pident", "evalue", "alnlen", "bits", "qcov", "tcov")
    for name in required:
        if name not in col_idx:
            raise ValueError(f"format-output missing required column: {name!r}")

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) != len(columns):
            raise ValueError(
                f"BLAST tab row has {len(cols)} columns, expected {len(columns)}: {line!r}"
            )
        target = cols[col_idx["target"]]
        pdb_id, chain_id = _split_target_id(target)
        try:
            # MMseqs2 reports pident as a percentage (0-100) by default; the
            # merge layer expects a fraction in [0, 1] just like Foldseek's
            # alntmscore / lDDT. Normalize once here so all axes are
            # commensurable.
            pident = float(cols[col_idx["pident"]])
            if pident > 1.0:
                pident /= 100.0
            qcov = float(cols[col_idx["qcov"]])
            tcov = float(cols[col_idx["tcov"]])
            if qcov > 1.0:
                qcov /= 100.0
            if tcov > 1.0:
                tcov /= 100.0
            out.append(
                SequenceHit(
                    pdb_id=pdb_id,
                    chain_id=chain_id,
                    target_raw=target,
                    seq_id=pident,
                    e_value=float(cols[col_idx["evalue"]]),
                    aln_len=int(cols[col_idx["alnlen"]]),
                    bits=float(cols[col_idx["bits"]]),
                    q_cov=qcov,
                    t_cov=tcov,
                )
            )
        except (ValueError, KeyError) as exc:
            raise ValueError(f"could not parse BLAST tab row {line!r}: {exc}") from exc
    return out


def _split_target_id(target: str) -> tuple[str, str]:
    """Split ``1ABC_A`` -> ``(\"1ABC\", \"A\")``.

    The DB build script enforces the format; this is a safety net for stray
    identifiers (e.g. uppercase normalisation).
    """
    if "_" not in target:
        raise ValueError(
            f"target id {target!r} lacks '_' separator. Build the MMseqs2 DB with "
            f"scripts/build_sequence_db.py to enforce <PDB>_<CHAIN> headers."
        )
    pdb_id, chain_id = target.rsplit("_", 1)
    return pdb_id.upper(), chain_id


def dedupe_by_chain(hits: Iterable[SequenceHit]) -> list[SequenceHit]:
    """Keep the best hit per ``(pdb_id, chain_id)`` (lowest e_value, then highest bits)."""
    best: dict[tuple[str, str], SequenceHit] = {}
    for h in hits:
        key = (h.pdb_id, h.chain_id)
        prev = best.get(key)
        if prev is None or (h.e_value, -h.bits) < (prev.e_value, -prev.bits):
            best[key] = h
    return sorted(
        best.values(),
        key=lambda h: (h.e_value, -h.bits, h.pdb_id, h.chain_id),
    )


def build_search_cmd(
    binary: Path,
    *,
    query_db: Path,
    target_db: Path,
    result_db: Path,
    work_dir: Path,
    config: MmseqsConfig,
    threads: int | None = None,
) -> list[str]:
    """Compose the ``mmseqs search`` argv. Pure function — no side effects."""
    cmd: list[str] = [
        str(binary),
        "search",
        str(query_db),
        str(target_db),
        str(result_db),
        str(work_dir),
        "-e",
        f"{config.e_value:g}",
        "--max-seqs",
        str(config.max_seqs),
        "-s",
        f"{config.sensitivity:g}",
        "--min-seq-id",
        f"{config.min_seq_id:g}",
    ]
    if threads is not None:
        cmd += ["--threads", str(threads)]
    cmd += list(config.extra_search_args)
    return cmd


def build_convertalis_cmd(
    binary: Path,
    *,
    query_db: Path,
    target_db: Path,
    result_db: Path,
    output_tsv: Path,
    format_output: str = DEFAULT_FORMAT_OUTPUT,
) -> list[str]:
    return [
        str(binary),
        "convertalis",
        str(query_db),
        str(target_db),
        str(result_db),
        str(output_tsv),
        "--format-mode",
        "0",
        "--format-output",
        format_output,
    ]


def build_createdb_cmd(binary: Path, fasta: Path, db: Path) -> list[str]:
    return [str(binary), "createdb", str(fasta), str(db)]


def search_sequence(
    query_fasta: Path,
    target_db: Path,
    *,
    config: MmseqsConfig = MmseqsConfig(),
    threads: int | None = None,
    work_root: Path | None = None,
    output_tsv: Path | None = None,
    keep_work_dir: bool = False,
) -> list[SequenceHit]:
    """Run ``mmseqs createdb -> search -> convertalis`` and return parsed hits.

    ``query_fasta`` may contain one or more receptor chains. ``target_db`` must
    point at a prebuilt MMseqs2 DB *without* the trailing extension (mmseqs
    handles the ``.idx`` / ``.dbtype`` suffixes itself).
    """
    bin_path = find_bin("mmseqs").path

    work_root = (work_root or Path(tempfile.mkdtemp(prefix="casp17-mmseqs-"))).resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    query_db = work_root / "queryDB"
    result_db = work_root / "resultDB"
    tmp_dir = work_root / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    chosen_tsv = (output_tsv or (work_root / "hits.m8")).resolve()

    try:
        _run(build_createdb_cmd(bin_path, query_fasta, query_db))
        _run(
            build_search_cmd(
                bin_path,
                query_db=query_db,
                target_db=target_db,
                result_db=result_db,
                work_dir=tmp_dir,
                config=config,
                threads=threads,
            )
        )
        _run(
            build_convertalis_cmd(
                bin_path,
                query_db=query_db,
                target_db=target_db,
                result_db=result_db,
                output_tsv=chosen_tsv,
            )
        )
        text = chosen_tsv.read_text(encoding="utf-8")
        hits = dedupe_by_chain(parse_blast_tab(text))
    finally:
        if not keep_work_dir and output_tsv is None:
            shutil.rmtree(work_root, ignore_errors=True)
    return hits


def _run(cmd: Sequence[str]) -> None:
    """Run a subprocess and raise with stderr included on failure."""
    proc = subprocess.run(list(cmd), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        joined = " ".join(cmd)
        raise RuntimeError(
            f"command failed (exit {proc.returncode}): {joined}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )


__all__ = [
    "DEFAULT_FORMAT_COLUMNS",
    "DEFAULT_FORMAT_OUTPUT",
    "MmseqsConfig",
    "SequenceHit",
    "ToolNotFoundError",
    "build_convertalis_cmd",
    "build_createdb_cmd",
    "build_search_cmd",
    "dedupe_by_chain",
    "parse_blast_tab",
    "search_sequence",
]
