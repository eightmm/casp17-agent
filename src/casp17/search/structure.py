"""axis-F: Foldseek structure search.

Mirrors :mod:`casp17.search.sequence` but for structure-vs-structure search.
The query is a PDB / mmCIF file (typically Lane A's predicted receptor); the
target DB is the holo PDB index built with ``scripts/build_structure_db.py``.

Output columns are TM-score, lDDT, alignment coverage. The DB headers follow
the same ``<PDB>_<CHAIN>`` convention as the MMseqs2 DB so the downstream
merge step can dedupe across axes by ``(pdb_id, chain_id)``.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from casp17.runtime.env import ToolNotFoundError, find_bin

DEFAULT_FORMAT_OUTPUT = "query,target,evalue,bits,alnlen,qlen,tlen,alntmscore,lddt"
DEFAULT_FORMAT_COLUMNS: tuple[str, ...] = tuple(DEFAULT_FORMAT_OUTPUT.split(","))


@dataclass(frozen=True)
class StructureHit:
    """One axis-F hit, parsed from Foldseek's tabular output."""

    pdb_id: str
    chain_id: str
    target_raw: str
    aln_tm_score: float  # alntmscore in [0, 1]
    lddt: float  # alignment lDDT in [0, 1]
    e_value: float
    bits: float
    aln_len: int
    q_len: int
    t_len: int

    @property
    def coverage(self) -> float:
        return self.aln_len / max(self.q_len, 1)

    def to_record(self) -> dict[str, object]:
        out = asdict(self)
        out["axes_passed"] = ["F"]
        return out


@dataclass(frozen=True)
class FoldseekConfig:
    """Knobs the wrapper passes through to ``foldseek easy-search``."""

    e_value: float = 1.0e-2
    max_seqs: int = 200
    sensitivity: float = 9.5  # foldseek default is 9.5; lower for speed
    tm_score_threshold: float = 0.0  # post-filter; 0 disables
    lddt_threshold: float = 0.0
    extra_args: tuple[str, ...] = ()


def parse_foldseek_tab(
    text: str, columns: Sequence[str] = DEFAULT_FORMAT_COLUMNS
) -> list[StructureHit]:
    """Parse Foldseek's tabular output (``--format-mode 0``) into hits."""
    out: list[StructureHit] = []
    col_idx = {name: i for i, name in enumerate(columns)}
    required = ("target", "evalue", "bits", "alnlen", "qlen", "tlen", "alntmscore", "lddt")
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
                f"foldseek tab row has {len(cols)} columns, expected {len(columns)}: {line!r}"
            )
        target = cols[col_idx["target"]]
        pdb_id, chain_id = _split_target_id(target)
        try:
            out.append(
                StructureHit(
                    pdb_id=pdb_id,
                    chain_id=chain_id,
                    target_raw=target,
                    aln_tm_score=float(cols[col_idx["alntmscore"]]),
                    lddt=float(cols[col_idx["lddt"]]),
                    e_value=float(cols[col_idx["evalue"]]),
                    bits=float(cols[col_idx["bits"]]),
                    aln_len=int(cols[col_idx["alnlen"]]),
                    q_len=int(cols[col_idx["qlen"]]),
                    t_len=int(cols[col_idx["tlen"]]),
                )
            )
        except (ValueError, KeyError) as exc:
            raise ValueError(f"could not parse foldseek tab row {line!r}: {exc}") from exc
    return out


def _split_target_id(target: str) -> tuple[str, str]:
    """Split Foldseek target id, tolerant of ``<pdb>.cif.gz_<chain>`` and bare forms.

    ``foldseek createdb`` derived from mmCIF files uses
    ``<basename>_<chain>`` headers where ``<basename>`` includes the file
    extension. We strip ``.cif`` / ``.cif.gz`` here and uppercase the PDB id.
    """
    if "_" not in target:
        return target.upper(), ""
    base, chain_id = target.rsplit("_", 1)
    for suffix in (".cif.gz", ".cif", ".pdb.gz", ".pdb"):
        if base.lower().endswith(suffix):
            base = base[: -len(suffix)]
            break
    return base.upper(), chain_id


def dedupe_by_chain(hits: Iterable[StructureHit]) -> list[StructureHit]:
    """Keep the highest-TM hit per ``(pdb_id, chain_id)``."""
    best: dict[tuple[str, str], StructureHit] = {}
    for h in hits:
        key = (h.pdb_id, h.chain_id)
        prev = best.get(key)
        if prev is None or (h.aln_tm_score, h.lddt, -h.e_value) > (
            prev.aln_tm_score,
            prev.lddt,
            -prev.e_value,
        ):
            best[key] = h
    return sorted(
        best.values(),
        key=lambda h: (-h.aln_tm_score, -h.lddt, h.e_value, h.pdb_id, h.chain_id),
    )


def build_easy_search_cmd(
    binary: Path,
    *,
    query: Path,
    target_db: Path,
    output_tsv: Path,
    tmp_dir: Path,
    config: FoldseekConfig,
    threads: int | None = None,
    format_output: str = DEFAULT_FORMAT_OUTPUT,
) -> list[str]:
    """Compose ``foldseek easy-search`` argv. Pure function — no side effects."""
    cmd: list[str] = [
        str(binary),
        "easy-search",
        str(query),
        str(target_db),
        str(output_tsv),
        str(tmp_dir),
        "-e",
        f"{config.e_value:g}",
        "--max-seqs",
        str(config.max_seqs),
        "-s",
        f"{config.sensitivity:g}",
        "--format-mode",
        "0",
        "--format-output",
        format_output,
    ]
    if config.tm_score_threshold > 0:
        cmd += ["--tmscore-threshold", f"{config.tm_score_threshold:g}"]
    if config.lddt_threshold > 0:
        cmd += ["--lddt-threshold", f"{config.lddt_threshold:g}"]
    if threads is not None:
        cmd += ["--threads", str(threads)]
    cmd += list(config.extra_args)
    return cmd


def search_structure(
    query_path: Path,
    target_db: Path,
    *,
    config: FoldseekConfig = FoldseekConfig(),
    threads: int | None = None,
    work_root: Path | None = None,
    output_tsv: Path | None = None,
    keep_work_dir: bool = False,
) -> list[StructureHit]:
    """Run ``foldseek easy-search`` against ``target_db``; return parsed hits.

    ``query_path`` is any structure file Foldseek understands (PDB or mmCIF, gz
    optional). ``target_db`` is the prefix used by ``createdb`` (no extension).
    """
    bin_path = find_bin("foldseek").path

    if not query_path.is_file():
        raise FileNotFoundError(f"query structure missing: {query_path}")

    work_root = (work_root or Path(tempfile.mkdtemp(prefix="casp17-foldseek-"))).resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = work_root / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    chosen_tsv = (output_tsv or (work_root / "hits.tsv")).resolve()

    try:
        cmd = build_easy_search_cmd(
            bin_path,
            query=query_path,
            target_db=target_db,
            output_tsv=chosen_tsv,
            tmp_dir=tmp_dir,
            config=config,
            threads=threads,
        )
        _run(cmd)
        text = chosen_tsv.read_text(encoding="utf-8")
        hits = dedupe_by_chain(parse_foldseek_tab(text))
    finally:
        if not keep_work_dir and output_tsv is None:
            shutil.rmtree(work_root, ignore_errors=True)
    return hits


def _run(cmd: Sequence[str]) -> None:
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
    "FoldseekConfig",
    "StructureHit",
    "ToolNotFoundError",
    "build_easy_search_cmd",
    "dedupe_by_chain",
    "parse_foldseek_tab",
    "search_structure",
]
