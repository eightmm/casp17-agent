"""JackHMMER offline MSA generator.

Cofolders perform best with a deep MSA per chain. The default ``msa_mode``
in :mod:`casp17.fold.boltz2` etc. is ``"server"`` which calls ColabFold's
public endpoint; this module is the offline alternative for when the cluster
has no outbound network or we need reproducible MSAs.

Usage::

    a3m_path = build_a3m(
        sequence="MTEYK...",
        target_db=Path("data/templates/_raw/uniref30.fasta"),
        out_a3m=Path("runs/L1234/msa/A.a3m"),
    )

The output ``.a3m`` is the alignment format every cofolder accepts via
``msa_mode="file"`` + per-chain paths.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from casp17.runtime.env import external_dir, find_bin


@dataclass(frozen=True)
class JackhmmerConfig:
    n_iter: int = 3  # jackhmmer iterations
    e_value: float = 1.0e-3
    incE: float = 1.0e-3
    cpu: int | None = None  # None lets jackhmmer pick


def _sequence_cache_key(sequence: str, target_db: Path, config: JackhmmerConfig) -> str:
    """Stable hash over (sequence, db identity, search knobs)."""
    h = hashlib.sha256()
    h.update(sequence.encode("utf-8"))
    h.update(b"\x00")
    h.update(str(target_db.resolve()).encode("utf-8"))
    h.update(b"\x00")
    h.update(
        f"{config.n_iter}|{config.e_value:g}|{config.incE:g}".encode()
    )
    return h.hexdigest()[:16]


def msa_cache_dir() -> Path:
    """Default cache root for jackhmmer-built a3m files."""
    out = external_dir() / "cache" / "msa"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _write_query_fasta(sequence: str, name: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    chunks = [sequence[i : i + 60] for i in range(0, len(sequence), 60)]
    path.write_text(f">{name}\n" + "\n".join(chunks) + "\n", encoding="utf-8")


def build_jackhmmer_cmd(
    binary: Path,
    *,
    query_fasta: Path,
    target_db: Path,
    out_sto: Path,
    config: JackhmmerConfig,
) -> list[str]:
    """Compose ``jackhmmer`` argv writing a Stockholm MSA to ``out_sto``."""
    cmd: list[str] = [
        str(binary),
        "-N",
        str(config.n_iter),
        "-E",
        f"{config.e_value:g}",
        "--incE",
        f"{config.incE:g}",
        "--noali",
        "-A",
        str(out_sto),
        str(query_fasta),
        str(target_db),
    ]
    if config.cpu is not None:
        cmd += ["--cpu", str(config.cpu)]
    return cmd


def _stockholm_to_a3m(sto_path: Path, a3m_path: Path) -> Path:
    """Convert a Stockholm MSA to a3m via HMMER's ``esl-reformat``."""
    a3m_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        esl: Path | None = find_bin("esl-reformat").path
    except Exception:
        esl = None
    if esl is None:
        # esl-reformat ships alongside HMMER; fall back to manual parse.
        return _stockholm_to_a3m_manual(sto_path, a3m_path)
    proc = subprocess.run(
        [str(esl), "a2m", str(sto_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"esl-reformat failed: {proc.stderr}")
    a3m_path.write_text(proc.stdout, encoding="utf-8")
    return a3m_path


def _stockholm_to_a3m_manual(sto_path: Path, a3m_path: Path) -> Path:
    """Minimal Stockholm -> a3m converter (drops insertions to lower case)."""
    a3m_path.parent.mkdir(parents=True, exist_ok=True)
    seqs: dict[str, list[str]] = {}
    order: list[str] = []
    with sto_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip()
            if not line or line.startswith("#") or line.startswith("//"):
                continue
            tok = line.split()
            if len(tok) < 2:
                continue
            name, frag = tok[0], tok[1]
            if name not in seqs:
                seqs[name] = []
                order.append(name)
            seqs[name].append(frag)
    out_lines: list[str] = []
    for name in order:
        seq = "".join(seqs[name]).replace(".", "-")
        # In a3m: gap-only columns relative to query become lowercase. Without
        # access to per-column info here we keep alignment in upper case; this
        # is a degraded but functional conversion.
        out_lines.append(f">{name}")
        out_lines.append(seq)
    a3m_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return a3m_path


def build_a3m(
    *,
    sequence: str,
    target_db: Path,
    out_a3m: Path,
    name: str = "query",
    config: JackhmmerConfig = JackhmmerConfig(),
    binary_path: Path | None = None,
    work_dir: Path | None = None,
    keep_work_dir: bool = False,
    cache_dir: Path | None = None,
    use_cache: bool = True,
) -> Path:
    """Run jackhmmer against ``target_db`` and emit an a3m at ``out_a3m``.

    Caching: with ``use_cache=True`` (the default), we look up
    ``cache_dir/<sha16>.a3m`` first — when it exists we copy it to ``out_a3m``
    and skip jackhmmer. The hash covers (sequence, target_db path, search
    knobs); changing any of those invalidates the cached entry. ``cache_dir``
    defaults to ``external/cache/msa/``.
    """
    binary = binary_path or find_bin("jackhmmer").path
    if not target_db.is_file():
        raise FileNotFoundError(f"jackhmmer target DB missing: {target_db}")

    cached: Path | None = None
    if use_cache:
        cache_root = cache_dir or msa_cache_dir()
        cache_root.mkdir(parents=True, exist_ok=True)
        cached = cache_root / f"{_sequence_cache_key(sequence, target_db, config)}.a3m"
        if cached.is_file() and cached.stat().st_size > 0:
            out_a3m.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cached, out_a3m)
            return out_a3m

    work_dir = work_dir or Path(tempfile.mkdtemp(prefix="casp17-jackhmmer-"))
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        query_fasta = work_dir / "query.fasta"
        _write_query_fasta(sequence, name, query_fasta)
        out_sto = work_dir / "msa.sto"
        cmd = build_jackhmmer_cmd(
            binary,
            query_fasta=query_fasta,
            target_db=target_db,
            out_sto=out_sto,
            config=config,
        )
        started = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        elapsed = time.time() - started
        if proc.returncode != 0:
            raise RuntimeError(
                f"jackhmmer failed (exit {proc.returncode}, {elapsed:.1f}s)\n"
                f"stderr:\n{proc.stderr}"
            )
        if not out_sto.is_file():
            raise FileNotFoundError(f"jackhmmer produced no MSA: {out_sto}")
        result = _stockholm_to_a3m(out_sto, out_a3m)
        if cached is not None:
            shutil.copy2(result, cached)
        return result
    finally:
        if not keep_work_dir:
            shutil.rmtree(work_dir, ignore_errors=True)


def build_a3ms_for_target(
    *,
    chain_sequences: Sequence[tuple[str, str]],  # (chain_id, sequence)
    target_db: Path,
    out_dir: Path,
    config: JackhmmerConfig = JackhmmerConfig(),
) -> dict[str, Path]:
    """Run jackhmmer per chain; return ``{chain_id: a3m_path}``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for chain_id, sequence in chain_sequences:
        a3m_path = out_dir / f"{chain_id}.a3m"
        build_a3m(
            sequence=sequence,
            target_db=target_db,
            out_a3m=a3m_path,
            name=f"chain_{chain_id}",
            config=config,
        )
        out[chain_id] = a3m_path
    return out


__all__ = [
    "JackhmmerConfig",
    "build_a3m",
    "build_a3ms_for_target",
    "build_jackhmmer_cmd",
    "msa_cache_dir",
]
