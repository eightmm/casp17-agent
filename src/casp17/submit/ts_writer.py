"""Serialize a CASP17 PFRMAT TS submission.

TS carries coordinates only — no LIGAND/LSCORE/MDL machinery — but solvent
targets such as R2386 ask for the predicted ions and waters inside the same file
as HETATM records, so the writer takes a rendered coordinate block per model and
is deliberately agnostic about what is in it.

Model numbering is the predictor's own ranking, 1 = most confident, and PARENT is
mandatory in TS: it declares the experimental structures a model was built from.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

MAX_TS_MODELS = 5


@dataclass(frozen=True)
class TsModel:
    """One TS MODEL: a coordinate block plus the templates behind it."""

    atom_records: str
    parents: tuple[str, ...] = ()
    remark: str | None = None


@dataclass(frozen=True)
class TsSubmission:
    target: str
    author_code: str
    method_lines: list[str]
    models: list[TsModel] = field(default_factory=list)
    max_models: int = MAX_TS_MODELS


def _normalize_block(text: str) -> str:
    """Keep ATOM/HETATM/TER, renumber serials continuously, close with TER."""
    kept: list[str] = []
    serial = 0
    for line in text.splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            serial += 1
            kept.append(f"{line[:6]}{serial:>5}{line[11:]}")
        elif line.startswith("TER"):
            kept.append("TER")
    if not kept:
        raise ValueError("coordinate block has no ATOM/HETATM records")
    if kept[-1] != "TER":
        kept.append("TER")
    return "\n".join(kept)


def serialize_ts(submission: TsSubmission) -> str:
    """Render the whole submission; raises on anything CASP would reject."""
    if not submission.method_lines:
        raise ValueError("TS submission needs at least one METHOD line")
    if not submission.models:
        raise ValueError("TS submission needs at least one MODEL")
    if len(submission.models) > submission.max_models:
        raise ValueError(
            f"{len(submission.models)} models exceeds the TS cap of {submission.max_models}"
        )

    out: list[str] = [
        "PFRMAT TS",
        f"TARGET {submission.target}",
        f"AUTHOR {submission.author_code}",
    ]
    out += [f"METHOD {line}" for line in submission.method_lines]
    for index, model in enumerate(submission.models, start=1):
        out.append(f"MODEL {index}")
        if model.remark:
            out += [f"REMARK {line}" for line in model.remark.splitlines()]
        out.append("PARENT " + (" ".join(model.parents) if model.parents else "N/A"))
        out.append(_normalize_block(model.atom_records))
        out.append("END")
    return "\n".join(out) + "\n"


def write_ts(submission: TsSubmission, out_path: Path) -> Path:
    """Serialize and write; returns the path written."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(serialize_ts(submission), encoding="utf-8")
    return out_path


__all__ = ["MAX_TS_MODELS", "TsModel", "TsSubmission", "serialize_ts", "write_ts"]
