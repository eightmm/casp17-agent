"""LG submission diff helper.

Pipeline iterations land successive LG files; reviewers and we ourselves want
a quick "what changed" between two attempts without firing up a docking
viewer. This module re-parses two LG bodies, pairs their MODELs by index,
and reports per-MODEL heavy-atom RMSD plus LSCORE / AFFNTY deltas.

Output is a small set of structured rows the CLI renders as a Markdown
table; the script returns a non-zero exit code only when one of the inputs
fails to parse, never on numerical differences (the whole point is to
*surface* the differences).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

from rdkit import Chem

_LIGAND_RE = re.compile(r"^LIGAND\s+(?P<idx>\d+)\s+(?P<name>\S+)\s*$")
_LSCORE_RE = re.compile(r"^LSCORE\s+(?P<value>-?\d+(?:\.\d+)?)\s*$")
_AFFNTY_RE = re.compile(
    r"^AFFNTY\s+(?P<value>-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s+(?P<unit>aa|ra|lr)\s*$"
)


@dataclass(frozen=True)
class ModelEntry:
    """One LG MODEL block flattened into the fields we diff on."""

    model: int
    ligand_index: int
    ligand_name: str
    lscore: float | None
    affnty_value: float | None
    affnty_unit: str | None
    mol: Chem.Mol | None  # primary ligand mol; None when parse fails


@dataclass(frozen=True)
class DiffRow:
    model: int
    ligand_index: int
    ligand_name: str
    a_lscore: float | None
    b_lscore: float | None
    a_kd: float | None
    b_kd: float | None
    rmsd_a: float | None  # heavy-atom RMSD between A and B mol (no superposition)


def _extract_models(lg_text: str) -> list[ModelEntry]:
    """Walk an LG body and produce one row per (MODEL, primary LIGAND) pair.

    Only the *first* LIGAND block in each MODEL is considered — that's the
    primary ligand by CASP convention; co-ligands are written but typically
    share the receptor pose so a single primary RMSD is the most informative
    signal. AFFNTY appears after the mol block, so we buffer per-model state
    and emit on the trailing ``END`` marker.
    """
    out: list[ModelEntry] = []
    current_model = 0
    primary_idx: int | None = None
    primary_name = ""
    primary_lscore: float | None = None
    primary_mol: Chem.Mol | None = None
    primary_captured = False
    in_mol = False
    waiting_for_block = False
    buf = StringIO()
    affnty: tuple[float, str] | None = None
    skip_prefixes = ("LIGAND", "LSCORE", "AFFNTY", "REMARK", "PARENT")

    def emit() -> None:
        nonlocal primary_idx, primary_name, primary_lscore, primary_mol, affnty
        if primary_idx is not None:
            out.append(
                ModelEntry(
                    model=current_model,
                    ligand_index=primary_idx,
                    ligand_name=primary_name,
                    lscore=primary_lscore,
                    affnty_value=affnty[0] if affnty else None,
                    affnty_unit=affnty[1] if affnty else None,
                    mol=primary_mol,
                )
            )

    for raw in lg_text.splitlines():
        m = re.match(r"^MODEL\s+(\d+)\s*$", raw)
        if m:
            # Flush previous model (if any) before resetting.
            emit()
            current_model = int(m.group(1))
            primary_idx = None
            primary_name = ""
            primary_lscore = None
            primary_mol = None
            primary_captured = False
            in_mol = False
            waiting_for_block = False
            affnty = None
            continue

        m = _LIGAND_RE.match(raw)
        if m and not primary_captured:
            primary_idx = int(m.group("idx"))
            primary_name = m.group("name")
            waiting_for_block = True
            in_mol = False
            buf = StringIO()
            continue

        m = _LSCORE_RE.match(raw)
        if m and primary_idx is not None and not primary_captured:
            primary_lscore = float(m.group("value"))
            continue

        m = _AFFNTY_RE.match(raw)
        if m:
            affnty = (float(m.group("value")), m.group("unit"))
            continue

        if raw.startswith("END") and not raw.startswith("ENDMDL"):
            in_mol = False
            waiting_for_block = False
            emit()
            primary_idx = None  # already emitted; avoid double-emit on EOF
            continue

        if waiting_for_block:
            if any(raw.startswith(p) for p in skip_prefixes):
                continue
            in_mol = True
            waiting_for_block = False
        if in_mol:
            buf.write(raw + "\n")
            if raw.strip() == "M  END":
                primary_mol = Chem.MolFromMolBlock(buf.getvalue(), removeHs=False)
                primary_captured = True
                in_mol = False
    # File may end with the last END already consumed above; emit() above is idempotent on None.
    if primary_idx is not None:
        emit()
    return out


def _heavy_atom_rmsd(a: Chem.Mol, b: Chem.Mol) -> float:
    """Heavy-atom RMSD without superposition (LG poses share the receptor frame)."""
    a_idx = [at.GetIdx() for at in a.GetAtoms() if at.GetAtomicNum() != 1]  # type: ignore[no-untyped-call]
    b_idx = [at.GetIdx() for at in b.GetAtoms() if at.GetAtomicNum() != 1]  # type: ignore[no-untyped-call]
    n = min(len(a_idx), len(b_idx))
    if n == 0:
        return float("inf")
    a_conf, b_conf = a.GetConformer(0), b.GetConformer(0)
    sq = 0.0
    for i in range(n):
        ap = a_conf.GetAtomPosition(a_idx[i])
        bp = b_conf.GetAtomPosition(b_idx[i])
        sq += (ap.x - bp.x) ** 2 + (ap.y - bp.y) ** 2 + (ap.z - bp.z) ** 2
    return float((sq / n) ** 0.5)


def diff_lg_files(a_path: Path, b_path: Path) -> list[DiffRow]:
    """Parse both LGs and return one row per matched MODEL.

    Models present in only one side appear with the missing-side fields as
    ``None`` and ``rmsd_a=None``. Models matched by ``(model, ligand_index)``.
    """
    a_models = _extract_models(a_path.read_text(encoding="utf-8"))
    b_models = _extract_models(b_path.read_text(encoding="utf-8"))
    a_by_key = {(e.model, e.ligand_index): e for e in a_models}
    b_by_key = {(e.model, e.ligand_index): e for e in b_models}
    keys = sorted(set(a_by_key) | set(b_by_key))
    rows: list[DiffRow] = []
    for key in keys:
        a = a_by_key.get(key)
        b = b_by_key.get(key)
        rmsd: float | None = None
        if a is not None and b is not None and a.mol is not None and b.mol is not None:
            rmsd = _heavy_atom_rmsd(a.mol, b.mol)
        ligand_name = ""
        if a is not None:
            ligand_name = a.ligand_name
        elif b is not None:
            ligand_name = b.ligand_name
        rows.append(
            DiffRow(
                model=key[0],
                ligand_index=key[1],
                ligand_name=ligand_name,
                a_lscore=a.lscore if a else None,
                b_lscore=b.lscore if b else None,
                a_kd=a.affnty_value if a else None,
                b_kd=b.affnty_value if b else None,
                rmsd_a=rmsd,
            )
        )
    return rows


def render_markdown(rows: list[DiffRow], *, a_label: str, b_label: str) -> str:
    """Format diff rows as a Markdown table for CLI output."""
    out = StringIO()
    out.write(
        f"| MODEL | ligand | LSCORE_{a_label} | LSCORE_{b_label} | "
        f"ΔLSCORE | Kd_{a_label} | Kd_{b_label} | RMSD(Å) |\n"
    )
    out.write("|---|---|---|---|---|---|---|---|\n")
    for r in rows:
        a_l = f"{r.a_lscore:.4f}" if r.a_lscore is not None else "—"
        b_l = f"{r.b_lscore:.4f}" if r.b_lscore is not None else "—"
        delta = (
            f"{r.b_lscore - r.a_lscore:+.4f}"
            if (r.a_lscore is not None and r.b_lscore is not None)
            else "—"
        )
        a_k = f"{r.a_kd:.3g}" if r.a_kd is not None else "—"
        b_k = f"{r.b_kd:.3g}" if r.b_kd is not None else "—"
        rmsd = f"{r.rmsd_a:.3f}" if r.rmsd_a is not None else "—"
        out.write(
            f"| {r.model} | {r.ligand_index}({r.ligand_name}) | {a_l} | {b_l} | "
            f"{delta} | {a_k} | {b_k} | {rmsd} |\n"
        )
    return out.getvalue()


__all__ = [
    "DiffRow",
    "ModelEntry",
    "diff_lg_files",
    "render_markdown",
]
