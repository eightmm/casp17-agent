"""Research-informed pocket prior.

Grounds the catalytic/functional residues named in the phase-1 research briefing
(``runs/<t>/research/research.json``) onto the folded model, producing pocket
centres the docking stage can dock. This is how research knowledge — which
residue is catalytic, information geometry-only pocket detection lacks — actually
influences the prediction rather than staying advisory.

Deterministic (gemmi residue lookup, no LLM, no network) and fail-open: any
missing file, absent hint, or unparseable residue yields no candidates and never
breaks the pipeline. Candidates are grounded on the SAME ``staged/model_*.cif``
files the cofolding pocket source uses, so they share a coordinate frame.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from casp17.dock.pocket import PocketCandidate
from casp17.io.target import Target

# Preferred functional atom per residue (falls back to CA). Nucleophiles/charge-
# relay atoms first so the pocket centre sits on the chemically relevant point.
_FUNCTIONAL_ATOM: dict[str, str] = {
    "SER": "OG", "THR": "OG1", "TYR": "OH", "CYS": "SG",
    "LYS": "NZ", "HIS": "NE2", "ASP": "OD1", "GLU": "OE1",
    "ASN": "ND2", "GLN": "NE2", "ARG": "NH1", "TRP": "NE1",
}
_RES_RE = re.compile(r"^\s*([A-Za-z]{0,3})\s*(\d+)")
_THREE = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN",
    "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE", "L": "LEU", "K": "LYS",
    "M": "MET", "F": "PHE", "P": "PRO", "S": "SER", "T": "THR", "W": "TRP",
    "Y": "TYR", "V": "VAL",
}
_THREE_SET = set(_THREE.values())


def _parse_residue(token: str) -> tuple[str | None, int] | None:
    """Parse "Ser157" / "S157" / "157" → (three-letter-name or None, resnum)."""
    m = _RES_RE.match(token)
    if not m:
        return None
    name_raw, num = m.group(1), int(m.group(2))
    up = name_raw.upper()
    if not up:
        return None, num
    if len(up) == 3 and up in _THREE_SET:
        return up, num
    if len(up) == 1 and up in _THREE:
        return _THREE[up], num
    if up[:3] in _THREE_SET:
        return up[:3], num
    return None, num


def _catalytic_residues(research_json: Path) -> list[tuple[str | None, int]]:
    """Read catalytic residue tokens (target numbering) from research.json."""
    try:
        data = json.loads(research_json.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    protein = data.get("protein") if isinstance(data, dict) else None
    tokens = protein.get("catalytic_residues_target_numbering") if isinstance(protein, dict) else None
    if not isinstance(tokens, list):
        return []
    out: list[tuple[str | None, int]] = []
    for t in tokens:
        parsed = _parse_residue(str(t))
        if parsed is not None:
            out.append(parsed)
    return out


def research_pocket_candidates(
    run_dir: Path,
    target: Target,
    *,
    reference_receptor: Path | None = None,
) -> list[PocketCandidate]:
    """Ground research catalytic residues on the folded model → pocket centres.

    ``reference_receptor`` pins the coordinate frame (ADR-0002): pass the Lane C
    docking receptor so the research pocket is in the frame docking uses. When
    omitted, falls back to a deterministic first-model guess.

    Returns an empty list (never raises) when there is no research briefing, no
    catalytic residues, or no protein chain — leaving the pipeline unchanged.
    """
    if not any(ch.molecule_type == "protein" for ch in target.chains):
        return []
    research_json = run_dir / "research" / "research.json"
    if not research_json.is_file():
        return []
    residues = _catalytic_residues(research_json)
    if not residues:
        return []

    try:
        import gemmi
    except ImportError:
        return []

    # Every ``staged/model_*.cif`` is in its OWN coordinate frame, so grounding
    # across models and clustering would average to a meaningless point. Ground on
    # a SINGLE reference structure — the Lane C docking receptor when supplied
    # (ADR-0002) — so the research pocket is in the frame docking actually uses.
    ref = reference_receptor if reference_receptor is not None else _reference_cif(run_dir)
    if ref is None or not Path(ref).is_file():
        return []
    try:
        st = gemmi.read_structure(str(ref))
    except Exception:
        return []
    if not len(st):
        return []
    ref_label = Path(ref).stem

    out: list[PocketCandidate] = []
    model = st[0]
    for chain in model:
        for want_name, resnum in residues:
            res = next((r for r in chain if r.seqid.num == resnum), None)
            if res is None:
                continue
            if want_name is not None and res.name != want_name:
                continue  # numbering collided with a different residue
            atom_name = _FUNCTIONAL_ATOM.get(res.name, "CA")
            atom = res.find_atom(atom_name, "*") or res.find_atom("CA", "*")
            if atom is None:
                continue
            out.append(
                PocketCandidate(
                    source="research",
                    center=(atom.pos.x, atom.pos.y, atom.pos.z),
                    confidence=0.9,
                    label=f"research:{res.name}{resnum}:{ref_label}",
                )
            )
    return out


def _reference_cif(run_dir: Path) -> Path | None:
    """The single folded model to ground on (lowest-index model of first variant).

    Deterministic so re-runs are reproducible; matches the cofold source's habit
    of taking staged ``model_*.cif`` files, but commits to ONE frame.
    """
    fold_dir = run_dir / "fold"
    if not fold_dir.is_dir():
        return None
    for variant_dir in sorted(fold_dir.iterdir()):
        staged = variant_dir / "staged"
        if not staged.is_dir():
            continue
        cifs = sorted(
            staged.glob("model_*.cif"),
            key=lambda p: int(p.stem.rsplit("_", 1)[1]) if p.stem.rsplit("_", 1)[1].isdigit() else 0,
        )
        if cifs:
            return cifs[0]
    return None
