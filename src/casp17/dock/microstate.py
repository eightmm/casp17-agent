"""Ligand microstate enumeration + receptor protonation hooks.

Codex review identified microstate handling as the biggest non-model gap in the
pipeline: Vina/GNINA score the SMILES we feed them, so a wrong protomer or
tautomer at pH 7.4 can sink an otherwise good docking. Top CASP labs enumerate
several plausible chemical states per ligand and keep the best Vina pose
across them.

This module:

- :func:`enumerate_ligand_states` — emits up to ``max_states`` candidate SMILES
  per input. Always includes the original. Optional Dimorphite-DL for pKa-aware
  protonation; RDKit's ``TautomerEnumerator`` for tautomers (RDKit is a hard
  dependency so tautomers always work).
- :func:`run_propka` — best-effort wrapper around ``propka3`` to surface
  shifted pKas in the predicted receptor. We do **not** rewrite the PDB here —
  re-protonation requires PDB2PQR, which is a separate (heavier) integration.

Both functions degrade gracefully when the optional library is missing so the
pipeline keeps running on master where only RDKit is guaranteed.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from rdkit import Chem


@dataclass(frozen=True)
class LigandMicrostate:
    """One enumerated ligand state."""

    smiles: str
    label: str  # e.g. "original" / "protomer_1" / "tautomer_2"
    source: str  # "original" | "dimorphite" | "tautomer"


def enumerate_ligand_states(
    smiles: str,
    *,
    ph: float = 7.4,
    ph_window: float = 1.0,
    max_states: int = 4,
    max_tautomers: int = 3,
) -> list[LigandMicrostate]:
    """Return up to ``max_states`` plausible chemical states for ``smiles``.

    The original SMILES is always position 0. Additional states come from
    Dimorphite-DL (protonation/deprotonation around pH 7.4) and RDKit's
    ``TautomerEnumerator`` (tautomer space). Duplicates against canonical
    SMILES are removed.
    """
    canonical = _canonical_smiles(smiles)
    if canonical is None:
        return [LigandMicrostate(smiles, "original", "original")]

    seen: set[str] = {canonical}
    out: list[LigandMicrostate] = [LigandMicrostate(canonical, "original", "original")]

    # Dimorphite-DL (optional): pKa-aware protomers around the target pH.
    try:
        protomers = _dimorphite_protomers(
            canonical, ph=ph, ph_window=ph_window, max_states=max_states
        )
    except Exception:
        # Library bug or weird input — keep going with what we have.
        protomers = []
    for i, cs in enumerate(protomers):
        if cs in seen:
            continue
        seen.add(cs)
        out.append(LigandMicrostate(cs, f"protomer_{i + 1}", "dimorphite"))
        if len(out) >= max_states:
            return out

    # RDKit tautomer enumeration (always available).
    try:
        from rdkit.Chem.MolStandardize.rdMolStandardize import (
            TautomerEnumerator,
        )
    except ImportError:
        return out
    mol = Chem.MolFromSmiles(canonical)
    if mol is None:
        return out
    try:
        enumerator = TautomerEnumerator()
        tautomers = enumerator.Enumerate(mol)
    except Exception:
        return out
    n_added = 0
    for taut in tautomers:
        if n_added >= max_tautomers:
            break
        taut_smi = _canonical_smiles(Chem.MolToSmiles(taut))
        if taut_smi is None or taut_smi in seen:
            continue
        seen.add(taut_smi)
        out.append(LigandMicrostate(taut_smi, f"tautomer_{n_added + 1}", "tautomer"))
        n_added += 1
        if len(out) >= max_states:
            break
    return out


def _canonical_smiles(smi: str) -> str | None:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def _dimorphite_protomers(
    smiles: str,
    *,
    ph: float,
    ph_window: float,
    max_states: int,
) -> list[str]:
    """Return a list of canonical protomer SMILES from Dimorphite-DL.

    Returns ``[]`` when the library is not installed.
    """
    try:
        import dimorphite_dl
    except ImportError:
        return []
    dl = dimorphite_dl.DimorphiteDL(
        min_ph=ph - ph_window / 2,
        max_ph=ph + ph_window / 2,
        max_variants=max_states,
        pka_precision=1.0,
    )
    out: list[str] = []
    for smi in dl.run(smiles):
        cs = _canonical_smiles(smi)
        if cs is not None:
            out.append(cs)
    return out


# ---------------------------------------------------------------------------
# PROPKA (receptor pKa report — read-only).
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PropkaResidueShift:
    """One titratable residue whose pKa deviates from its standard value."""

    chain: str
    resi: int
    resname: str
    pka: float
    standard_pka: float
    shift: float


@dataclass(frozen=True)
class PropkaReport:
    pdb_in: Path
    pka_path: Path
    shifted_residues: tuple[PropkaResidueShift, ...]
    raw_pka_text: str


_STANDARD_PKA: dict[str, float] = {
    "ASP": 3.8,
    "GLU": 4.5,
    "HIS": 6.5,
    "CYS": 9.0,
    "TYR": 10.0,
    "LYS": 10.5,
    "ARG": 12.5,
    "N+": 8.0,  # N-terminus
    "C-": 3.2,  # C-terminus
}


def run_propka(
    pdb_in: Path,
    *,
    out_dir: Path | None = None,
    pka_shift_threshold: float = 1.5,
) -> PropkaReport | None:
    """Run ``propka3`` and report titratable residues with shifted pKa.

    Returns ``None`` when the ``propka3`` binary is missing — the caller can
    treat absence as a soft warning rather than a hard failure. Use the
    install script ``scripts/install/propka.sh`` to provision it inside the
    repo's external venv.
    """
    binary = shutil.which("propka3")
    if binary is None:
        return None
    out_dir = out_dir or pdb_in.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    proc = subprocess.run(
        [binary, str(pdb_in)],
        cwd=str(out_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    pka_path = out_dir / (pdb_in.stem + ".pka")
    if not pka_path.is_file():
        return None
    raw = pka_path.read_text(encoding="utf-8")
    shifted = tuple(_parse_pka(raw, threshold=pka_shift_threshold))
    return PropkaReport(
        pdb_in=pdb_in,
        pka_path=pka_path,
        shifted_residues=shifted,
        raw_pka_text=raw,
    )


def _parse_pka(text: str, *, threshold: float) -> list[PropkaResidueShift]:
    """Parse the SUMMARY block of a .pka file into shifted-residue records."""
    in_summary = False
    out: list[PropkaResidueShift] = []
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("SUMMARY OF THIS PREDICTION"):
            in_summary = True
            continue
        if not in_summary:
            continue
        if not line or line.startswith("---") or line.startswith("Free energy"):
            continue
        parts = line.split()
        # Expected: <RESN> <RESI> <CHAIN> <pKa> <std> ... (may have extra cols)
        if len(parts) < 5:
            continue
        resname = parts[0].upper()
        try:
            resi = int(parts[1])
        except ValueError:
            continue
        chain = parts[2]
        try:
            pka = float(parts[3])
        except ValueError:
            continue
        std = _STANDARD_PKA.get(resname)
        if std is None:
            continue
        shift = pka - std
        if abs(shift) < threshold:
            continue
        out.append(
            PropkaResidueShift(
                chain=chain, resi=resi, resname=resname, pka=pka, standard_pka=std, shift=shift
            )
        )
    return out


__all__ = [
    "LigandMicrostate",
    "PropkaReport",
    "PropkaResidueShift",
    "enumerate_ligand_states",
    "run_propka",
]
