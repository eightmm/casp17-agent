"""Ligand strain-energy gate.

Many high-scoring docked / cofolded poses sit in geometries that PoseBusters
declares "valid" but that carry tens of kcal/mol of internal strain — bond
angles cranked, eclipsed torsions, ring puckers off the energy basin. These
"energy-trap" poses inflate consensus and CNN scores at submission time.

We compute the MMFF94s energy of the bound conformation and compare against
the energy of the same molecule embedded with ETKDGv3 + MMFF-optimised. The
difference is a cheap proxy for internal strain that does not require the
receptor at all. Returned as a quality score in ``[0, 1]`` for the ranker
blend, and as raw ΔE for diagnostic output.

The idea matches the standard PoseBusters strain check, but we expose it as
its own dimension so the ranker can weight it independently rather than
reducing it to a hard pass/fail.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem


@dataclass(frozen=True)
class StrainResult:
    pose_id: str
    delta_e_kcal: float | None  # bound - relaxed (kcal/mol); None if MMFF setup failed
    bound_energy: float | None
    relaxed_energy: float | None
    quality: float  # in [0, 1]; high = relaxed-like, low = strained


def _mol_from_sdf(sdf_path: Path) -> Chem.Mol | None:
    if not sdf_path.is_file():
        return None
    try:
        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False)
    except OSError:
        return None
    return next((m for m in suppl if m is not None), None)


def _mmff_energy(mol: Chem.Mol) -> float | None:
    """Single-point MMFF94s energy on the existing 3D coordinates."""
    if mol.GetNumConformers() == 0:
        return None
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")  # type: ignore[attr-defined]
    if props is None:
        return None
    ff = AllChem.MMFFGetMoleculeForceField(mol, props)  # type: ignore[attr-defined]
    if ff is None:
        return None
    return float(ff.CalcEnergy())


def _relaxed_energy(template_mol: Chem.Mol, *, seed: int = 0xC457) -> float | None:
    """Generate an ETKDGv3 conformer of the same molecule and MMFF-relax it."""
    mol = Chem.Mol(template_mol)
    mol.RemoveAllConformers()
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()  # type: ignore[attr-defined]
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:  # type: ignore[attr-defined]
        return None
    if AllChem.MMFFOptimizeMolecule(mol, maxIters=500, mmffVariant="MMFF94s") < 0:  # type: ignore[attr-defined]
        return None
    return _mmff_energy(mol)


def _quality_from_delta(delta_e: float, *, scale_kcal: float = 10.0) -> float:
    """Map ΔE → ``exp(-clamp(ΔE, 0, ∞) / scale)`` so 0 kcal → 1.0, 30 kcal → ~0.05."""
    if delta_e <= 0:
        return 1.0
    return float(exp(-delta_e / scale_kcal))


def compute_strain(
    sdf_path: Path,
    *,
    pose_id: str | None = None,
    scale_kcal: float = 10.0,
    seed: int = 0xC457,
) -> StrainResult:
    """Compare the bound conformation against an MMFF-relaxed embedded conformer."""
    pose_id = pose_id or sdf_path.stem
    mol = _mol_from_sdf(sdf_path)
    if mol is None:
        return StrainResult(pose_id, None, None, None, 1.0)

    bound_with_h = Chem.AddHs(mol, addCoords=True)
    bound_e = _mmff_energy(bound_with_h)
    relaxed_e = _relaxed_energy(mol, seed=seed)
    if bound_e is None or relaxed_e is None:
        return StrainResult(pose_id, None, bound_e, relaxed_e, 1.0)

    delta = bound_e - relaxed_e
    return StrainResult(
        pose_id=pose_id,
        delta_e_kcal=delta,
        bound_energy=bound_e,
        relaxed_energy=relaxed_e,
        quality=_quality_from_delta(delta, scale_kcal=scale_kcal),
    )


__all__ = ["StrainResult", "compute_strain"]
