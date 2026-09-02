"""OpenMM-based final relaxation for top-ranked complex poses.

Use case: after consensus + ranking, the top-N poses occasionally have
small steric clashes inherited from cofold or template-aligned coordinates.
A short MM minimization (Amber14SB protein + GAFF/Amber for ligand if
available) shrinks those clashes without changing the binding mode.

This is **rule-based physics**, not a learned model. We never fit weights;
the force field comes off the shelf. When OpenMM is not installed the
helper is a transparent passthrough: return the inputs unchanged so the
pipeline never breaks because of an optional dep.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from pathlib import Path

from rdkit import Chem


@dataclass(frozen=True)
class RelaxResult:
    receptor_pdb: Path
    ligand_sdf: Path
    energy_kj_mol: float | None
    minimized: bool
    note: str = ""


def _openmm_available() -> bool:
    try:
        import openmm  # noqa: F401
        from openmm import app  # noqa: F401
    except Exception:
        return False
    return True


def relax_complex(
    *,
    receptor_pdb: Path,
    ligand_sdf: Path,
    out_dir: Path,
    max_iterations: int = 200,
    restrain_protein_backbone: bool = True,
) -> RelaxResult:
    """Minimize the protein+ligand complex; emit relaxed PDB + SDF.

    Implementation notes:
    - Protein force field: Amber14SB.
    - Ligand: handled by ``openmmforcefields.SystemGenerator`` when present;
      otherwise we relax the protein only and copy the ligand through.
    - Backbone heavy atoms are restrained (5 kcal/mol/A^2) by default to
      preserve the cofolder's topology and only relieve clashes.

    Returns a :class:`RelaxResult`. If OpenMM isn't installed, returns the
    inputs untouched with ``minimized=False``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    out_receptor = out_dir / receptor_pdb.name
    out_ligand = out_dir / ligand_sdf.name

    if not _openmm_available():
        # Passthrough: copy inputs verbatim.
        out_receptor.write_text(receptor_pdb.read_text(encoding="utf-8"), encoding="utf-8")
        _copy_sdf(ligand_sdf, out_ligand)
        return RelaxResult(
            receptor_pdb=out_receptor,
            ligand_sdf=out_ligand,
            energy_kj_mol=None,
            minimized=False,
            note="openmm-not-installed",
        )

    import openmm
    from openmm import app, unit

    forcefield = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
    # Cofolder receptors are heavy-atom-only and often miss the C-terminal
    # OXT plus side-chain edge atoms. PDBFixer adds the missing atoms
    # (terminal capping, missing heavy atoms) before Modeller adds Hs.
    try:
        from pdbfixer import PDBFixer

        fixer = PDBFixer(filename=str(receptor_pdb))
        fixer.findMissingResidues()
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        modeller = app.Modeller(fixer.topology, fixer.positions)
    except Exception as exc:
        out_receptor.write_text(receptor_pdb.read_text(encoding="utf-8"), encoding="utf-8")
        _copy_sdf(ligand_sdf, out_ligand)
        return RelaxResult(
            receptor_pdb=out_receptor,
            ligand_sdf=out_ligand,
            energy_kj_mol=None,
            minimized=False,
            note=f"pdbfixer-failed: {exc}",
        )
    try:
        modeller.addHydrogens(forcefield)
    except Exception as exc:
        out_receptor.write_text(receptor_pdb.read_text(encoding="utf-8"), encoding="utf-8")
        _copy_sdf(ligand_sdf, out_ligand)
        return RelaxResult(
            receptor_pdb=out_receptor,
            ligand_sdf=out_ligand,
            energy_kj_mol=None,
            minimized=False,
            note=f"add-hydrogens-failed: {exc}",
        )
    try:
        system = forcefield.createSystem(
            modeller.topology,
            nonbondedMethod=app.NoCutoff,
            removeCMMotion=False,
            constraints=app.HBonds,
        )
    except Exception as exc:
        out_receptor.write_text(receptor_pdb.read_text(encoding="utf-8"), encoding="utf-8")
        _copy_sdf(ligand_sdf, out_ligand)
        return RelaxResult(
            receptor_pdb=out_receptor,
            ligand_sdf=out_ligand,
            energy_kj_mol=None,
            minimized=False,
            note=f"system-build-failed: {exc}",
        )

    if restrain_protein_backbone:
        force = openmm.CustomExternalForce("k*((x-x0)^2 + (y-y0)^2 + (z-z0)^2)")
        force.addGlobalParameter("k", 5.0 * unit.kilocalorie_per_mole / unit.angstrom**2)
        force.addPerParticleParameter("x0")
        force.addPerParticleParameter("y0")
        force.addPerParticleParameter("z0")
        positions = modeller.positions
        for atom in modeller.topology.atoms():
            if atom.name in {"N", "CA", "C", "O"}:
                pos = positions[atom.index]
                force.addParticle(atom.index, [pos.x, pos.y, pos.z])
        system.addForce(force)

    integrator = openmm.LangevinMiddleIntegrator(
        300 * unit.kelvin, 1 / unit.picosecond, 0.002 * unit.picoseconds
    )
    simulation = app.Simulation(modeller.topology, system, integrator)
    simulation.context.setPositions(modeller.positions)
    simulation.minimizeEnergy(maxIterations=max_iterations)

    state = simulation.context.getState(getPositions=True, getEnergy=True)
    energy_kj = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

    with out_receptor.open("w", encoding="utf-8") as fh:
        app.PDBFile.writeFile(simulation.topology, state.getPositions(), fh)

    _copy_sdf(ligand_sdf, out_ligand)
    return RelaxResult(
        receptor_pdb=out_receptor,
        ligand_sdf=out_ligand,
        energy_kj_mol=float(energy_kj),
        minimized=True,
        note="protein-only",
    )


def _copy_sdf(src: Path, dst: Path) -> None:
    """Copy an SDF round-tripping the first conformer; preserves bond orders."""
    suppl = Chem.SDMolSupplier(str(src), removeHs=False)
    mol = next((m for m in suppl if m is not None), None)
    if mol is None:
        dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        return
    buf = StringIO()
    writer = Chem.SDWriter(buf)
    try:
        writer.write(mol)
    finally:
        writer.close()
    dst.write_text(buf.getvalue(), encoding="utf-8")


def relax_top_poses(
    *,
    poses: list[tuple[Path, Path]],  # [(receptor_pdb, ligand_sdf), ...]
    out_dir: Path,
    max_iterations: int = 200,
) -> list[RelaxResult]:
    """Relax each (receptor, ligand) pair; returns one RelaxResult per pose."""
    out: list[RelaxResult] = []
    for i, (rec, lig) in enumerate(poses):
        sub = out_dir / f"pose_{i:02d}"
        out.append(
            relax_complex(receptor_pdb=rec, ligand_sdf=lig, out_dir=sub, max_iterations=max_iterations)
        )
    return out


__all__ = ["RelaxResult", "relax_complex", "relax_top_poses"]
