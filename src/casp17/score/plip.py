"""PLIP-based interaction profiling for pose ranking.

PLIP (Protein-Ligand Interaction Profiler) extracts H-bonds, salt bridges,
pi-stacking, halogen bonds, hydrophobic contacts directly from a complex
PDB. We compare each candidate pose's interaction fingerprint to the
template's fingerprint (when one is available) and produce an overlap
score in [0, 1] that downstream stages fold into the ranker as a bonus.

Pure rule-based — no learning. When PLIP is not installed the helper
returns 1.0 for every pose so missing-tool runs aren't penalised.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class InteractionFingerprint:
    """Counts of each PLIP interaction type plus residues touched."""

    h_bonds: int = 0
    salt_bridges: int = 0
    pi_stacks: int = 0
    pi_cation: int = 0
    halogen_bonds: int = 0
    hydrophobic: int = 0
    metal: int = 0
    residues: tuple[str, ...] = field(default_factory=tuple)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return (
            self.h_bonds
            + self.salt_bridges
            + self.pi_stacks
            + self.pi_cation
            + self.halogen_bonds
            + self.hydrophobic
            + self.metal
        )


def _plip_available() -> bool:
    try:
        from plip.structure.preparation import PDBComplex  # noqa: F401
    except Exception:
        return False
    return True


def _merge_complex(receptor_pdb: Path, ligand_sdf: Path, out_pdb: Path) -> Path:
    """Concatenate receptor ATOM block + ligand HETATM block into a single PDB."""
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    receptor_text = receptor_pdb.read_text(encoding="utf-8")
    # Drop existing END/TER trailers from receptor so the ligand can append.
    keep_lines = [
        line
        for line in receptor_text.splitlines()
        if line.startswith(("ATOM", "HETATM", "TER"))
    ]
    if keep_lines and not keep_lines[-1].startswith("TER"):
        keep_lines.append("TER")

    # Convert the SDF ligand to PDB HETATMs via RDKit.
    from rdkit import Chem

    suppl = Chem.SDMolSupplier(str(ligand_sdf), removeHs=False)
    mol = next((m for m in suppl if m is not None), None)
    if mol is None:
        raise ValueError(f"could not parse ligand from {ligand_sdf}")
    pdb_block = Chem.MolToPDBBlock(mol)
    # Replace HETATM resname with LIG (PLIP recognises any 3-letter HETATM).
    lig_lines: list[str] = []
    serial = max(
        (int(line[6:11]) for line in keep_lines if line.startswith(("ATOM", "HETATM"))),
        default=0,
    )
    for raw in pdb_block.splitlines():
        if raw.startswith(("HETATM", "ATOM")):
            serial += 1
            new_line = f"HETATM{serial:5d}" + raw[11:17] + "LIG" + raw[20:]
            lig_lines.append(new_line)
    keep_lines.extend(lig_lines)
    keep_lines.append("END")
    out_pdb.write_text("\n".join(keep_lines) + "\n", encoding="utf-8")
    return out_pdb


def fingerprint_complex(
    *,
    receptor_pdb: Path,
    ligand_sdf: Path,
    work_dir: Path,
) -> InteractionFingerprint:
    """Run PLIP on the merged complex; return an :class:`InteractionFingerprint`."""
    if not _plip_available():
        return InteractionFingerprint()

    from plip.structure.preparation import PDBComplex

    work_dir.mkdir(parents=True, exist_ok=True)
    merged = _merge_complex(receptor_pdb, ligand_sdf, work_dir / "complex.pdb")

    pdb = PDBComplex()
    pdb.load_pdb(str(merged))
    pdb.analyze()
    counts = {
        "h_bonds": 0,
        "salt_bridges": 0,
        "pi_stacks": 0,
        "pi_cation": 0,
        "halogen_bonds": 0,
        "hydrophobic": 0,
        "metal": 0,
    }
    residues: list[str] = []
    for site in pdb.interaction_sets.values():
        counts["h_bonds"] += len(site.hbonds_ldon) + len(site.hbonds_pdon)
        counts["salt_bridges"] += len(site.saltbridge_lneg) + len(site.saltbridge_pneg)
        counts["pi_stacks"] += len(site.pistacking)
        counts["pi_cation"] += len(site.pication_laro) + len(site.pication_paro)
        counts["halogen_bonds"] += len(site.halogen_bonds)
        counts["hydrophobic"] += len(site.hydrophobic_contacts)
        counts["metal"] += len(site.metal_complexes)
        for binding in site.bindingsite.bs_res:
            residues.append(f"{binding.aa}{binding.resnr}")
    return InteractionFingerprint(
        h_bonds=counts["h_bonds"],
        salt_bridges=counts["salt_bridges"],
        pi_stacks=counts["pi_stacks"],
        pi_cation=counts["pi_cation"],
        halogen_bonds=counts["halogen_bonds"],
        hydrophobic=counts["hydrophobic"],
        metal=counts["metal"],
        residues=tuple(sorted(set(residues))),
    )


def overlap_score(query: InteractionFingerprint, template: InteractionFingerprint) -> float:
    """Jaccard-like overlap of interaction-type counts and binding residues.

    Score components:
    - **count overlap**: 1 - L1(normalised counts) / 2, in [0, 1]
    - **residue overlap**: ``|Q & T| / |Q | T|`` (Jaccard), in [0, 1]
    Combined as a 50/50 average so a pose that touches the same residues
    but with a slightly different set of interactions still scores high.
    """
    if template.total == 0 and query.total == 0:
        return 1.0
    bins = ("h_bonds", "salt_bridges", "pi_stacks", "pi_cation", "halogen_bonds", "hydrophobic", "metal")
    q_total = max(query.total, 1)
    t_total = max(template.total, 1)
    diff = 0.0
    for k in bins:
        diff += abs(getattr(query, k) / q_total - getattr(template, k) / t_total)
    count_overlap = max(0.0, 1.0 - diff / 2.0)

    q_res = set(query.residues)
    t_res = set(template.residues)
    if not q_res and not t_res:
        residue_overlap = 1.0
    else:
        residue_overlap = len(q_res & t_res) / max(1, len(q_res | t_res))

    return 0.5 * count_overlap + 0.5 * residue_overlap


def average_overlap(
    candidates: Iterable[InteractionFingerprint],
    template: InteractionFingerprint,
) -> dict[int, float]:
    """Convenience: produce ``{i: overlap_score(c_i, template)}``."""
    return {i: overlap_score(c, template) for i, c in enumerate(candidates)}


__all__ = [
    "InteractionFingerprint",
    "average_overlap",
    "fingerprint_complex",
    "overlap_score",
]
