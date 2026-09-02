"""Metal-site sentinel.

Codex's gap analysis lists metalloproteins (Zn/Mg/Ca/Fe/Mn/Cu/Ni) as the class
where pose/score/relax all silently break unless coordination geometry is
modeled explicitly. We don't have Metal3D + MCPB.py wired in yet, but we can
detect the **presence** of metal ions in the receptor and the **proximity** of
each pose to those ions, and surface the result so:

- the manifest carries an explicit warning per pose,
- the ranker can apply a confidence haircut to poses landing inside a metal
  coordination sphere without metal-aware FF support.

This is a read-only inspection — it never modifies pose or receptor files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rdkit import Chem

# Common biological metals + canonical PDB element / residue codes.
# Each entry is (atomic-number-keyed) -> typical first-shell coordination radius.
METAL_ELEMENTS: dict[str, float] = {
    "ZN": 3.0,  # Å
    "MG": 3.0,
    "CA": 3.2,
    "FE": 3.0,
    "MN": 3.0,
    "CU": 3.0,
    "NI": 3.0,
    "CO": 3.0,
    "K": 3.6,
    "NA": 3.4,
}


@dataclass(frozen=True)
class MetalSite:
    chain: str
    resi: int
    element: str
    x: float
    y: float
    z: float


@dataclass(frozen=True)
class MetalProximityReport:
    pose_id: str
    n_metal_sites: int
    nearest_metal: MetalSite | None
    nearest_distance_a: float | None
    inside_first_shell: bool

    @property
    def quality(self) -> float:
        """``[0, 1]``: 1.0 when no metal in coordination range, lower otherwise.

        Inside the first coordination shell → 0.4 (significant haircut).
        Within 6 Å but outside the shell → 0.7 (mild haircut).
        Beyond 6 Å or no metals → 1.0.
        """
        if self.nearest_distance_a is None or not self.n_metal_sites:
            return 1.0
        if self.inside_first_shell:
            return 0.4
        if self.nearest_distance_a <= 6.0:
            return 0.7
        return 1.0


def detect_metal_sites(receptor_pdb: Path) -> list[MetalSite]:
    """Walk a receptor PDB and emit one :class:`MetalSite` per metal ion."""
    if not receptor_pdb.is_file():
        return []
    sites: list[MetalSite] = []
    for raw in receptor_pdb.read_text(encoding="utf-8").splitlines():
        if not (raw.startswith("HETATM") or raw.startswith("ATOM")):
            continue
        element = (
            raw[12:16].strip().upper() if len(raw) < 78 else raw[76:78].strip().upper()
        )
        if element not in METAL_ELEMENTS:
            continue
        try:
            x = float(raw[30:38])
            y = float(raw[38:46])
            z = float(raw[46:54])
        except ValueError:
            continue
        chain = raw[21:22]
        try:
            resi = int(raw[22:26])
        except ValueError:
            resi = 0
        sites.append(MetalSite(chain=chain, resi=resi, element=element, x=x, y=y, z=z))
    return sites


def measure_proximity(
    pose_id: str,
    sdf_path: Path,
    sites: list[MetalSite],
) -> MetalProximityReport:
    """Compute the nearest metal-site distance for the heavy atoms in ``sdf_path``."""
    if not sites:
        return MetalProximityReport(
            pose_id=pose_id,
            n_metal_sites=0,
            nearest_metal=None,
            nearest_distance_a=None,
            inside_first_shell=False,
        )
    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False)
    mol = next((m for m in suppl if m is not None), None)
    if mol is None or mol.GetNumConformers() == 0:
        return MetalProximityReport(
            pose_id=pose_id,
            n_metal_sites=len(sites),
            nearest_metal=None,
            nearest_distance_a=None,
            inside_first_shell=False,
        )
    conf = mol.GetConformer(0)
    best: tuple[float, MetalSite] | None = None
    for atom in mol.GetAtoms():  # type: ignore[no-untyped-call]
        if atom.GetAtomicNum() == 1:
            continue
        pos = conf.GetAtomPosition(atom.GetIdx())
        for site in sites:
            dx, dy, dz = pos.x - site.x, pos.y - site.y, pos.z - site.z
            d = (dx * dx + dy * dy + dz * dz) ** 0.5
            if best is None or d < best[0]:
                best = (d, site)
    if best is None:
        return MetalProximityReport(
            pose_id=pose_id,
            n_metal_sites=len(sites),
            nearest_metal=None,
            nearest_distance_a=None,
            inside_first_shell=False,
        )
    nearest_d, nearest_site = best
    shell_radius = METAL_ELEMENTS.get(nearest_site.element, 3.0)
    return MetalProximityReport(
        pose_id=pose_id,
        n_metal_sites=len(sites),
        nearest_metal=nearest_site,
        nearest_distance_a=nearest_d,
        inside_first_shell=nearest_d <= shell_radius,
    )


__all__ = [
    "METAL_ELEMENTS",
    "MetalProximityReport",
    "MetalSite",
    "detect_metal_sites",
    "measure_proximity",
]
