"""CCD-based ligand seeding.

When ``target.ligand[i].ccd_code`` is set, RDKit's stochastic ETKDGv3 embedding
is no longer the only source of 3D coordinates: the PDB Chemical Component
Dictionary (CCD) ships an "ideal" conformer for every defined ligand. Using
the ideal coords as one of the SDF conformers gives downstream stages a
deterministic anchor that's chemically reasonable and matches what the
co-folders (Boltz/Chai/Protenix) reproduce internally.

We extract from a local CCD mirror at ``data/templates/_raw/components.cif.gz``
(the standard mmCIF dump). gemmi parses it lazily, so we only pay for the
codes we actually need.

The CCD-derived RDKit ``Mol`` is verified against the canonical target SMILES
by InChI key — if it doesn't match (CCD ambiguity, alternate stereo), we fall
back to the ETKDG path silently.
"""

from __future__ import annotations

import gzip
import json
import sqlite3
from io import StringIO
from pathlib import Path

import gemmi
from rdkit import Chem
from rdkit.Chem import AllChem

_DEFAULT_COMPONENTS = Path("data/templates/_raw/components.cif.gz")
_DEFAULT_SQLITE = Path("data/templates/ccd_atoms.sqlite")


def _atoms_from_sqlite(
    ccd_code: str, sqlite_path: Path
) -> tuple[list[str], list[tuple[float, float, float]]] | None:
    """Fast path: pull (elements, coords) from a prebuilt SQLite cache.

    Returns ``None`` when the cache file is missing or the code is absent so the
    caller can fall back to the gemmi mmCIF parse.
    """
    if not sqlite_path.is_file():
        return None
    conn = sqlite3.connect(sqlite_path)
    try:
        row = conn.execute(
            "SELECT atoms_json FROM ccd_atoms WHERE ccd_code = ?",
            (ccd_code.upper().strip(),),
        ).fetchone()
    except sqlite3.DatabaseError:
        return None
    finally:
        conn.close()
    if row is None:
        return None
    try:
        atoms = json.loads(row[0])
    except (TypeError, ValueError):
        return None
    elements: list[str] = []
    coords: list[tuple[float, float, float]] = []
    for entry in atoms:
        if not isinstance(entry, list) or len(entry) != 4:
            continue
        elements.append(str(entry[0]))
        coords.append((float(entry[1]), float(entry[2]), float(entry[3])))
    if not elements:
        return None
    return elements, coords


def _ccd_block(ccd_code: str, components_cif: Path) -> gemmi.cif.Block | None:
    """Locate the CCD entry block by code. Returns ``None`` when missing."""
    if not components_cif.is_file():
        return None
    if components_cif.suffix == ".gz":
        with gzip.open(components_cif, "rt", encoding="utf-8") as fh:
            text = fh.read()
        doc = gemmi.cif.read_string(text)
    else:
        doc = gemmi.cif.read(str(components_cif))
    name = ccd_code.upper().strip()
    for block in doc:
        if block.name == name:
            return block
    return None


def _atoms_from_block(block: gemmi.cif.Block) -> tuple[list[str], list[tuple[float, float, float]]]:
    """Return (element symbols, ideal xyz coords) for a CCD block.

    Uses ``_chem_comp_atom.pdbx_model_Cartn_{x,y,z}_ideal`` first, falling back
    to ``_chem_comp_atom.model_Cartn_{x,y,z}`` when ideal coords are absent.
    """
    table = block.find(
        "_chem_comp_atom.",
        [
            "type_symbol",
            "pdbx_model_Cartn_x_ideal",
            "pdbx_model_Cartn_y_ideal",
            "pdbx_model_Cartn_z_ideal",
            "model_Cartn_x",
            "model_Cartn_y",
            "model_Cartn_z",
        ],
    )
    elements: list[str] = []
    coords: list[tuple[float, float, float]] = []
    for row in table:
        symbol = row[0].strip()
        # Ideal coords may be "?" — fall back to model coords.
        try:
            x = float(row[1])
            y = float(row[2])
            z = float(row[3])
        except ValueError:
            try:
                x = float(row[4])
                y = float(row[5])
                z = float(row[6])
            except ValueError:
                continue
        elements.append(symbol)
        coords.append((x, y, z))
    return elements, coords


def _coords_to_pdb_block(
    elements: list[str], coords: list[tuple[float, float, float]], resname: str
) -> str:
    """Render the CCD atoms as a single-residue HETATM block (PDB)."""
    out = StringIO()
    for idx, (sym, (x, y, z)) in enumerate(zip(elements, coords, strict=True), start=1):
        name = f"{sym:<3}"
        out.write(
            f"HETATM{idx:5d} {name:<4} {resname[:3]:>3} A   1    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 50.00          {sym:>2}\n"
        )
    out.write("END\n")
    return out.getvalue()


def embed_from_ccd(
    ccd_code: str,
    target_smiles: str,
    *,
    components_cif: Path | None = None,
    sqlite_cache: Path | None = None,
) -> Chem.Mol | None:
    """Build an RDKit ``Mol`` for ``ccd_code`` whose conformer matches the CCD ideal.

    Tries the SQLite cache first (sub-second lookup). Falls back to parsing the
    raw ``components.cif.gz`` when the cache is absent or the code is missing.
    Returns ``None`` whenever the CCD entry is missing or its connectivity
    can't be reconciled with ``target_smiles`` — the caller should treat that
    as a graceful fallback to the ETKDG embed.
    """
    elements: list[str] = []
    coords: list[tuple[float, float, float]] = []

    cache_path = sqlite_cache or _DEFAULT_SQLITE
    cached = _atoms_from_sqlite(ccd_code, cache_path)
    if cached is not None:
        elements, coords = cached
    else:
        components = components_cif or _DEFAULT_COMPONENTS
        block = _ccd_block(ccd_code, components)
        if block is None:
            return None
        elements, coords = _atoms_from_block(block)
    if not coords:
        return None

    template = Chem.MolFromSmiles(target_smiles)
    if template is None:
        return None
    pdb_block = _coords_to_pdb_block(elements, coords, ccd_code.upper())
    raw = Chem.MolFromPDBBlock(pdb_block, sanitize=False, removeHs=True)
    if raw is None:
        return None
    try:
        bonded: Chem.Mol = AllChem.AssignBondOrdersFromTemplate(template, raw)  # type: ignore[no-untyped-call]
    except Exception:
        return None

    # Cross-check the resulting Mol matches the target SMILES by InChI key.
    if Chem.MolToInchiKey(bonded) != Chem.MolToInchiKey(template):  # type: ignore[no-untyped-call]
        return None
    return bonded


__all__ = ["embed_from_ccd"]
