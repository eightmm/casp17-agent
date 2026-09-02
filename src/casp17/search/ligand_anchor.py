"""axis-L: ligand-anchored template search.

Pipeline:
1. Query SMILES -> Morgan FP.
2. Bulk Tanimoto vs every CCD entry; keep `min_tanimoto` survivors.
3. RDKit MCS between query and each survivor; compute
   ``mcs_ratio = mcs_atoms / min(query_heavy, template_heavy)``.
4. Keep survivors with ``mcs_ratio >= min_mcs_ratio``; record the atom mapping
   (used later by Lane B for atom-anchored pose copy).
5. Join survivors against ``pdb_ligand.sqlite`` to fan out to PDB chains.
6. Return ranked ``LigandAnchorHit`` list.

This is the only search axis that runs without external tools (no MMseqs2 /
Foldseek dependency), so it's the first to land. axis-S/F land later; the
output schema here is shaped to merge with theirs in `search.merge`.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFMCS

from casp17.search.fingerprint import FpParams, fp_from_smiles, tanimoto_bulk
from casp17.search.ligand_db import (
    CcdEntry,
    chains_for_ccds,
    init_pdb_ligand_db,
    load_ccd_parquet,
)


@dataclass(frozen=True)
class CcdHit:
    """A CCD entry that passed Tanimoto and MCS thresholds."""

    ccd_code: str
    smiles: str
    n_heavy: int
    tanimoto: float
    mcs_n_atoms: int
    mcs_ratio: float
    mcs_smarts: str
    query_atom_indices: tuple[int, ...]
    template_atom_indices: tuple[int, ...]


@dataclass(frozen=True)
class LigandAnchorHit:
    """A PDB chain reachable via a CCD that matches the query ligand."""

    pdb_id: str
    chain_id: str
    bound_ccd: str
    tanimoto: float
    mcs_ratio: float
    mcs_n_atoms: int
    resolution: float | None
    r_free: float | None
    release_date: str | None
    mcs_atom_indices: dict[str, list[int]] = field(default_factory=dict)

    def to_record(self) -> dict[str, object]:
        out = asdict(self)
        out["axes_passed"] = ["L"]
        return out


def _mcs_match(
    query_mol: Chem.Mol,
    template_smiles: str,
    *,
    timeout_s: int = 5,
) -> tuple[int, str, tuple[int, ...], tuple[int, ...]] | None:
    """Compute MCS between query and template SMILES; return atom mappings."""
    template_mol = Chem.MolFromSmiles(template_smiles)
    if template_mol is None:
        return None
    res = rdFMCS.FindMCS(
        [query_mol, template_mol],
        timeout=timeout_s,
        completeRingsOnly=True,
        ringMatchesRingOnly=True,
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareOrderExact,
    )
    if res.canceled or res.numAtoms == 0:
        return None
    patt = Chem.MolFromSmarts(res.smartsString)
    if patt is None:
        return None
    q_match = query_mol.GetSubstructMatch(patt)
    t_match = template_mol.GetSubstructMatch(patt)
    if not q_match or not t_match:
        return None
    return res.numAtoms, res.smartsString, tuple(q_match), tuple(t_match)


def screen_ccds(
    query_smiles: str,
    ccd_entries: Sequence[CcdEntry],
    *,
    min_tanimoto: float = 0.40,
    min_mcs_ratio: float = 0.40,
    fp_params: FpParams = FpParams(),
    mcs_timeout_s: int = 5,
    max_mcs_candidates: int = 200,
) -> list[CcdHit]:
    """Stage A: rank CCD entries by Tanimoto then MCS-prune. Returns survivors."""
    query_fp = fp_from_smiles(query_smiles, fp_params)
    query_mol = Chem.MolFromSmiles(query_smiles)
    if query_mol is None:
        raise ValueError(f"unparseable query SMILES: {query_smiles!r}")
    query_heavy = query_mol.GetNumHeavyAtoms()

    if not ccd_entries:
        return []

    sims = tanimoto_bulk(query_fp, [e.fp for e in ccd_entries])
    pre_idx = np.flatnonzero(sims >= min_tanimoto)
    if pre_idx.size == 0:
        return []

    # MCS is the expensive step; cap the candidate set after Tanimoto pre-screen.
    order = pre_idx[np.argsort(-sims[pre_idx])]
    order = order[:max_mcs_candidates]

    hits: list[CcdHit] = []
    for i in order:
        entry = ccd_entries[int(i)]
        result = _mcs_match(query_mol, entry.smiles, timeout_s=mcs_timeout_s)
        if result is None:
            continue
        n_atoms, smarts, q_idx, t_idx = result
        denom = min(query_heavy, entry.n_heavy) or 1
        mcs_ratio = n_atoms / denom
        if mcs_ratio < min_mcs_ratio:
            continue
        hits.append(
            CcdHit(
                ccd_code=entry.ccd_code,
                smiles=entry.smiles,
                n_heavy=entry.n_heavy,
                tanimoto=float(sims[int(i)]),
                mcs_n_atoms=n_atoms,
                mcs_ratio=mcs_ratio,
                mcs_smarts=smarts,
                query_atom_indices=q_idx,
                template_atom_indices=t_idx,
            )
        )
    hits.sort(key=lambda h: (-h.mcs_ratio, -h.tanimoto))
    return hits


def fan_out_to_chains(
    conn: sqlite3.Connection,
    ccd_hits: Sequence[CcdHit],
    *,
    max_resolution_a: float | None = 3.5,
) -> list[LigandAnchorHit]:
    """Stage B: SQLite join CCD hits -> per-chain LigandAnchorHit, dedup'd."""
    if not ccd_hits:
        return []
    by_code = {h.ccd_code: h for h in ccd_hits}
    rows = chains_for_ccds(conn, by_code.keys(), max_resolution_a=max_resolution_a)

    # If a chain binds multiple matching CCDs, keep the row anchored on the best
    # MCS hit so downstream consumers see one record per (pdb_id, chain_id).
    best: dict[tuple[str, str], LigandAnchorHit] = {}
    for row in rows:
        ccd_hit = by_code.get(row.ccd_code)
        if ccd_hit is None:
            continue
        key = (row.pdb_id, row.chain_id)
        candidate = LigandAnchorHit(
            pdb_id=row.pdb_id,
            chain_id=row.chain_id,
            bound_ccd=row.ccd_code,
            tanimoto=ccd_hit.tanimoto,
            mcs_ratio=ccd_hit.mcs_ratio,
            mcs_n_atoms=ccd_hit.mcs_n_atoms,
            resolution=row.resolution,
            r_free=row.r_free,
            release_date=row.release_date,
            mcs_atom_indices={
                "target_lig": list(ccd_hit.query_atom_indices),
                "template_lig": list(ccd_hit.template_atom_indices),
            },
        )
        prev = best.get(key)
        if prev is None or (candidate.mcs_ratio, candidate.tanimoto) > (
            prev.mcs_ratio,
            prev.tanimoto,
        ):
            best[key] = candidate

    out = list(best.values())
    out.sort(key=lambda h: (-h.mcs_ratio, -h.tanimoto, h.pdb_id, h.chain_id))
    return out


def search_ligand_anchor(
    query_smiles: str,
    *,
    ccd_parquet: Path,
    pdb_ligand_sqlite: Path,
    min_tanimoto: float = 0.40,
    min_mcs_ratio: float = 0.40,
    max_resolution_a: float | None = 3.5,
    fp_params: FpParams = FpParams(),
) -> tuple[list[CcdHit], list[LigandAnchorHit]]:
    """End-to-end axis-L search. Returns (CCD survivors, PDB-chain hits)."""
    ccd_entries = load_ccd_parquet(ccd_parquet, n_bits=fp_params.n_bits)
    ccd_hits = screen_ccds(
        query_smiles,
        ccd_entries,
        min_tanimoto=min_tanimoto,
        min_mcs_ratio=min_mcs_ratio,
        fp_params=fp_params,
    )
    conn = init_pdb_ligand_db(pdb_ligand_sqlite)
    try:
        chain_hits = fan_out_to_chains(conn, ccd_hits, max_resolution_a=max_resolution_a)
    finally:
        conn.close()
    return ccd_hits, chain_hits
