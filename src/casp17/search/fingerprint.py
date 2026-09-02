"""Morgan fingerprints and Tanimoto similarity for ligand-anchored search.

Two byte-paths:
- live RDKit ExplicitBitVect for query-time similarity
- packed `bytes` (length = n_bits/8) for parquet storage so CCD-FP can be
  memory-mapped without re-fingerprinting on every query

Bit width and radius are pipeline-wide constants (see configs/pipeline/*.yaml,
`axis_l.fp_bits` and `axis_l.fp_radius`). Defaults match those configs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

DEFAULT_RADIUS = 2
DEFAULT_BITS = 2048


@dataclass(frozen=True)
class FpParams:
    radius: int = DEFAULT_RADIUS
    n_bits: int = DEFAULT_BITS

    def __post_init__(self) -> None:
        if self.n_bits % 8 != 0:
            raise ValueError("n_bits must be a multiple of 8 for byte packing")


def fp_from_smiles(smiles: str, params: FpParams = FpParams()) -> DataStructs.ExplicitBitVect:
    """SMILES -> Morgan ExplicitBitVect. Raises ValueError on parse failure."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"unparseable SMILES: {smiles!r}")
    gen = GetMorganGenerator(radius=params.radius, fpSize=params.n_bits)
    return gen.GetFingerprint(mol)


def fp_to_bytes(fp: DataStructs.ExplicitBitVect) -> bytes:
    """Pack ExplicitBitVect into raw bytes (LSB-first within each byte)."""
    arr = np.zeros(fp.GetNumBits(), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return np.packbits(arr, bitorder="little").tobytes()


def fp_from_bytes(data: bytes, n_bits: int = DEFAULT_BITS) -> DataStructs.ExplicitBitVect:
    """Reverse of `fp_to_bytes`."""
    arr = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")[:n_bits]
    fp = DataStructs.ExplicitBitVect(n_bits)
    on_bits = np.flatnonzero(arr).tolist()
    for bit in on_bits:
        fp.SetBit(int(bit))
    return fp


def tanimoto(a: DataStructs.ExplicitBitVect, b: DataStructs.ExplicitBitVect) -> float:
    """Tanimoto similarity in [0, 1]."""
    return float(DataStructs.TanimotoSimilarity(a, b))


def tanimoto_bulk(
    query: DataStructs.ExplicitBitVect, refs: list[DataStructs.ExplicitBitVect]
) -> np.ndarray:
    """Vectorized Tanimoto of one query against many references."""
    sims = DataStructs.BulkTanimotoSimilarity(query, refs)
    return np.asarray(sims, dtype=np.float32)
