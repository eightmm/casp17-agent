"""Stage 1 orchestrator: target.yaml -> runs/<id>/input/.

Materializes everything downstream stages need: the validated target spec, one
FASTA per chain, and one canonical SMILES + 3D SDF per ligand. Records the
work in the run manifest.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from rdkit import Chem

from casp17.io import smiles as sm
from casp17.io.manifest import append_stage, env_snapshot, init_manifest
from casp17.io.target import Target, load_target


def _prepend_ccd_conformer(mol: Chem.Mol, ccd_mol: Chem.Mol) -> Chem.Mol:
    """Prepend the CCD ideal conformer to ``mol`` so it sits at index 0.

    The CCD-derived Mol carries one conformer; we copy it to the head of the
    embedded mol's conformer list. Atom orderings differ between the two RDKit
    Mol objects (one comes from canonical SMILES, the other from a PDB block),
    so we re-map atoms via canonical InChI atom numbering before copying.
    """
    if ccd_mol.GetNumConformers() == 0:
        return mol

    out = Chem.Mol(mol)
    out.RemoveAllConformers()

    # Map atom indices: ccd_mol -> mol via canonical InChI (atom-numbered).
    mapping = _atom_mapping_via_inchi(ccd_mol, mol)
    if mapping is None:
        # Fall back to identity mapping when InChI atom numbering disagrees.
        return mol

    from rdkit.Geometry import Point3D

    ccd_conf = ccd_mol.GetConformer(0)
    new_conf = Chem.Conformer(out.GetNumAtoms())
    for src_idx, dst_idx in mapping.items():
        pos = ccd_conf.GetAtomPosition(src_idx)
        new_conf.SetAtomPosition(dst_idx, Point3D(pos.x, pos.y, pos.z))
    new_conf.SetId(0)
    out.AddConformer(new_conf, assignId=False)

    for cid in range(mol.GetNumConformers()):
        conf = mol.GetConformer(cid)
        conf.SetId(cid + 1)
        out.AddConformer(conf, assignId=False)
    return out


def _atom_mapping_via_inchi(src: Chem.Mol, dst: Chem.Mol) -> dict[int, int] | None:
    """Best-effort atom-index mapping from ``src`` to ``dst`` via InChI numbering.

    Returns ``None`` when the two molecules don't share an InChI key (we fall
    back to ETKDG embedding in that case).
    """
    if Chem.MolToInchiKey(src) != Chem.MolToInchiKey(dst):
        return None
    src_no_h = Chem.RemoveHs(src)
    dst_no_h = Chem.RemoveHs(dst)
    match = dst_no_h.GetSubstructMatch(src_no_h)
    if not match or len(match) != src_no_h.GetNumAtoms():
        return None
    # Account for hydrogens being possibly present in either side; for our use
    # case we only need heavy-atom positions to seed the conformer, and RDKit
    # will keep H positions implicit for downstream MMFF.
    src_heavy = {a.GetIdx(): i for i, a in enumerate(src_no_h.GetAtoms())}  # type: ignore[no-untyped-call]
    dst_heavy = {i: a.GetIdx() for i, a in enumerate(dst_no_h.GetAtoms())}  # type: ignore[no-untyped-call]
    mapping: dict[int, int] = {}
    for src_idx, _ in src_heavy.items():
        # match[src_idx] gives the heavy-atom index in dst_no_h; convert to dst.
        if src_idx >= len(match):
            return None
        mapping[src_idx] = dst_heavy[match[src_idx]]
    return mapping


@dataclass
class ParseResult:
    target: Target
    run_dir: Path
    input_dir: Path
    manifest_path: Path
    fasta_paths: list[Path] = field(default_factory=list)
    smi_paths: list[Path] = field(default_factory=list)
    sdf_paths: list[Path] = field(default_factory=list)


def _write_fasta(path: Path, header: str, sequence: str, *, line_width: int = 60) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    chunks = [sequence[i : i + line_width] for i in range(0, len(sequence), line_width)]
    body = f">{header}\n" + "\n".join(chunks) + "\n"
    path.write_text(body, encoding="utf-8")


def parse_target(
    target_yaml: Path,
    *,
    runs_root: Path = Path("runs"),
    n_conformers: int = 5,
    seed: int = 0xC457,
    preset: str | None = None,
) -> ParseResult:
    """Validate target.yaml and stage normalized inputs under runs/<target_id>/input/."""
    target = load_target(target_yaml)

    run_dir = runs_root / target.target_id
    input_dir = run_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = init_manifest(
        run_dir, target_id=target.target_id, preset=preset, target_yaml=target_yaml
    )

    # Frozen copy of the validated spec for later stages (single source of truth
    # — downstream code reads target.json, never re-parses target.yaml).
    (input_dir / "target.json").write_text(
        target.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )

    fasta_paths: list[Path] = []
    for chain in target.chains:
        path = input_dir / f"receptor_{chain.chain_id}.fasta"
        header = f"{target.target_id}|chain_{chain.chain_id}|copies={chain.copies}"
        _write_fasta(path, header, chain.sequence)
        fasta_paths.append(path)

    smi_paths: list[Path] = []
    sdf_paths: list[Path] = []
    canon_records: list[dict[str, object]] = []
    for lig in target.ligands:
        components = sm.split_components(lig.smiles)
        if len(components) > 1:
            raise ValueError(
                f"ligand {lig.index} ({lig.name}): multi-component SMILES "
                f"({len(components)} fragments). Split into separate ligands in target.yaml."
            )

        canon = sm.canonicalize(lig.smiles)
        smi_path = input_dir / f"ligand_{lig.index:03d}.smi"
        smi_path.write_text(f"{canon.canonical}\t{lig.name}\n", encoding="utf-8")
        smi_paths.append(smi_path)

        mol = sm.embed_3d(canon.canonical, n_conformers=n_conformers, seed=seed)
        ccd_used = False
        if lig.ccd_code:
            from casp17.io.ccd_prep import embed_from_ccd

            ccd_mol = embed_from_ccd(lig.ccd_code, canon.canonical)
            if ccd_mol is not None:
                mol = _prepend_ccd_conformer(mol, ccd_mol)
                ccd_used = True
        sdf_path = input_dir / f"ligand_{lig.index:03d}.sdf"
        sm.write_sdf(mol, sdf_path, name=lig.name)
        sdf_paths.append(sdf_path)

        canon_records.append(
            {
                "index": lig.index,
                "name": lig.name,
                "raw_smiles": lig.smiles,
                "canonical_smiles": canon.canonical,
                "inchikey": canon.inchikey,
                "n_heavy": canon.n_heavy,
                "n_rotatable": canon.n_rotatable,
                "formula": canon.formula,
                "n_conformers": mol.GetNumConformers(),
                "smi": str(smi_path.relative_to(run_dir)),
                "sdf": str(sdf_path.relative_to(run_dir)),
                "is_ion": lig.is_ion,
                "is_cofactor": lig.is_cofactor,
                "ccd_code": lig.ccd_code,
                "ccd_seeded": ccd_used,
            }
        )

    (input_dir / "ligands.json").write_text(
        json.dumps({"ligands": canon_records}, indent=2) + "\n", encoding="utf-8"
    )

    append_stage(
        manifest_path,
        "parse",
        {
            "n_chains": len(target.chains),
            "n_ligands": len(target.ligands),
            "n_conformers_per_ligand": n_conformers,
            "embed_seed": seed,
            "fasta_paths": [str(p.relative_to(run_dir)) for p in fasta_paths],
            "smi_paths": [str(p.relative_to(run_dir)) for p in smi_paths],
            "sdf_paths": [str(p.relative_to(run_dir)) for p in sdf_paths],
            "tools": env_snapshot(),
        },
    )

    return ParseResult(
        target=target,
        run_dir=run_dir,
        input_dir=input_dir,
        manifest_path=manifest_path,
        fasta_paths=fasta_paths,
        smi_paths=smi_paths,
        sdf_paths=sdf_paths,
    )
