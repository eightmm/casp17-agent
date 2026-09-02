"""Stage 8: assemble a CASP17 LG-format submission.

Spec snapshot lives in `docs/lg_format.md`. The writer deliberately constructs
the LG body from primitives (Target + receptor PDB + ligand RDKit Mols + scores)
rather than concatenating strings — that way the validator (`validator.py`) can
re-parse the same body and the round-trip stays trustworthy.

A submission normally contains up to 5 MODEL blocks. MODEL 1 is the
highest-confidence pose; AFFNTY is, by CASP16 convention, written on MODEL 1 only.

Multi-conformation ("Ensmbl") targets such as T2451/T2463/T2464 accept ten
models instead: 1-5 for conformation 1 and 6,7,8,9,0 for conformation 2. The
tenth slot is the literal digit 0, so model numbers run 0-9, not 1-10. Opt into
that with ``LgSubmission(max_models=ENSEMBLE_MAX_MODELS)``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from typing import Literal

from rdkit import Chem

from casp17.io.target import Target

AffnUnit = Literal["aa", "ra", "lr"]

DEFAULT_MAX_MODELS = 5
ENSEMBLE_MAX_MODELS = 10
VALID_MODEL_NUMBERS = frozenset(range(10))
# Conformation-1 and conformation-2 slots for ensemble targets, in CASP order.
ENSEMBLE_MODEL_NUMBERS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9, 0)


def model_number_for_position(position: int) -> int:
    """Map a 1-based list position onto its CASP model number (10th slot is 0)."""
    return ENSEMBLE_MODEL_NUMBERS[position - 1] if position <= 10 else position


@dataclass(frozen=True)
class LigandPose:
    """One ligand pose for a given MODEL.

    ``ligand_index`` and ``ligand_name`` come straight from the target spec; we
    write them as-is into the ``LIGAND`` record so they line up with the
    organizers' SMILES file.
    """

    ligand_index: int
    ligand_name: str
    mol: Chem.Mol
    lscore: float | None = None  # in [0, 1]


@dataclass(frozen=True)
class ModelBlock:
    """One MODEL block in the LG submission."""

    receptor_pdb: str  # raw PDB ATOM/TER lines (B-factor = pLDDT*100, 0-100 range)
    ligand_poses: list[LigandPose]
    affinity_value: float | None = None  # required when affinity_unit is set
    affinity_unit: AffnUnit | None = None
    remark: str | None = None
    parent_pdb_id: str | None = None
    # Override the MODEL index (predictor ranking). When None the writer uses
    # the enumerate position (1, 2, ...). Single-MODEL LG files set this so
    # each split file carries its true rank instead of always being MODEL 1.
    model_index: int | None = None


@dataclass(frozen=True)
class LgSubmission:
    """Full LG submission body."""

    target: Target
    author_code: str
    method_lines: list[str]
    models: list[ModelBlock] = field(default_factory=list)
    # Ordinary targets accept 5 models. Only multi-conformation ("Ensmbl")
    # targets accept 10, so the wider cap has to be opted into per submission —
    # a 6th model on an ordinary target is a rejection, not a bonus.
    max_models: int = DEFAULT_MAX_MODELS


def write_lg(submission: LgSubmission, out_path: Path) -> Path:
    """Write the LG body to ``out_path`` and return the resolved path."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    body = serialize_lg(submission)
    out_path.write_text(body, encoding="utf-8")
    return out_path


def serialize_lg(submission: LgSubmission) -> str:
    """Render an :class:`LgSubmission` to its on-disk LG text body."""
    if not submission.method_lines:
        raise ValueError("LG submission requires at least one METHOD line")
    if not submission.models:
        raise ValueError("LG submission requires at least one MODEL block")
    if submission.max_models > ENSEMBLE_MAX_MODELS:
        raise ValueError(
            f"max_models cannot exceed {ENSEMBLE_MAX_MODELS}; got {submission.max_models}"
        )
    if len(submission.models) > submission.max_models:
        raise ValueError(
            f"LG spec caps MODEL count at {submission.max_models}; "
            f"got {len(submission.models)}"
        )

    buf = StringIO()
    buf.write("PFRMAT LG\n")
    buf.write(f"TARGET {submission.target.target_id}\n")
    buf.write(f"AUTHOR {submission.author_code}\n")
    for line in submission.method_lines:
        buf.write(f"METHOD {line.rstrip()}\n")

    expected_ligands = {(lig.index, lig.name) for lig in submission.target.ligands}
    seen_numbers: set[int] = set()
    for position, model in enumerate(submission.models, start=1):
        n = (
            model.model_index
            if model.model_index is not None
            else model_number_for_position(position)
        )
        if n not in VALID_MODEL_NUMBERS:
            raise ValueError(
                f"MODEL number must be one of {sorted(VALID_MODEL_NUMBERS)}; got {n}"
            )
        if n in seen_numbers:
            raise ValueError(f"duplicate MODEL number {n}")
        seen_numbers.add(n)
        buf.write(f"MODEL {n}\n")
        if model.remark:
            for line in model.remark.splitlines():
                stripped = line.rstrip()
                if stripped:
                    buf.write(f"REMARK {stripped}\n")
        if model.parent_pdb_id:
            buf.write(f"PARENT {model.parent_pdb_id.upper()}\n")
        receptor_block = _normalize_receptor_block(model.receptor_pdb)
        buf.write(receptor_block)
        if not receptor_block.endswith("\n"):
            buf.write("\n")

        observed = {(p.ligand_index, p.ligand_name) for p in model.ligand_poses}
        if observed != expected_ligands:
            raise ValueError(
                f"MODEL {n}: ligand set {sorted(observed)} does not match "
                f"target spec {sorted(expected_ligands)}. Every MODEL must contain "
                f"every ligand."
            )

        for pose in sorted(model.ligand_poses, key=lambda p: p.ligand_index):
            # CASP LIGAND id must match the SMILES file's first column verbatim
            # (e.g. CASP17 R2314 ships ID "0", not "001"). Emit the integer
            # as-is — server validator looks up the ligand template by this
            # exact id and crashes on a miss.
            buf.write(f"LIGAND {pose.ligand_index} {pose.ligand_name}\n")
            if pose.lscore is not None:
                _check_lscore(pose.lscore)
                # Two-decimal LSCORE per spec.
                buf.write(f"LSCORE {pose.lscore:.2f}\n")
            buf.write(_render_mol_block(pose.mol, name=pose.ligand_name))
        if model.affinity_value is not None:
            unit = model.affinity_unit or "aa"
            _check_affinity(model.affinity_value, unit)
            buf.write(f"AFFNTY {model.affinity_value:g} {unit}\n")
        elif model.affinity_unit is not None:
            raise ValueError(f"MODEL {n}: affinity_unit set without affinity_value")
        buf.write("END\n")
    return buf.getvalue()


def _clamp_bfactor(line: str) -> str:
    """Clamp the PDB temperature-factor field (cols 61-66) to [0, 100].

    CASP's verifier rejects any B-factor outside [0;100]; some co-folding models
    emit pLDDT-like values that round just above 100 (e.g. 102.40). We clamp
    rather than drop so the pose geometry is untouched.
    """
    if len(line) < 66:
        return line
    field = line[60:66]
    try:
        val = float(field)
    except ValueError:
        return line
    clamped = min(100.0, max(0.0, val))
    if clamped == val:
        return line
    return line[:60] + f"{clamped:6.2f}" + line[66:]


def _normalize_receptor_block(block: str) -> str:
    """Normalize incoming receptor text: keep ATOM/TER/HETATM, trim trailing blanks.

    Spec example 6.1 uses a bare ``TER`` line (no serial/residue padding); we
    collapse any incoming TER into that minimal form.

    Co-folders reset the ATOM serial per chain, so a multi-chain complex arrives
    with serials repeating across chains (e.g. M2415 has 12 chains, each starting
    at 1). Duplicate serials within a MODEL make the CASP verifier reject the
    file, so we renumber ATOM/HETATM continuously within the block.
    """
    keep_prefixes = ("ATOM", "HETATM", "TER")
    lines = [line.rstrip() for line in block.splitlines()]
    body: list[str] = []
    saw_ter = False
    serial = 0
    for line in lines:
        if not line:
            continue
        if line.startswith(keep_prefixes):
            if line.startswith("TER"):
                body.append("TER")
                saw_ter = True
            else:
                serial += 1
                body.append(_renumber_serial(_clamp_bfactor(line), serial))
    if not body:
        raise ValueError("receptor PDB block has no ATOM/HETATM/TER records")
    if not saw_ter:
        body.append("TER")
    return "\n".join(body) + "\n"


def _renumber_serial(line: str, serial: int) -> str:
    """Rewrite the PDB atom-serial field (cols 7-11) so serials are unique in a MODEL."""
    if len(line) < 11 or serial > 99999:
        return line
    return line[:6] + f"{serial:5d}" + line[11:]


def _render_mol_block(mol: Chem.Mol, *, name: str) -> str:
    """Render an RDKit Mol as an MDL block whose first line equals ``name``.

    RDKit emits the MDL header itself; we splice the ligand name onto the first
    line so it matches the LIGAND record (CASP requires the name to appear
    there verbatim).
    """
    if mol.GetNumConformers() == 0:
        raise ValueError(f"ligand {name!r}: mol has no 3D conformer")
    # Strip chirality / bond direction so the V2000 bond block emits stereo=0
    # everywhere; the 3D coordinates already encode stereochemistry.
    mol = Chem.Mol(mol)
    for atom in mol.GetAtoms():
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for bond in mol.GetBonds():
        bond.SetBondDir(Chem.BondDir.NONE)
    # CASP's reference template_gen.py emits explicit hydrogens (heavy + H);
    # the LG verifier appears to expect that atom set. AddHs(addCoords=True)
    # places the H atoms geometrically from the existing heavy-atom 3D pose.
    mol = Chem.AddHs(mol, addCoords=True)
    block = Chem.MolToMolBlock(mol, kekulize=True)
    lines = block.split("\n")
    if lines:
        lines[0] = name
    body = "\n".join(lines).rstrip()
    if not body.endswith("M  END"):
        # Ensure terminator is present even if RDKit elided trailing whitespace.
        body = body + "\nM  END"
    return body + "\n"


def _check_lscore(value: float) -> None:
    if not (0.0 <= value <= 1.0):
        raise ValueError(f"LSCORE must be in [0, 1]; got {value}")


def _check_affinity(value: float, unit: AffnUnit) -> None:
    if value <= 0:
        raise ValueError(f"AFFNTY value must be positive; got {value}")
    if unit not in ("aa", "ra", "lr"):
        raise ValueError(f"AFFNTY unit must be aa|ra|lr; got {unit!r}")


@dataclass(frozen=True)
class SeriesPose:
    """One ligand identifier for a series MODEL block.

    ``mol`` is required for P and PA tasks (pose emitted). For A-only tasks it
    may be ``None`` — the MDL block is still emitted when mol is provided;
    callers that have a Boltz-predicted pose should always pass it so the
    validator round-trips cleanly.
    """

    ligand_index: int
    ligand_name: str
    mol: Chem.Mol | None = None
    lscore: float | None = None  # omit for A-only tasks (no pose confidence)


@dataclass(frozen=True)
class SeriesModelBlock:
    """One MODEL in a ligand-series LG file; one receptor-ligand pair."""

    receptor_pdb: str
    pose: SeriesPose
    task: Literal["P", "A", "PA"]
    affinity_value: float | None = None  # required for A/PA tasks
    # Unit sourced from target.affinity.unit; for ``lr`` write the integer rank.
    affinity_unit: AffnUnit | None = None
    remark: str | None = None
    parent_pdb_id: str | None = None
    model_index: int | None = None


@dataclass(frozen=True)
class LgSeriesSubmission:
    """Full ligand-series LG submission (one MODEL per ligand-pair)."""

    target: Target
    author_code: str
    method_lines: list[str]
    models: list[SeriesModelBlock] = field(default_factory=list)


def write_lg_series(submission: LgSeriesSubmission, out_path: Path) -> Path:
    """Write a ligand-series LG body to ``out_path`` and return the resolved path."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    body = serialize_lg_series(submission)
    out_path.write_text(body, encoding="utf-8")
    return out_path


def serialize_lg_series(submission: LgSeriesSubmission) -> str:
    """Render an :class:`LgSeriesSubmission` to its on-disk LG text body.

    Differences from :func:`serialize_lg` (complex mode):

    - One MODEL = one receptor-ligand pair; the "every MODEL must contain every
      ligand" invariant is RELAXED.
    - AFFNTY unit comes from ``target.affinity.unit``, not hardcoded ``aa``.
      For ``lr`` the value is the integer rank.
    - Task codes: P → blocks 1+2 (receptor+MDL, no AFFNTY); A → blocks 1+2+3
      with MDL (validator requires MDL after LIGAND); PA → 1+2+3 full.

    Note: for A-only tasks the MDL block is included (to satisfy the existing
    validator which expects MDL after LIGAND). LSCORE is omitted for A-only.
    A future validator update could enable true pose-free A submissions.
    """
    if not submission.method_lines:
        raise ValueError("LG submission requires at least one METHOD line")
    if not submission.models:
        raise ValueError("LG submission requires at least one MODEL block")
    if len(submission.models) > 5:
        raise ValueError(f"LG spec caps MODEL count at 5; got {len(submission.models)}")

    buf = StringIO()
    buf.write("PFRMAT LG\n")
    buf.write(f"TARGET {submission.target.target_id}\n")
    buf.write(f"AUTHOR {submission.author_code}\n")
    for line in submission.method_lines:
        buf.write(f"METHOD {line.rstrip()}\n")

    for default_n, model in enumerate(submission.models, start=1):
        n = model.model_index if model.model_index is not None else default_n
        buf.write(f"MODEL {n}\n")
        if model.remark:
            for line in model.remark.splitlines():
                stripped = line.rstrip()
                if stripped:
                    buf.write(f"REMARK {stripped}\n")
        if model.parent_pdb_id:
            buf.write(f"PARENT {model.parent_pdb_id.upper()}\n")
        receptor_block = _normalize_receptor_block(model.receptor_pdb)
        buf.write(receptor_block)
        if not receptor_block.endswith("\n"):
            buf.write("\n")

        pose = model.pose
        buf.write(f"LIGAND {pose.ligand_index} {pose.ligand_name}\n")

        task = model.task
        # Emit LSCORE only when we have a pose (P/PA tasks)
        if task != "A" and pose.lscore is not None:
            _check_lscore(pose.lscore)
            buf.write(f"LSCORE {pose.lscore:.2f}\n")

        # Emit MDL block for all tasks (required by current validator)
        if pose.mol is None:
            raise ValueError(
                f"MODEL {n}: mol is required for all task modes to satisfy the LG "
                f"validator (task={task!r}). Provide the Boltz-predicted conformer."
            )
        buf.write(_render_mol_block(pose.mol, name=pose.ligand_name))

        # Emit AFFNTY for A and PA tasks
        if task in ("A", "PA"):
            if model.affinity_value is None:
                raise ValueError(
                    f"MODEL {n}: affinity_value required for task={task!r}"
                )
            unit = model.affinity_unit or submission.target.affinity.unit
            _check_affinity(model.affinity_value, unit)
            buf.write(f"AFFNTY {model.affinity_value:g} {unit}\n")

        buf.write("END\n")
    return buf.getvalue()


@dataclass(frozen=True)
class LgPoseFile:
    """One ligand-series phase-2 pose file: a single receptor-binder complex.

    Phase 2 asks for one model per complex, each in its own file named
    ``<casp_id>LG<group>_1``, all tarred into ``L01LG<group>.tgz``.

    ``target_record`` is the per-complex CASP id (``L010462``), not the
    supertarget: the verifier looks up that target's SMILES template, which the
    organizers published per complex in ``L0x.smiles.tgz`` on 2026-08-07.

    ``ligands`` holds one :class:`LigandPose` per row of that SMILES file, in ID
    order — every stoichiometric copy of the fragment, then the cofactor. The
    ids must be the file's own 1..N, since the verifier matches them positionally
    against its template (Example 6.1: four ``HTX00072918`` copies then ``ZN``).
    """

    target_record: str
    author_code: str
    method_lines: list[str]
    receptor_pdb: str
    ligands: tuple[LigandPose, ...]
    model_index: int = 1
    remark: str | None = None
    parent_pdb_id: str | None = None


def write_lg_pose_file(pose_file: LgPoseFile, out_path: Path) -> Path:
    """Write a single-complex LG body to ``out_path`` and return the resolved path."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(serialize_lg_pose_file(pose_file), encoding="utf-8")
    return out_path


def serialize_lg_pose_file(pose_file: LgPoseFile) -> str:
    """Render one receptor-binder complex as a standalone LG body."""
    if not pose_file.method_lines:
        raise ValueError("LG submission requires at least one METHOD line")
    if pose_file.model_index not in VALID_MODEL_NUMBERS:
        raise ValueError(f"MODEL index must be 0-9; got {pose_file.model_index}")
    if not pose_file.ligands:
        raise ValueError("LG pose file requires at least one ligand")
    ids = [pose.ligand_index for pose in pose_file.ligands]
    if ids != list(range(1, len(ids) + 1)):
        raise ValueError(
            f"LIGAND ids must be the SMILES file's own 1..N in order; got {ids}"
        )

    buf = StringIO()
    buf.write("PFRMAT LG\n")
    buf.write(f"TARGET {pose_file.target_record}\n")
    buf.write(f"AUTHOR {pose_file.author_code}\n")
    for line in pose_file.method_lines:
        buf.write(f"METHOD {line.rstrip()}\n")
    buf.write(f"MODEL {pose_file.model_index}\n")
    if pose_file.remark:
        for line in pose_file.remark.splitlines():
            stripped = line.rstrip()
            if stripped:
                buf.write(f"REMARK {stripped}\n")
    # The verifier reads these per-complex files through its TS parser, which
    # requires a PARENT record before the chain and a TER after it.
    buf.write(f"PARENT {pose_file.parent_pdb_id.upper() if pose_file.parent_pdb_id else 'N/A'}\n")
    buf.write(_normalize_receptor_block(pose_file.receptor_pdb))
    for pose in pose_file.ligands:
        buf.write(f"LIGAND {pose.ligand_index} {pose.ligand_name}\n")
        if pose.lscore is not None:
            _check_lscore(pose.lscore)
            buf.write(f"LSCORE {pose.lscore:.2f}\n")
        buf.write(_render_mol_block(pose.mol, name=pose.ligand_name))
    buf.write("END\n")
    return buf.getvalue()


def collect_models(
    *,
    receptor_pdb: str,
    ranked_poses: Iterable[tuple[int, list[LigandPose]]],
    affinity_kd_nm: float | None = None,
    parent_pdb_id: str | None = None,
) -> list[ModelBlock]:
    """Build :class:`ModelBlock` rows from per-rank ligand poses.

    ``ranked_poses`` is an iterable of ``(rank, ligand_poses)`` pairs sorted by
    LSCORE descending. The MODEL number derives from the rank (1-indexed). Only
    MODEL 1 carries the AFFNTY record per CASP16 convention.
    """
    models: list[ModelBlock] = []
    for rank, poses in ranked_poses:
        affinity_val = affinity_kd_nm if rank == 1 and affinity_kd_nm is not None else None
        affinity_unit: AffnUnit | None = "aa" if affinity_val is not None else None
        models.append(
            ModelBlock(
                receptor_pdb=receptor_pdb,
                ligand_poses=list(poses),
                affinity_value=affinity_val,
                affinity_unit=affinity_unit,
                parent_pdb_id=parent_pdb_id,
            )
        )
    return models
