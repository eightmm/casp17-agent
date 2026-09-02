"""Assemble the CASP17 ligand-series phase-2 pose submission.

Phase 2 asks for the coordinates of every revealed receptor-binder complex: one
LG file per complex, named ``<casp_id>LG<group>_1``, all tarred as
``<supertarget>LG<group>.tgz`` with the models under ``./<supertarget>/``.

The 2026-08-07 organizer news reshaped what one file must contain. Each complex
now has a published per-target SMILES file listing the fragment once per
crystallographic copy plus the receptor's constitutive cofactor, and the LG file
has to mirror it row for row::

    TARGET L010462
    LIGAND 1 HTX00072918      <- copy 1
    ...
    LIGAND 4 HTX00072918      <- copy 4
    LIGAND 5 ZN               <- catalytic zinc, in every BFT1 structure

So a submission is built from a fold of the *whole* complex
(:func:`casp17.fold.boltz2.prepare_phase2_inputs`), not from the stage-1
single-fragment screening folds: those carried neither the extra copies nor the
cofactor, and ran without an MSA.
"""

from __future__ import annotations

import json
import math
import re
import tarfile
from dataclasses import dataclass, field
from pathlib import Path

from rdkit import Chem

from casp17.fold.extract import extract_cofolded_complex
from casp17.io.series_spec import ComplexSpec, LigandEntry
from casp17.score.posebusters import run_posebusters
from casp17.score.stereo import check_poses, rejected_pose_ids
from casp17.submit.lg_writer import LgPoseFile, LigandPose, serialize_lg_pose_file
from casp17.submit.validator import validate_lg_text

#: Two crystallographic copies of a fragment occupy different sites. Boltz
#: sometimes stacks them instead, which would submit one pose twice and score
#: zero on the other site; closer than this in centroid separation is collapsed.
MIN_COPY_CENTROID_A = 2.0
#: Heavy atoms of two different copies closer than this interpenetrate.
MIN_COPY_CONTACT_A = 2.0
#: Closest a binder may come to a molecular cofactor. Two heavy atoms that are
#: hydrogen-bonded sit at 2.7-3.1 A, so anything under this is a clash rather
#: than a contact. Metal cofactors are exempt: a coordinated Zn sits at 2.0 A
#: from its ligating atoms by design.
MIN_COFACTOR_CONTACT_A = 2.6


@dataclass(frozen=True)
class ComplexFold:
    """One phase-2 complex and the folds available to pose it."""

    spec: ComplexSpec
    # Every diffusion sample, best confidence first. Kept whole because the top
    # sample sometimes has distorted ligand geometry that no longer matches its
    # own SMILES, and the runner-up usually does.
    samples: tuple[tuple[Path, dict[str, object]], ...] = ()
    blocker: str | None = None

    @property
    def resolved(self) -> bool:
        return bool(self.samples)


@dataclass(frozen=True)
class Stage2Report:
    """Outcome of one phase-2 build; ``ok`` gates submission."""

    target_id: str
    group: int
    models_dir: Path
    written: list[str] = field(default_factory=list)
    unresolved: list[ComplexFold] = field(default_factory=list)
    invalid: list[tuple[str, list[str]]] = field(default_factory=list)
    # (model name, sample rank) for complexes whose best-confidence sample was
    # unusable and a lower-ranked one was submitted instead.
    fallbacks: list[tuple[str, int]] = field(default_factory=list)
    # Checks still failing on a submitted pose, when no sample of that complex
    # was clean.
    pose_flags: dict[str, list[str]] = field(default_factory=dict)
    tarball: Path | None = None

    @property
    def ok(self) -> bool:
        return not self.unresolved and not self.invalid and bool(self.written)


def canonical_key(smiles: str) -> str:
    """Canonical SMILES of the largest fragment, used to compare across sources."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"unparseable SMILES: {smiles!r}")
    fragments = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if len(fragments) > 1:
        mol = max(fragments, key=lambda f: f.GetNumHeavyAtoms())
    return Chem.MolToSmiles(mol)


def model_name(casp_id: str, group: int, model_index: int = 1) -> str:
    """CASP phase-2 model name, e.g. ``L010016LG172_1``."""
    return f"{casp_id}LG{group}_{model_index}"


def resolve_folds(specs: list[ComplexSpec], fold_root: Path) -> list[ComplexFold]:
    """Pair every complex spec with its phase-2 fold samples, best confidence first."""
    folds: list[ComplexFold] = []
    for spec in specs:
        job_dir = fold_root / "phase2_jobs" / spec.casp_id
        samples = _ranked_samples(job_dir, spec.casp_id) if job_dir.is_dir() else ()
        folds.append(
            ComplexFold(
                spec=spec,
                samples=samples,
                blocker=None if samples else f"no phase-2 fold under {job_dir}",
            )
        )
    return folds


def _ranked_samples(job_dir: Path, stem: str) -> tuple[tuple[Path, dict[str, object]], ...]:
    """All diffusion samples of one complex fold, best confidence first.

    Boltz already emits ``model_0`` as its best sample, but the confidence JSONs
    are authoritative and cheap to read, so the order is taken from them; samples
    whose JSON is missing sort last by model index.
    """
    scored: list[tuple[float, int, Path, dict[str, object]]] = []
    for pred_dir in job_dir.glob(f"**/predictions/{stem}"):
        for cif in pred_dir.glob(f"{stem}_model_*.cif"):
            suffix = cif.stem.rsplit("_model_", 1)[-1]
            conf_path = cif.parent / f"confidence_{stem}_model_{suffix}.json"
            blob: dict[str, object] = {}
            if conf_path.is_file():
                try:
                    blob = json.loads(conf_path.read_text())
                except (ValueError, OSError):
                    blob = {}
            score = blob.get("confidence_score")
            rank_key = -float(score) if isinstance(score, (int, float)) else 1.0
            index = int(suffix) if suffix.isdigit() else 10**6
            scored.append((rank_key, index, cif, blob))
    scored.sort(key=lambda row: (row[0], row[1]))
    return tuple((cif, blob) for _, _, cif, blob in scored)


def _ligand_lscore(confidence: dict[str, object], mdl_id: int) -> float | None:
    """Per-copy LSCORE: this ligand chain's interface ipTM to the receptor.

    Boltz keys ``pair_chains_iptm`` by positional chain index, and the phase-2
    YAML emits the receptor first followed by ligand chains in ``mdl_id`` order,
    so chain index == ``mdl_id``. Falls back to the whole-complex confidence.
    """
    pairs = confidence.get("pair_chains_iptm")
    if isinstance(pairs, dict):
        row = pairs.get(str(mdl_id))
        if isinstance(row, dict):
            value = row.get("0")
            if isinstance(value, (int, float)) and math.isfinite(value):
                return min(1.0, max(0.0, float(value)))
    overall = confidence.get("confidence_score")
    if isinstance(overall, (int, float)) and math.isfinite(overall):
        return min(1.0, max(0.0, float(overall)))
    return None


def build_stage2_models(
    *,
    target_id: str,
    group: int,
    author_code: str,
    method_lines: list[str],
    folds: list[ComplexFold],
    out_dir: Path,
    work_dir: Path,
    posebusters_gate: bool = True,
) -> Stage2Report:
    """Write one LG pose file per resolved complex under ``out_dir/<target_id>/``."""
    models_dir = out_dir / target_id
    models_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    written: list[str] = []
    unresolved = [f for f in folds if not f.resolved]
    invalid: list[tuple[str, list[str]]] = []
    fallbacks: list[tuple[str, int]] = []
    pose_flags: dict[str, list[str]] = {}

    for fold in folds:
        if not fold.samples:
            continue
        name = model_name(fold.spec.casp_id, group)
        failures: list[str] = []
        # Every sample that rendered and validated, so a flagged best-confidence
        # pose can still be submitted when nothing cleaner exists.
        candidates: list[tuple[int, str, list[str]]] = []
        for rank, (cif, confidence) in enumerate(fold.samples):
            try:
                body, mols = _render_complex(
                    fold.spec,
                    cif=cif,
                    confidence=confidence,
                    author_code=author_code,
                    method_lines=method_lines,
                )
            except Exception as exc:  # a distorted sample must not sink the complex
                failures.append(f"sample {cif.name}: {type(exc).__name__}: {exc}")
                continue
            result = validate_lg_text(body, max_models=1)
            if not result.ok:
                failures.append(
                    f"sample {cif.name}: "
                    + "; ".join(f"line {i.line_no}: {i.message}" for i in result.errors)
                )
                continue
            flags = _pose_flags(
                fold.spec,
                body=body,
                mols=mols,
                work_dir=work_dir / fold.spec.casp_id / f"pb_{rank}",
                posebusters_gate=posebusters_gate,
            )
            candidates.append((rank, body, flags))
            if not flags:
                break
        if not candidates:
            invalid.append((name, failures))
            continue
        rank, body, flags = next((c for c in candidates if not c[2]), candidates[0])
        (models_dir / name).write_text(body, encoding="utf-8")
        written.append(name)
        if rank:
            fallbacks.append((name, rank))
        if flags:
            pose_flags[name] = flags

    return Stage2Report(
        target_id=target_id,
        group=group,
        models_dir=models_dir,
        written=written,
        unresolved=unresolved,
        invalid=invalid,
        fallbacks=fallbacks,
        pose_flags=pose_flags,
    )


def _render_complex(
    spec: ComplexSpec,
    *,
    cif: Path,
    confidence: dict[str, object],
    author_code: str,
    method_lines: list[str],
) -> tuple[str, dict[int, Chem.Mol]]:
    """Split one cofold sample and render it as a standalone multi-ligand LG body."""
    complex_ = extract_cofolded_complex(
        cif,
        entries=[(entry.mdl_id, entry.smiles) for entry in spec.entries],
    )
    mols = dict(complex_.ligands)
    poses = tuple(
        LigandPose(
            ligand_index=entry.mdl_id,
            ligand_name=entry.name,
            mol=mols[entry.mdl_id],
            lscore=_ligand_lscore(confidence, entry.mdl_id),
        )
        for entry in spec.entries
    )
    body = serialize_lg_pose_file(
        LgPoseFile(
            target_record=spec.casp_id,
            author_code=author_code,
            method_lines=method_lines,
            receptor_pdb=complex_.receptor_pdb,
            ligands=poses,
        )
    )
    return body, mols


def _pose_flags(
    spec: ComplexSpec,
    *,
    body: str,
    mols: dict[int, Chem.Mol],
    work_dir: Path,
    posebusters_gate: bool,
) -> list[str]:
    """Every defect this rendered complex still carries; empty means clean."""
    flags: list[str] = []
    flags.extend(_stereo_flags(spec, mols))
    flags.extend(_copy_separation_flags(spec, mols))
    flags.extend(_cofactor_clash_flags(spec, mols))
    if posebusters_gate:
        flags.extend(_posebusters_flags(spec, body=body, mols=mols, work_dir=work_dir))
    return flags


def _stereo_flags(spec: ComplexSpec, mols: dict[int, Chem.Mol]) -> list[str]:
    """Copies whose 3D-derived stereochemistry contradicts the published SMILES.

    Roughly half of cofolder poses come out as the mirror image of the requested
    ligand; a mirrored pose is scored as wrong, so it never reaches submission
    while another diffusion sample might be right.
    """
    flags: list[str] = []
    by_smiles: dict[str, list[LigandEntry]] = {}
    for entry in spec.entries:
        by_smiles.setdefault(entry.smiles, []).append(entry)
    for smiles, entries in by_smiles.items():
        if Chem.MolFromSmiles(smiles).GetNumAtoms() == 1:
            continue
        verdicts = check_poses([(str(e.mdl_id), mols[e.mdl_id]) for e in entries], smiles)
        for mdl_id in sorted(rejected_pose_ids(verdicts), key=int):
            flags.append(f"stereo_mismatch:ligand_{mdl_id}")
    return flags


def _copy_separation_flags(spec: ComplexSpec, mols: dict[int, Chem.Mol]) -> list[str]:
    """Pairs of copies that landed on the same site instead of distinct ones."""
    flags: list[str] = []
    groups: dict[str, list[LigandEntry]] = {}
    for entry in spec.entries:
        groups.setdefault(entry.name, []).append(entry)
    for entries in groups.values():
        if len(entries) < 2:
            continue
        for i, first in enumerate(entries):
            for second in entries[i + 1 :]:
                a, b = mols[first.mdl_id], mols[second.mdl_id]
                if _centroid_distance(a, b) < MIN_COPY_CENTROID_A:
                    flags.append(f"copies_collapsed:{first.mdl_id}+{second.mdl_id}")
                elif _min_contact(a, b) < MIN_COPY_CONTACT_A:
                    flags.append(f"copies_interpenetrate:{first.mdl_id}+{second.mdl_id}")
    return flags


def _cofactor_clash_flags(spec: ComplexSpec, mols: dict[int, Chem.Mol]) -> list[str]:
    """Binders driven into the cofactor rather than alongside it.

    PoseBusters runs against the receptor only, and the copy-separation check
    compares copies of the same fragment, so nothing else looks at the binder
    against the cofactor the organizers told us to include. On L02 that gap let
    a fragment sit 2.0 A from SFG when other diffusion samples of the same
    complex placed it at 2.7-3.2 A for a confidence difference of 0.003.
    """
    flags: list[str] = []
    for cofactor in spec.cofactors:
        cofactor_mol = mols[cofactor.mdl_id]
        if cofactor_mol.GetNumAtoms() == 1:  # a coordinated metal, not a clash
            continue
        for entry in spec.entries:
            if entry.is_cofactor:
                continue
            if _min_contact(mols[entry.mdl_id], cofactor_mol) < MIN_COFACTOR_CONTACT_A:
                flags.append(f"cofactor_clash:{entry.mdl_id}+{cofactor.mdl_id}")
    return flags


def _heavy_coords(mol: Chem.Mol) -> list[tuple[float, float, float]]:
    conf = mol.GetConformer(0)
    return [
        (
            conf.GetAtomPosition(atom.GetIdx()).x,
            conf.GetAtomPosition(atom.GetIdx()).y,
            conf.GetAtomPosition(atom.GetIdx()).z,
        )
        for atom in mol.GetAtoms()  # type: ignore[no-untyped-call]
        if atom.GetAtomicNum() > 1
    ]


def _centroid_distance(first: Chem.Mol, second: Chem.Mol) -> float:
    a, b = _heavy_coords(first), _heavy_coords(second)
    if not a or not b:
        return math.inf
    ca = [sum(axis) / len(a) for axis in zip(*a, strict=True)]
    cb = [sum(axis) / len(b) for axis in zip(*b, strict=True)]
    return math.dist(ca, cb)


def _min_contact(first: Chem.Mol, second: Chem.Mol) -> float:
    a, b = _heavy_coords(first), _heavy_coords(second)
    if not a or not b:
        return math.inf
    return min(math.dist(p, q) for p in a for q in b)


_LIGAND_BLOCK_RE = re.compile(
    r"^LIGAND (?P<id>\d+) \S+\n(?:LSCORE [0-9.]+\n)?(?P<mdl>.*?^M  END\n)",
    re.S | re.M,
)


def _posebusters_flags(
    spec: ComplexSpec, *, body: str, mols: dict[int, Chem.Mol], work_dir: Path
) -> list[str]:
    """PoseBusters checks the rendered complex fails, per multi-atom ligand copy.

    Run on the rendered body rather than the extracted Mol because the LG writer
    adds explicit hydrogens with generated coordinates, and those H's are part of
    what gets submitted — a clash they introduce is a real defect. Single-atom
    ions are skipped: PoseBusters' geometry checks are undefined for them.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    receptor = work_dir / "receptor.pdb"
    receptor.write_text(
        "\n".join(line for line in body.splitlines() if line.startswith(("ATOM", "TER")))
        + "\nEND\n",
        encoding="utf-8",
    )
    blocks = {int(m.group("id")): m.group("mdl") for m in _LIGAND_BLOCK_RE.finditer(body)}
    jobs: list[tuple[str, Path]] = []
    flags: list[str] = []
    for entry in spec.entries:
        if mols[entry.mdl_id].GetNumAtoms() == 1:
            continue
        block = blocks.get(entry.mdl_id)
        if block is None:
            flags.append(f"no_ligand_block:ligand_{entry.mdl_id}")
            continue
        mol = Chem.MolFromMolBlock(block, removeHs=False)
        if mol is None:
            flags.append(f"unreadable_mdl:ligand_{entry.mdl_id}")
            continue
        sdf = work_dir / f"ligand_{entry.mdl_id}.sdf"
        writer = Chem.SDWriter(str(sdf))
        writer.write(mol)
        writer.close()
        jobs.append((f"ligand_{entry.mdl_id}", sdf))
    if not jobs:
        return flags
    for report in run_posebusters(receptor_pdb=receptor, ligand_sdfs=jobs):
        for check in sorted(k for k, v in report.raw.items() if v is False):
            flags.append(f"{check}:{report.pose_id}")
    return flags


def pack_tarball(models_dir: Path, out_path: Path) -> Path:
    """Tar+gzip ``models_dir`` as ``./<name>`` — the layout the gateway asks for."""
    members = sorted(p for p in models_dir.iterdir() if p.is_file())
    if not members:
        raise ValueError(f"no models to pack under {models_dir}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_path, "w:gz") as tar:
        for member in members:
            tar.add(member, arcname=f"./{models_dir.name}/{member.name}")
    return out_path


__all__ = [
    "ComplexFold",
    "Stage2Report",
    "build_stage2_models",
    "canonical_key",
    "model_name",
    "pack_tarball",
    "resolve_folds",
]
