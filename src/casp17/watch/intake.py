"""Fetch official target inputs and build a target.yaml.

The CASP server exposes three plain-text views per target:
``target.cgi?target=<name>&view={sequence,smiles,template}``. We pull all three
verbatim with ``urllib`` (never an LLM extractor — a single transcription typo
once got T2383 rejected) and assemble a validated :class:`Target`.

Format traps baked in here (see project memory):
- RNA/DNA chains use the official FASTA chain id from the header (``0`` for RNA).
- ``LIGAND`` index/name must equal the SMILES file's ID/Name columns verbatim.
- molecule_type is detected per chain from the residue alphabet, with the target
  name prefix and class as a prior.
"""

from __future__ import annotations

import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from casp17.io.target import Ligand, MoleculeType, ProteinChain, Target

_VIEW_URL = "https://predictioncenter.org/casp17/target.cgi?target={name}&view={view}"

_RNA_SET = set("ACGUN")
_DNA_SET = set("ACGTN")


@dataclass(frozen=True)
class FetchedTarget:
    """Raw text of the three official views plus the assembled Target."""

    name: str
    sequence_text: str
    smiles_text: str
    template_text: str
    target: Target


def _fetch_view(name: str, view: str, *, timeout: float = 30.0) -> str:
    url = _VIEW_URL.format(name=name, view=view)
    req = urllib.request.Request(url, headers={"User-Agent": "casp17-watch/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return str(resp.read().decode("utf-8", errors="replace"))


def detect_molecule_type(
    sequence: str, *, prefix: str, is_nucleic: bool
) -> MoleculeType:
    """Pick protein/rna/dna from the residue alphabet plus name/class priors."""
    letters = set(sequence.upper())
    nucleic = is_nucleic or prefix in {"R", "D", "M"}
    if letters <= _RNA_SET and "U" in letters:
        return "rna"
    if nucleic and letters <= _DNA_SET and "T" in letters and "U" not in letters:
        return "dna"
    if nucleic and letters <= _RNA_SET:
        # all-purine/pyrimidine RNA with no U observed (short stretch)
        return "rna"
    return "protein"


def parse_sequence_file(text: str) -> list[tuple[str, str]]:
    """Parse the CASP sequence view into ``(chain_id, sequence)`` records.

    The header line is ``>NAME <chain_id> <n> residues...``; the chain id is the
    second whitespace token when it is short, else chains are lettered A, B, ...
    """
    records: list[tuple[str, str]] = []
    header: str | None = None
    seq_lines: list[str] = []

    def flush() -> None:
        if header is None:
            return
        tokens = header[1:].split()
        # ">NAME <chain_id> <n> residues..." — chain id is the second token when
        # it is a short id (letter or digit), not the residue count.
        chain_id = tokens[1] if len(tokens) >= 2 and len(tokens[1]) <= 2 else ""
        records.append((chain_id, "".join(seq_lines)))

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            flush()
            header = line
            seq_lines = []
        elif header is not None:
            # strip any trailing markup the strip step left behind
            seq_lines.append(line.replace("|", "").strip())
    flush()

    # A header token that repeats across records is a complex name, not a chain
    # id (e.g. M2415 "U1 snRNP" tags every subunit "U1"). Real per-chain ids are
    # distinct, so drop any candidate that is not unique and letter those chains.
    seen: dict[str, int] = {}
    for chain_id, _ in records:
        if chain_id:
            seen[chain_id] = seen.get(chain_id, 0) + 1
    dupes = {cid for cid, n in seen.items() if n > 1}

    # assign letters where the header carried no usable chain id
    out: list[tuple[str, str]] = []
    next_letter = ord("A")
    for chain_id, seq in records:
        if not seq:
            continue
        if not chain_id or chain_id in dupes:
            chain_id = chr(next_letter)
            next_letter += 1
        out.append((chain_id, seq))
    return out


def parse_template_chain_ids(text: str) -> list[str]:
    """Distinct polymer chain ids from the template.pdb, in first-seen order.

    The template carries CASP's authoritative chain labels (PDB column 22).
    Only ATOM records are considered — HETATM chains are the ligand, which the
    pipeline tracks separately via the SMILES view. This is the source of truth
    for chain ids when the sequence header omits them (e.g. M2415, whose header
    tags every subunit with the complex name "U1").
    """
    out: list[str] = []
    seen: set[str] = set()
    for line in text.splitlines():
        if not line.startswith("ATOM"):
            continue
        if len(line) < 22:
            continue
        cid = line[21].strip()
        if cid and cid not in seen:
            seen.add(cid)
            out.append(cid)
    return out


def parse_smiles_file(text: str) -> list[tuple[int, str, str]]:
    """Parse the tab-separated SMILES view into ``(index, name, smiles)`` rows.

    Three incompatible schemas are served by the same view:

    - regular targets: ``ID<TAB>Name<TAB>SMILES<TAB>Task`` with an integer ID
    - ligand-series phase 1: ``CASP_ID<TAB>Canonical_smiles`` with a string ID
      such as ``L010001`` and no Name column
    - ligand-series phase 2: ``CASP ID,canonical_smiles,binding`` — comma
      separated, header spelled with a space, plus the revealed binder flag

    The series schema is detected from the header, since its rows are otherwise
    indistinguishable from malformed regular rows (that mismatch silently
    produced zero ligands for L01/L02).
    """
    delimiter = _series_delimiter(text)
    if delimiter is not None:
        return _parse_series_smiles(text, delimiter)
    rows: list[tuple[int, str, str]] = []
    for line in text.splitlines():
        line = line.rstrip()
        if not line:
            continue
        cols = line.split("\t")
        if len(cols) < 3:
            continue
        if cols[0].strip().lower() == "id":  # header
            continue
        try:
            idx = int(cols[0].strip())
        except ValueError:
            continue
        rows.append((idx, cols[1].strip(), cols[2].strip()))
    return rows


def _is_series_id_header(field: str) -> bool:
    return field.strip().lower().replace(" ", "_") == "casp_id"


def _series_delimiter(text: str) -> str | None:
    """Return the column separator when the view uses a ligand-series schema.

    Phase 1 served tabs, phase 2 serves commas; both label the first column
    ``CASP_ID`` / ``CASP ID``. Returns ``None`` for the regular-target schema.
    """
    for line in text.splitlines():
        if not line.strip():
            continue
        for delimiter in ("\t", ","):
            if _is_series_id_header(line.split(delimiter)[0]):
                return delimiter
        return None
    return None


def _parse_series_smiles(text: str, delimiter: str) -> list[tuple[int, str, str]]:
    """Parse ligand-series rows; the CASP ID doubles as the ligand name."""
    rows: list[tuple[int, str, str]] = []
    for line in text.splitlines():
        line = line.rstrip()
        if not line:
            continue
        cols = line.split(delimiter)
        if len(cols) < 2:
            continue
        lig_id, smiles = cols[0].strip(), cols[1].strip()
        if not lig_id or not smiles or _is_series_id_header(lig_id):
            continue
        rows.append((len(rows), lig_id, smiles))
    return rows


def parse_series_binding(text: str) -> dict[str, bool]:
    """Map ligand id to its revealed phase-2 binding answer.

    Empty when the view carries no ``binding`` column (phase 1, or a regular
    target). Callers must treat an empty mapping as "answers not released yet"
    rather than "nothing binds".
    """
    delimiter = _series_delimiter(text)
    if delimiter is None:
        return {}
    answers: dict[str, bool] = {}
    header_seen = False
    binding_col: int | None = None
    for line in text.splitlines():
        line = line.rstrip()
        if not line:
            continue
        cols = [c.strip() for c in line.split(delimiter)]
        if not header_seen and _is_series_id_header(cols[0]):
            header_seen = True
            for idx, name in enumerate(cols):
                if name.lower() == "binding":
                    binding_col = idx
            if binding_col is None:
                return {}
            continue
        if binding_col is None or len(cols) <= binding_col or not cols[0]:
            continue
        answers[cols[0]] = cols[binding_col].upper() == "TRUE"
    return answers


def build_target(
    name: str,
    sequence_text: str,
    smiles_text: str,
    *,
    is_nucleic: bool,
    template_text: str | None = None,
    chain_copies: dict[str, int] | None = None,
) -> Target:
    """Assemble a validated :class:`Target` from the fetched views.

    ``chain_copies`` comes from the target-list stoichiometry cell (``A2`` for a
    homodimer). The sequence view lists each distinct subunit once, so without it
    every oligomer would be modelled as a monomer.
    """
    prefix = name[0] if name else ""
    seq_records = parse_sequence_file(sequence_text)
    if not seq_records:
        raise ValueError(f"{name}: no sequence records parsed")

    # Prefer the template's authoritative chain ids when they line up 1:1 with
    # the sequence records (same subunit order). Falls back to header-derived ids
    # otherwise, so single-chain / normal multi-chain targets are unaffected.
    if template_text is not None:
        tpl_ids = parse_template_chain_ids(template_text)
        if len(tpl_ids) == len(seq_records):
            seq_records = [
                (tid, seq)
                for tid, (_, seq) in zip(tpl_ids, seq_records, strict=True)
            ]
    copies_for = _resolve_copies(seq_records, chain_copies)
    chains = [
        ProteinChain(
            chain_id=chain_id,
            sequence=seq,
            copies=copies_for(position, chain_id),
            molecule_type=detect_molecule_type(
                seq, prefix=prefix, is_nucleic=is_nucleic
            ),
        )
        for position, (chain_id, seq) in enumerate(seq_records)
    ]
    smi_rows = parse_smiles_file(smiles_text)
    if not smi_rows:
        raise ValueError(f"{name}: no ligand rows parsed from SMILES view")
    ligands = [
        Ligand(index=idx, name=lig_name, smiles=smiles)
        for idx, lig_name, smiles in smi_rows
    ]
    return Target(
        target_id=name,
        chains=chains,
        ligands=ligands,
        notes=f"Auto-intake via `casp17 watch` from the official CASP17 views for {name}.",
    )


def _resolve_copies(
    seq_records: list[tuple[str, str]], chain_copies: dict[str, int] | None
) -> Callable[[int, str], int]:
    """Return a ``(position, chain_id) -> copies`` lookup for the parsed chains.

    Stoichiometry labels usually match the sequence chain ids, but template-derived
    ids can differ (RNA uses ``0``). Fall back to subunit order when the label sets
    disagree, and to 1 copy when the counts do not line up at all.
    """
    if not chain_copies:
        return lambda _position, _chain_id: 1
    ids = [cid for cid, _ in seq_records]
    if set(chain_copies) == set(ids):
        return lambda _position, chain_id: chain_copies[chain_id]
    if len(chain_copies) == len(ids):
        ordered = [chain_copies[k] for k in sorted(chain_copies)]
        return lambda position, _chain_id: ordered[position]
    return lambda _position, _chain_id: 1


def _target_to_yaml(target: Target) -> str:
    lines = [f"# Auto-generated by `casp17 watch` for {target.target_id}.", ""]
    lines.append(f"target_id: {target.target_id}")
    lines.append("")
    lines.append("chains:")
    for ch in target.chains:
        # Quote the chain id: RNA targets use "0", which YAML would parse as int.
        lines.append(f'  - chain_id: "{ch.chain_id}"')
        lines.append(f"    copies: {ch.copies}")
        lines.append(f"    molecule_type: {ch.molecule_type}")
        lines.append("    sequence: |")
        lines.append(f"      {ch.sequence}")
    lines.append("")
    lines.append("ligands:")
    for lig in target.ligands:
        lines.append(f"  - index: {lig.index}")
        lines.append(f"    name: {lig.name}")
        lines.append(f'    smiles: "{lig.smiles}"')
    lines.append("")
    lines.append("affinity:")
    lines.append("  required: false")
    lines.append("  unit: aa")
    lines.append("")
    lines.append("notes: |")
    lines.append(f"  {target.notes}")
    lines.append("")
    return "\n".join(lines)


def fetch_target(
    name: str,
    out_dir: Path,
    *,
    is_nucleic: bool = False,
    timeout: float = 30.0,
    chain_copies: dict[str, int] | None = None,
) -> FetchedTarget:
    """Fetch all three views, write target.yaml + template.pdb, return the bundle."""
    sequence_text = _fetch_view(name, "sequence", timeout=timeout)
    smiles_text = _fetch_view(name, "smiles", timeout=timeout)
    template_text = _fetch_view(name, "template", timeout=timeout)

    target = build_target(
        name,
        sequence_text,
        smiles_text,
        is_nucleic=is_nucleic,
        template_text=template_text,
        chain_copies=chain_copies,
    )

    target_dir = out_dir / name
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "target.yaml").write_text(_target_to_yaml(target), encoding="utf-8")
    (target_dir / "template.pdb").write_text(template_text, encoding="utf-8")

    return FetchedTarget(
        name=name,
        sequence_text=sequence_text,
        smiles_text=smiles_text,
        template_text=template_text,
        target=target,
    )
