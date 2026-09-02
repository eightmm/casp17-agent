"""Repo-wide diagnostic: walk the install matrix and report status.

`casp17 doctor` is the single source of truth for "is the self-contained tree
ready to run?". It checks binaries (under external/bin/), per-tool venvs
(external/.venvs/<tool>/), template DBs (data/templates/), and per-target run
trees. It returns 0 on full readiness, 1 if any required component is missing.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from casp17.runtime.env import (
    have_bin,
    repo_root,
    templates_dir,
    tool_version,
    venv_python,
)


class Status(StrEnum):
    OK = "OK"
    MISSING = "MISSING"
    OPTIONAL = "OPTIONAL"  # not required for the current pipeline phase


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: Status
    detail: str
    required: bool


# Binaries that the wired wrappers need today. Tools added later should be added
# to the matrix when their wrapper lands.
_BIN_CHECKS: tuple[tuple[str, bool, str], ...] = (
    # (tool, required_for_phase_1, version_arg)
    ("mmseqs", False, "version"),
    ("foldseek", False, "version"),
    ("vina", False, "--version"),
    ("autodock_gpu", False, "--version"),
    ("prank", False, "version"),
    ("gnina", False, "--version"),
    ("jackhmmer", False, "-h"),
)

_VENV_CHECKS: tuple[tuple[str, bool], ...] = (
    # (tool, required_for_phase_1)
    ("boltz", False),
    ("alphafold3", False),
    ("chai1", False),
    ("protenix", False),
    ("diffdock", False),
    ("pred", False),
)

_TEMPLATE_DB_CHECKS: tuple[tuple[str, bool], ...] = (
    # (path_under_data_templates, required_for_phase_1)
    ("ccd_fp.parquet", False),
    ("pdb_ligand.sqlite", False),
    ("pdb_seq.mmseqs2", False),
    ("pdb_struct.foldseek", False),
    ("ccd_atoms.sqlite", False),
    ("pdb_dates.json", False),
)


def _check_binary(tool: str, version_arg: str, required: bool) -> CheckResult:
    if not have_bin(tool):
        return CheckResult(
            name=f"bin/{tool}",
            status=Status.MISSING if required else Status.OPTIONAL,
            detail=f"install via scripts/install/{tool}.sh (or set CASP17_{tool.upper()}_BIN)",
            required=required,
        )
    version = tool_version(tool, version_arg=version_arg) or "unknown"
    return CheckResult(
        name=f"bin/{tool}",
        status=Status.OK,
        detail=version,
        required=required,
    )


def _check_venv(tool: str, required: bool) -> CheckResult:
    py = venv_python(tool)
    if not py.is_file():
        return CheckResult(
            name=f"venv/{tool}",
            status=Status.MISSING if required else Status.OPTIONAL,
            detail=f"missing {py.relative_to(repo_root())}; run scripts/install/{tool}.sh",
            required=required,
        )
    return CheckResult(
        name=f"venv/{tool}",
        status=Status.OK,
        detail=str(py.relative_to(repo_root())),
        required=required,
    )


def _check_ccd_sqlite() -> CheckResult:
    """Verify ccd_atoms.sqlite has the expected ~50k entries."""
    import sqlite3

    path = templates_dir() / "ccd_atoms.sqlite"
    if not path.is_file():
        return CheckResult(
            name="asset/ccd_atoms_sqlite",
            status=Status.OPTIONAL,
            detail=f"missing {path.relative_to(repo_root())}; "
            "run scripts/build_ccd_index.py for sub-second CCD lookup.",
            required=False,
        )
    try:
        conn = sqlite3.connect(path)
        n = conn.execute("SELECT COUNT(*) FROM ccd_atoms").fetchone()[0]
        conn.close()
    except sqlite3.DatabaseError as exc:
        return CheckResult(
            name="asset/ccd_atoms_sqlite",
            status=Status.MISSING,
            detail=f"corrupt SQLite: {exc}",
            required=False,
        )
    return CheckResult(
        name="asset/ccd_atoms_sqlite",
        status=Status.OK,
        detail=f"{n} CCD entries cached",
        required=False,
    )


def _check_pdb_dates() -> CheckResult:
    import json as _json

    path = templates_dir() / "pdb_dates.json"
    if not path.is_file():
        return CheckResult(
            name="asset/pdb_dates_json",
            status=Status.OPTIONAL,
            detail=f"missing {path.relative_to(repo_root())}; "
            "run scripts/build_pdb_date_index.py for quarantine backfill.",
            required=False,
        )
    try:
        body = _json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return CheckResult(
            name="asset/pdb_dates_json",
            status=Status.MISSING,
            detail=f"unparseable: {exc}",
            required=False,
        )
    return CheckResult(
        name="asset/pdb_dates_json",
        status=Status.OK,
        detail=f"{len(body)} PDB dates indexed",
        required=False,
    )


def _check_retrospective_panel() -> CheckResult:
    panel_path = repo_root() / "data" / "retrospective" / "panel.yaml"
    if not panel_path.is_file():
        return CheckResult(
            name="asset/retrospective_panel",
            status=Status.OPTIONAL,
            detail=f"missing {panel_path.relative_to(repo_root())}",
            required=False,
        )
    try:
        from casp17.retrospective.panel import load_panel

        panel = load_panel(panel_path)
    except Exception as exc:
        return CheckResult(
            name="asset/retrospective_panel",
            status=Status.MISSING,
            detail=f"unparseable: {exc}",
            required=False,
        )
    n = len(panel.targets)
    if n == 0:
        return CheckResult(
            name="asset/retrospective_panel",
            status=Status.OPTIONAL,
            detail="0 targets staged (populate panel.yaml to enable regression checks)",
            required=False,
        )
    cats = sorted({t.category for t in panel.targets})
    return CheckResult(
        name="asset/retrospective_panel",
        status=Status.OK,
        detail=f"{n} targets across {len(cats)} categories: {','.join(cats)}",
        required=False,
    )


def _check_db(name: str, required: bool) -> CheckResult:
    """An MMseqs2 / Foldseek DB lives as a file *prefix*, not a directory.

    We accept any of: a regular file at ``<prefix>``, a sibling
    ``<prefix>.dbtype`` (the canonical mmseqs/foldseek marker), or — for sqlite
    / parquet artefacts — the file itself.
    """
    path = templates_dir() / name
    if path.is_file() or path.is_dir() or (path.parent / (path.name + ".dbtype")).is_file():
        ok = True
    else:
        ok = False
    if not ok:
        return CheckResult(
            name=f"db/{name}",
            status=Status.MISSING if required else Status.OPTIONAL,
            detail=f"missing data/templates/{name}; build per docs/setup.md",
            required=required,
        )
    return CheckResult(
        name=f"db/{name}",
        status=Status.OK,
        detail=str(path.relative_to(repo_root())),
        required=required,
    )


def _check_repo_skeleton() -> list[CheckResult]:
    """Sanity-check the directory skeleton that the self-contained policy requires."""
    out: list[CheckResult] = []
    root = repo_root()
    for sub in (
        "external/bin",
        "external/.venvs",
        "external/weights",
        "external/cache",
        "external/src",
        "data/templates",
        "data/templates/_raw",
        "data/templates/_build",
        "runs",
        "submissions",
    ):
        path = root / sub
        if not path.is_dir():
            out.append(
                CheckResult(
                    name=f"skel/{sub}",
                    status=Status.MISSING,
                    detail=f"create {path}",
                    required=True,
                )
            )
        else:
            out.append(
                CheckResult(
                    name=f"skel/{sub}",
                    status=Status.OK,
                    detail="present",
                    required=True,
                )
            )
    return out


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(repo_root()))
    except ValueError:
        return str(path)


def _check_runs(runs_root: Path) -> list[CheckResult]:
    if not runs_root.is_dir():
        return []
    out: list[CheckResult] = []
    for child in sorted(runs_root.iterdir()):
        if not child.is_dir():
            continue
        manifest = child / "manifest.json"
        if not manifest.is_file():
            out.append(
                CheckResult(
                    name=f"run/{child.name}",
                    status=Status.MISSING,
                    detail="manifest.json missing",
                    required=False,
                )
            )
            continue
        out.append(
            CheckResult(
                name=f"run/{child.name}",
                status=Status.OK,
                detail=_display_path(manifest),
                required=False,
            )
        )
    return out


def run_doctor(*, runs_root: Path | None = None) -> list[CheckResult]:
    """Run all checks and return the merged result list."""
    results: list[CheckResult] = []
    results.extend(_check_repo_skeleton())
    for tool, required, varg in _BIN_CHECKS:
        results.append(_check_binary(tool, varg, required))
    for tool, required in _VENV_CHECKS:
        results.append(_check_venv(tool, required))
    for db, required in _TEMPLATE_DB_CHECKS:
        results.append(_check_db(db, required))
    results.append(_check_ccd_sqlite())
    results.append(_check_pdb_dates())
    results.append(_check_retrospective_panel())
    if runs_root is not None:
        results.extend(_check_runs(runs_root))
    return results


def exit_code(results: list[CheckResult]) -> int:
    """Return 1 if any required check is MISSING, else 0."""
    for r in results:
        if r.required and r.status == Status.MISSING:
            return 1
    return 0
