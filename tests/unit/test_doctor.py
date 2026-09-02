"""Unit tests for the casp17 doctor."""

from __future__ import annotations

from pathlib import Path

from casp17.runtime.doctor import Status, exit_code, run_doctor


def test_run_doctor_returns_results() -> None:
    results = run_doctor()
    assert results, "doctor should produce at least skeleton + tool rows"
    statuses = {r.status for r in results}
    assert statuses, "every check must yield a status"


def test_skeleton_is_present_in_repo() -> None:
    results = run_doctor()
    skel = [r for r in results if r.name.startswith("skel/")]
    # Skeleton dirs are gitkeep'd, so on a fresh clone they're all OK.
    assert all(r.status == Status.OK for r in skel), [r for r in skel if r.status != Status.OK]


def test_optional_tools_dont_set_required() -> None:
    results = run_doctor()
    optional = [r for r in results if r.status == Status.OPTIONAL]
    assert all(r.required is False for r in optional)


def test_exit_code_zero_when_only_optional_missing() -> None:
    results = run_doctor()
    # In our smoke env nothing required is missing (skeleton is OK).
    assert exit_code(results) == 0


def test_run_doctor_with_runs_root_lists_targets(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    sample = runs / "L_TEST"
    sample.mkdir(parents=True)
    (sample / "manifest.json").write_text("{}", encoding="utf-8")

    results = run_doctor(runs_root=runs)
    runs_rows = [r for r in results if r.name.startswith("run/")]
    assert any(r.name == "run/L_TEST" and r.status == Status.OK for r in runs_rows)


def test_run_doctor_flags_run_without_manifest(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    sample = runs / "L_BROKEN"
    sample.mkdir(parents=True)

    results = run_doctor(runs_root=runs)
    [row] = [r for r in results if r.name == "run/L_BROKEN"]
    assert row.status == Status.MISSING


def test_doctor_includes_new_asset_checks() -> None:
    results = run_doctor()
    asset_names = {r.name for r in results if r.name.startswith("asset/")}
    assert "asset/ccd_atoms_sqlite" in asset_names
    assert "asset/pdb_dates_json" in asset_names
    assert "asset/retrospective_panel" in asset_names


def test_doctor_reports_ccd_entry_count_when_cache_built() -> None:
    """In this repo the SQLite cache is built; the row should report the count."""
    results = run_doctor()
    [row] = [r for r in results if r.name == "asset/ccd_atoms_sqlite"]
    if row.status == Status.OK:
        assert "entries cached" in row.detail
    else:
        # Build script not yet run on this checkout — accept the optional row.
        assert row.required is False


def test_doctor_reports_pdb_dates_count_when_index_built() -> None:
    results = run_doctor()
    [row] = [r for r in results if r.name == "asset/pdb_dates_json"]
    if row.status == Status.OK:
        assert "PDB dates indexed" in row.detail
    else:
        assert row.required is False
