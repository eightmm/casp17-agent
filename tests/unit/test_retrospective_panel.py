"""Tests for casp17.retrospective.panel."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from casp17.retrospective.panel import (
    PanelComparison,
    PanelTarget,
    load_panel,
    summarize_comparisons,
)


def _write_panel(tmp_path: Path, body: dict[str, object]) -> Path:
    out = tmp_path / "panel.yaml"
    out.write_text(yaml.safe_dump(body), encoding="utf-8")
    return out


def test_load_empty_panel(tmp_path: Path) -> None:
    path = _write_panel(tmp_path, {"targets": []})
    panel = load_panel(path)
    assert panel.targets == ()


def test_load_panel_resolves_relative_paths(tmp_path: Path) -> None:
    target_yaml = tmp_path / "T1" / "target.yaml"
    truth = tmp_path / "T1" / "truth.sdf"
    target_yaml.parent.mkdir()
    target_yaml.write_text("# stub", encoding="utf-8")
    truth.write_text("# stub", encoding="utf-8")

    path = _write_panel(
        tmp_path,
        {
            "targets": [
                {
                    "target_id": "T1",
                    "category": "covalent",
                    "target_yaml": "T1/target.yaml",
                    "truth_sdf": "T1/truth.sdf",
                    "rmsd_pass_threshold_a": 2.0,
                }
            ]
        },
    )
    panel = load_panel(path)
    assert len(panel.targets) == 1
    t = panel.targets[0]
    assert t.target_id == "T1"
    assert t.category == "covalent"
    assert t.target_yaml.is_file()
    assert t.truth_sdf.is_file()
    assert t.rmsd_pass_threshold_a == 2.0


def test_load_panel_rejects_invalid_category(tmp_path: Path) -> None:
    path = _write_panel(
        tmp_path,
        {
            "targets": [
                {
                    "target_id": "T1",
                    "category": "not_a_real_category",
                    "target_yaml": "x.yaml",
                    "truth_sdf": "y.sdf",
                }
            ]
        },
    )
    with pytest.raises(ValueError, match="invalid category"):
        load_panel(path)


def test_filter_panel_by_category(tmp_path: Path) -> None:
    base = tmp_path
    (base / "x.yaml").write_text("", encoding="utf-8")
    (base / "y.sdf").write_text("", encoding="utf-8")
    path = _write_panel(
        tmp_path,
        {
            "targets": [
                {"target_id": "A", "category": "standard",
                 "target_yaml": "x.yaml", "truth_sdf": "y.sdf"},
                {"target_id": "B", "category": "covalent",
                 "target_yaml": "x.yaml", "truth_sdf": "y.sdf"},
            ]
        },
    )
    panel = load_panel(path)
    only_covalent = panel.filter(category="covalent")
    assert {t.target_id for t in only_covalent.targets} == {"B"}


def test_summarize_comparisons_aggregates_by_category() -> None:
    def _t(tid: str, cat: str, threshold: float = 2.0) -> PanelTarget:
        return PanelTarget(
            target_id=tid,
            category=cat,  # type: ignore[arg-type]
            target_yaml=Path("/tmp/x.yaml"),
            truth_sdf=Path("/tmp/y.sdf"),
            rmsd_pass_threshold_a=threshold,
        )

    rows = [
        PanelComparison(target=_t("A", "covalent"), best_rmsd_a=1.5, n_models=3, passed=True),
        PanelComparison(target=_t("B", "covalent"), best_rmsd_a=4.0, n_models=3, passed=False),
        PanelComparison(target=_t("C", "metallo"), best_rmsd_a=1.0, n_models=2, passed=True),
    ]
    summary = summarize_comparisons(rows)
    assert summary["n_total"] == 3
    assert summary["n_passed"] == 2
    by_cat = summary["by_category"]
    assert by_cat["covalent"]["n_passed"] == 1
    assert by_cat["metallo"]["n_passed"] == 1
