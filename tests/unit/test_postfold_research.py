"""Tests for the post-fold research extension of validate-results (ADR-0001).

Covers: verdict.json back-compat + new advisory fields, research.json wiring
into the validation prompt (present + graceful absence), and the reconcile
inbox surfacing the re-run recommendation.
"""

from __future__ import annotations

import json
from pathlib import Path

from casp17.research import validate
from casp17.watch import notify

_OLD_VERDICT = {
    "target": "T_TEST",
    "verdict": "warn",
    "confidence": "low",
    "checks": {
        "binding_site_consistency": {"status": "warn", "note": "shifted"},
        "pose_geometry_plausibility": {"status": "pass", "note": "ok"},
    },
    "reference_structures": ["PDB:4YJI"],
    "reasons": ["no exact holo complex"],
}

_NEW_VERDICT = {
    **_OLD_VERDICT,
    "catalytic_proximity": {"status": "pass", "residue": "SER157", "distance_a": 3.8, "note": "close"},
    "covalent_geometry": {"status": "warn", "warhead_to_nucleophile_a": 3.1, "note": "docked non-covalent"},
    "pocket_recommendation": {"on_functional_site": True, "note": "on site", "suggested_center_a": None},
    "rerun_recommendation": {"should_rerun": True, "actions": ["enable_reactive_docking"]},
}


def _write_verdict(root: Path, target: str, body: dict) -> None:
    vdir = root / "runs" / target / "validation"
    vdir.mkdir(parents=True, exist_ok=True)
    (vdir / "verdict.json").write_text(json.dumps(body), encoding="utf-8")


def test_read_verdict_accepts_old_schema(tmp_path: Path) -> None:
    _write_verdict(tmp_path, "T_TEST", _OLD_VERDICT)
    got = validate.read_verdict("T_TEST", root=tmp_path)
    assert got is not None
    assert got["verdict"] == "warn"
    # Old verdicts have none of the new advisory fields — that must be fine.
    assert "rerun_recommendation" not in got


def test_read_verdict_passes_through_new_fields(tmp_path: Path) -> None:
    _write_verdict(tmp_path, "T_TEST", _NEW_VERDICT)
    got = validate.read_verdict("T_TEST", root=tmp_path)
    assert got is not None
    assert got["catalytic_proximity"]["residue"] == "SER157"
    assert got["rerun_recommendation"]["should_rerun"] is True


def test_read_verdict_rejects_bad_verdict_enum(tmp_path: Path) -> None:
    bad = {**_OLD_VERDICT, "verdict": "maybe"}
    _write_verdict(tmp_path, "T_TEST", bad)
    assert validate.read_verdict("T_TEST", root=tmp_path) is None


def test_read_verdict_absent_returns_none(tmp_path: Path) -> None:
    assert validate.read_verdict("NOPE", root=tmp_path) is None


def test_build_prompt_wires_research_json_and_replaces_all_sentinels() -> None:
    # T2409 ships a real target.yaml under data/targets/, so this is offline.
    prompt, *_ = validate.build_prompt("T2409", validate.repo_root())
    assert "runs/T2409/research/research.json" in prompt
    # Every sentinel must be substituted — no leftover %%...%% markers.
    assert "%%" not in prompt


def test_notify_validation_surfaces_rerun(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox.md"
    notify.notify_validation(inbox, "T_TEST", _NEW_VERDICT, tmp_path / "report.md")
    text = inbox.read_text(encoding="utf-8")
    assert "re-run recommended" in text
    assert "enable_reactive_docking" in text


def test_notify_validation_omits_rerun_when_not_advised(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox.md"
    notify.notify_validation(inbox, "T_TEST", _OLD_VERDICT, tmp_path / "report.md")
    assert "re-run recommended" not in inbox.read_text(encoding="utf-8")
