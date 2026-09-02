"""Fail-closed readiness checks for ligand-series submission."""

from __future__ import annotations

import json
from pathlib import Path

from casp17.io.target import Target
from casp17.submit.series_preflight import preflight_series_submission, write_series_preflight


def _target(*, task: str | None) -> Target:
    return Target.model_validate(
        {
            "target_id": "L_TEST",
            "experiment": "ligand_series",
            "chains": [{"chain_id": "A", "sequence": "ACDE"}],
            "ligands": [
                {"index": 0, "name": "L0001", "smiles": "CCO", "task": task},
                {"index": 1, "name": "L0002", "smiles": "CCN", "task": task},
            ],
            "affinity": {"required": True, "unit": "lr"},
        }
    )


def test_preflight_rejects_missing_tasks_and_unknown_gateway(tmp_path: Path) -> None:
    report = preflight_series_submission(_target(task=None))
    assert not report.ready
    assert {issue.code for issue in report.issues} >= {
        "missing_task_codes",
        "gateway_contract_unknown",
        "missing_series_ranking",
    }
    out = write_series_preflight(report, tmp_path / "preflight.json")
    assert json.loads(out.read_text(encoding="utf-8"))["ready"] is False


def test_preflight_keeps_valid_inputs_blocked_until_bundle_writer_exists(tmp_path: Path) -> None:
    ranked = tmp_path / "ranked.json"
    ranked.write_text(
        json.dumps(
            {
                "target_id": "L_TEST",
                "series_ranking": [
                    {"index": 0, "casp_id": "L0001", "lr": 2},
                    {"index": 1, "casp_id": "L0002", "lr": 1},
                ],
            }
        ),
        encoding="utf-8",
    )
    provenance = tmp_path / "provenance.json"
    provenance.write_text(
        json.dumps(
            {
                "target_id": "L_TEST",
                "accepted": [
                    {"source_index": 0, "casp_id": "L0001"},
                    {"source_index": 1, "casp_id": "L0002"},
                ],
                "quarantined": [],
            }
        ),
        encoding="utf-8",
    )
    contract = tmp_path / "contract.json"
    contract.write_text(
        json.dumps(
            {
                "verified": True,
                "file_topology": "per_ligand",
                "ligand_ordinal": "zero_based",
                "a_only_requires_mdl": True,
            }
        ),
        encoding="utf-8",
    )
    report = preflight_series_submission(
        _target(task="PA"),
        ranked_json=ranked,
        provenance_json=provenance,
        gateway_contract_json=contract,
    )
    assert not report.ready
    assert {issue.code for issue in report.issues} == {"series_bundle_writer_unwired"}


def test_preflight_rejects_boolean_ligand_index(tmp_path: Path) -> None:
    ranked = tmp_path / "ranked.json"
    ranked.write_text(
        json.dumps(
            {
                "target_id": "L_TEST",
                "series_ranking": [
                    {"index": False, "casp_id": "L0001", "lr": 2},
                    {"index": True, "casp_id": "L0002", "lr": 1},
                ],
            }
        ),
        encoding="utf-8",
    )
    report = preflight_series_submission(_target(task="PA"), ranked_json=ranked)
    assert "incomplete_series_ranking" in {issue.code for issue in report.issues}
