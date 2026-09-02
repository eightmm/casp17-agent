"""Fail-closed readiness checks for CASP ligand-series submission bundles."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from casp17.io.target import Target


@dataclass(frozen=True)
class PreflightIssue:
    code: str
    message: str


@dataclass(frozen=True)
class SeriesPreflight:
    target_id: str
    ready: bool
    issues: tuple[PreflightIssue, ...]
    ligand_count: int

    def to_record(self) -> dict[str, object]:
        return {
            "target_id": self.target_id,
            "ready": self.ready,
            "ligand_count": self.ligand_count,
            "issues": [asdict(issue) for issue in self.issues],
        }


def preflight_series_submission(
    target: Target,
    *,
    ranked_json: Path | None = None,
    provenance_json: Path | None = None,
    gateway_contract_json: Path | None = None,
) -> SeriesPreflight:
    """Return explicit blockers instead of guessing CASP task/gateway semantics."""
    issues: list[PreflightIssue] = []
    if target.experiment != "ligand_series":
        issues.append(PreflightIssue("not_ligand_series", "target is not a ligand-series target"))
        return SeriesPreflight(target.target_id, False, tuple(issues), len(target.ligands))

    missing_tasks = [lig.name for lig in target.ligands if lig.task is None]
    if missing_tasks:
        issues.append(
            PreflightIssue(
                "missing_task_codes",
                f"{len(missing_tasks)} ligand task codes are unset; do not infer PA from representative YAML",
            )
        )
    if provenance_json is not None:
        _check_quarantine(target, provenance_json, issues)
    else:
        issues.append(PreflightIssue("missing_provenance", "screening provenance sidecar was not supplied"))

    if ranked_json is None:
        issues.append(PreflightIssue("missing_series_ranking", "series-ranked.json was not supplied"))
    else:
        _check_ranking(target, ranked_json, issues)

    if gateway_contract_json is None:
        issues.append(
            PreflightIssue(
                "gateway_contract_unknown",
                "Prediction Center LG gateway topology, ordinal convention, and A-only MDL rule are unverified",
            )
        )
    else:
        _check_gateway_contract(gateway_contract_json, issues)
    issues.append(
        PreflightIssue(
            "series_bundle_writer_unwired",
            "the CLI does not yet generate one validated LG file per ligand; submission remains blocked",
        )
    )
    return SeriesPreflight(target.target_id, not issues, tuple(issues), len(target.ligands))


def write_series_preflight(report: SeriesPreflight, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    body = report.to_record()
    body["sha256"] = _sha256_json(body)
    out_path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    return out_path


def _check_quarantine(target: Target, path: Path, issues: list[PreflightIssue]) -> None:
    if not path.is_file():
        issues.append(PreflightIssue("missing_provenance", f"provenance sidecar missing: {path}"))
        return
    body = json.loads(path.read_text(encoding="utf-8"))
    if body.get("target_id") != target.target_id:
        issues.append(PreflightIssue("provenance_target_mismatch", "provenance target_id does not match target"))
        return
    accepted = body.get("accepted")
    expected = {(lig.index, lig.name) for lig in target.ligands}
    observed = {
        (entry.get("source_index"), entry.get("casp_id"))
        for entry in accepted
        if isinstance(entry, dict)
    } if isinstance(accepted, list) else set()
    if observed != expected:
        issues.append(PreflightIssue("provenance_ligand_mismatch", "provenance accepted IDs do not match target"))
        return
    quarantined = body.get("quarantined", [])
    if quarantined:
        issues.append(
            PreflightIssue(
                "quarantined_ligands",
                f"{len(quarantined)} source ligands are quarantined; organizer acceptance is required before partial ranking",
            )
        )


def _check_ranking(target: Target, path: Path, issues: list[PreflightIssue]) -> None:
    if not path.is_file():
        issues.append(PreflightIssue("missing_series_ranking", f"ranking file missing: {path}"))
        return
    body = json.loads(path.read_text(encoding="utf-8"))
    if body.get("target_id") != target.target_id:
        issues.append(PreflightIssue("ranking_target_mismatch", "ranking target_id does not match target"))
        return
    rows = body.get("series_ranking")
    if not isinstance(rows, list):
        issues.append(PreflightIssue("missing_series_ranking", "ranked JSON lacks series_ranking"))
        return
    expected = {(lig.index, lig.name) for lig in target.ligands}
    found = [
        (row.get("index"), row.get("casp_id"))
        for row in rows
        if isinstance(row, dict)
    ]
    valid_found = {
        (index, casp_id)
        for index, casp_id in found
        if type(index) is int and isinstance(casp_id, str)
    }
    if valid_found != expected or len(found) != len(expected):
        issues.append(
            PreflightIssue(
                "incomplete_series_ranking",
                "ranking does not cover every target ligand ID/index pair exactly once",
            )
        )
        return
    ranks = sorted(
        int(row["lr"])
        for row in rows
        if isinstance(row, dict) and type(row.get("lr")) is int
    )
    if ranks != list(range(1, len(expected) + 1)):
        issues.append(PreflightIssue("invalid_ligand_ranks", "lr ranks must be a complete 1..N permutation"))


def _check_gateway_contract(path: Path, issues: list[PreflightIssue]) -> None:
    if not path.is_file():
        issues.append(PreflightIssue("gateway_contract_unknown", f"gateway contract missing: {path}"))
        return
    body: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    required = {"verified", "file_topology", "ligand_ordinal", "a_only_requires_mdl"}
    missing = sorted(key for key in required if key not in body)
    if missing or body.get("verified") is not True:
        issues.append(
            PreflightIssue("gateway_contract_unknown", "gateway contract is not marked verified with all required fields")
        )
        return
    if body["file_topology"] not in {"per_ligand", "combined"}:
        issues.append(PreflightIssue("gateway_contract_invalid", "file_topology must be per_ligand or combined"))
    if body["ligand_ordinal"] not in {"zero_based", "one_based"}:
        issues.append(PreflightIssue("gateway_contract_invalid", "ligand_ordinal must be zero_based or one_based"))
    if type(body["a_only_requires_mdl"]) is not bool:
        issues.append(PreflightIssue("gateway_contract_invalid", "a_only_requires_mdl must be boolean"))


def _sha256_json(body: dict[str, object]) -> str:
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


__all__ = ["PreflightIssue", "SeriesPreflight", "preflight_series_submission", "write_series_preflight"]
