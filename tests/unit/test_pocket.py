"""Unit tests for Stage 3c pocket detection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from casp17.dock.pocket import (
    Pocket,
    PocketCandidate,
    detect_pockets,
    load_manual_hints,
    write_pockets_json,
)


def _cand(
    source: str, x: float, y: float = 0.0, z: float = 0.0, conf: float = 1.0, label: str = ""
) -> PocketCandidate:
    return PocketCandidate(source=source, center=(x, y, z), confidence=conf, label=label)  # type: ignore[arg-type]


def test_single_template_centroid_survives() -> None:
    pockets = detect_pockets(template_centers=[_cand("template", 0, 0, 0, conf=0.8)])
    assert len(pockets) == 1
    assert pockets[0].source == "template"
    assert pockets[0].priority_rank == 0


def test_clustering_merges_close_centers_within_source() -> None:
    cands = [
        _cand("template", 0, 0, 0, conf=0.8, label="t1"),
        _cand("template", 1.5, 0, 0, conf=0.6, label="t2"),  # 1.5 Å < cutoff
        _cand("template", 10, 0, 0, conf=0.9, label="t3"),  # 10 Å away -> separate
    ]
    pockets = detect_pockets(template_centers=cands, cluster_cutoff_a=4.0)
    assert len(pockets) == 2
    sizes = sorted(len(p.members) for p in pockets)
    assert sizes == [1, 2]


def test_template_outranks_cofolding_when_close() -> None:
    pockets = detect_pockets(
        template_centers=[_cand("template", 0, 0, 0, conf=0.5)],
        cofolding_centers=[_cand("cofolding", 3, 0, 0, conf=0.9)],
        cross_source_dedupe_a=6.0,
    )
    # cofolding pocket is within 6 Å of the template -> dropped despite higher confidence.
    assert len(pockets) == 1
    assert pockets[0].source == "template"


def test_cofolding_kept_when_outside_dedupe_radius() -> None:
    pockets = detect_pockets(
        template_centers=[_cand("template", 0, 0, 0, conf=0.5)],
        cofolding_centers=[_cand("cofolding", 20, 0, 0, conf=0.9)],
        cross_source_dedupe_a=6.0,
    )
    assert {p.source for p in pockets} == {"template", "cofolding"}


def test_manual_hint_takes_top_priority() -> None:
    pockets = detect_pockets(
        manual_hints=[_cand("manual", 0, 0, 0, conf=0.5, label="operator")],
        template_centers=[_cand("template", 1, 0, 0, conf=0.99)],
        cross_source_dedupe_a=6.0,
    )
    assert pockets[0].source == "manual"
    assert pockets[0].priority_rank == 0


def test_max_pockets_cap_is_safety_only() -> None:
    cands = [_cand("template", float(i * 20), 0, 0, conf=0.9, label=f"t{i}") for i in range(10)]
    pockets = detect_pockets(template_centers=cands, max_pockets=3)
    assert len(pockets) == 3
    assert all(p.source == "template" for p in pockets)


def test_p2rank_only_path_works() -> None:
    pockets = detect_pockets(p2rank_centers=[_cand("p2rank", 0, 0, 0, conf=0.7, label="pocket1")])
    assert pockets[0].source == "p2rank"


def test_source_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="source mismatch"):
        detect_pockets(template_centers=[_cand("cofolding", 0, 0, 0)])


def test_manual_hint_yaml_round_trip(tmp_path: Path) -> None:
    hint_path = tmp_path / "pocket_hint.yaml"
    hint_path.write_text(
        "pockets:\n  - center: [12.3, 4.5, 6.7]\n    confidence: 0.9\n    label: known\n",
        encoding="utf-8",
    )
    cands = load_manual_hints(hint_path)
    assert len(cands) == 1
    assert cands[0].center == (12.3, 4.5, 6.7)
    assert cands[0].source == "manual"


def test_load_manual_hints_returns_empty_when_missing(tmp_path: Path) -> None:
    assert load_manual_hints(tmp_path / "nope.yaml") == []


def test_write_pockets_json_round_trip(tmp_path: Path) -> None:
    pockets = detect_pockets(
        template_centers=[_cand("template", 0, 0, 0, conf=0.8, label="1ABC_A")]
    )
    out = tmp_path / "pockets.json"
    write_pockets_json(pockets, out)
    body = json.loads(out.read_text(encoding="utf-8"))
    assert body["pockets"][0]["source"] == "template"
    assert body["pockets"][0]["priority_rank"] == 0


def test_pocket_record_shape() -> None:
    p = Pocket(
        source="template",
        center=(1.0, 2.0, 3.0),
        radius=0.0,
        confidence=0.8,
        members=(_cand("template", 1, 2, 3, conf=0.8, label="t"),),
        priority_rank=0,
    )
    rec = p.to_record()
    assert rec["source"] == "template"
    assert rec["center"] == [1.0, 2.0, 3.0]
    assert rec["members"][0]["label"] == "t"
