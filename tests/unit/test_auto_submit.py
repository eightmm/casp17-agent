"""Tests for gated auto-submission (watch/submit.py + runner._auto_submit).

Every path that could POST to the live endpoint is monkeypatched — these tests
never touch the network.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from casp17.watch import runner, submit
from casp17.watch.runner import WatchConfig
from casp17.watch.state import TargetRecord, WatchState

# ---- submit.py ----------------------------------------------------------------

def test_dry_run_builds_but_does_not_send(tmp_path: Path) -> None:
    lg = tmp_path / "T_TEST.lg"
    lg.write_text("PFRMAT LG\n", encoding="utf-8")
    r = submit.post_submission("https://example.invalid/submit", "a@b.c", lg, dry_run=True)
    assert r.ok and r.dry_run and r.http_status is None
    assert "DRY-RUN" in r.response


def test_multipart_body_has_email_and_file(tmp_path: Path) -> None:
    lg = tmp_path / "T_TEST.lg"
    lg.write_bytes(b"LGDATA")
    body = submit._multipart_body("a@b.c", lg)
    assert b'name="email"' in body and b"a@b.c" in body
    assert b'name="prediction_file"; filename="T_TEST.lg"' in body
    assert b"LGDATA" in body


def test_missing_lg_is_not_ok(tmp_path: Path) -> None:
    r = submit.post_submission("https://example.invalid/submit", "a@b.c", tmp_path / "nope.lg")
    assert not r.ok and r.error


# ---- runner._auto_submit ------------------------------------------------------

def _cfg(tmp_path: Path, *, auto_submit: bool, dry_run: bool) -> WatchConfig:
    return WatchConfig(
        author_code="0000-0000-0000",
        email="a@b.c",
        preset="quality",
        sbatch_script=tmp_path / "x.sbatch",
        targets_dir=tmp_path / "targets",
        runs_root=tmp_path / "runs",
        state_path=tmp_path / "state.json",
        inbox_path=tmp_path / "inbox.md",
        submissions_dir=tmp_path / "submissions",
        slack_webhook_url=None,
        auto_submit=auto_submit,
        auto_submit_dry_run=dry_run,
    )


def _ready_state(tmp_path: Path) -> WatchState:
    lg = tmp_path / "T_TEST.lg"
    lg.write_text("PFRMAT LG\n", encoding="utf-8")
    st = WatchState()
    st.upsert(TargetRecord(name="T_TEST", numeric_id=1, type_class="h Prot /Ligand",
                           status="ready", lg_path=str(lg)))
    return st


def test_disabled_does_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("casp17.research.validate.read_verdict", lambda *a, **k: {"verdict": "pass"})
    st = _ready_state(tmp_path)
    runner._auto_submit(_cfg(tmp_path, auto_submit=False, dry_run=False), st)
    assert st.targets["T_TEST"].status == "ready"


def test_waits_when_no_verdict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("casp17.research.validate.read_verdict", lambda *a, **k: None)
    st = _ready_state(tmp_path)
    runner._auto_submit(_cfg(tmp_path, auto_submit=True, dry_run=False), st)
    assert st.targets["T_TEST"].status == "ready"


def test_fail_verdict_holds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("casp17.research.validate.read_verdict", lambda *a, **k: {"verdict": "fail"})
    st = _ready_state(tmp_path)
    runner._auto_submit(_cfg(tmp_path, auto_submit=True, dry_run=False), st)
    rec = st.targets["T_TEST"]
    assert rec.status == "ready" and "held" in (rec.submit_note or "")


def test_dry_run_logs_but_stays_ready(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("casp17.research.validate.read_verdict", lambda *a, **k: {"verdict": "warn"})
    st = _ready_state(tmp_path)
    runner._auto_submit(_cfg(tmp_path, auto_submit=True, dry_run=True), st)
    rec = st.targets["T_TEST"]
    assert rec.status == "ready" and rec.submit_dry_logged is True


def test_live_submit_marks_submitted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("casp17.research.validate.read_verdict", lambda *a, **k: {"verdict": "pass"})
    monkeypatch.setattr(
        "casp17.watch.submit.post_submission",
        lambda *a, **k: submit.SubmitResult(True, False, 200, "ok", None),
    )
    st = _ready_state(tmp_path)
    runner._auto_submit(_cfg(tmp_path, auto_submit=True, dry_run=False), st)
    rec = st.targets["T_TEST"]
    assert rec.status == "submitted" and rec.submitted_at is not None


def test_past_deadline_fail_open() -> None:
    from casp17.watch.runner import _past_deadline
    assert _past_deadline(None) is False          # absent → don't block
    assert _past_deadline("not-a-date") is False   # unparseable → don't block
    assert _past_deadline("2000-01-01") is True    # clearly past → block
    assert _past_deadline("2099-12-31") is False   # future → allow


def test_deadline_gate_holds_expired(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("casp17.research.validate.read_verdict", lambda *a, **k: {"verdict": "pass"})
    st = _ready_state(tmp_path)
    st.targets["T_TEST"].deadline = "2000-01-01"
    runner._auto_submit(_cfg(tmp_path, auto_submit=True, dry_run=False), st)
    rec = st.targets["T_TEST"]
    assert rec.status == "ready" and "past deadline" in (rec.submit_note or "")
