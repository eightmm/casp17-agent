"""Smoke tests for the W&B integration shim — must no-op when wandb is absent
or not configured."""

from __future__ import annotations

from pathlib import Path

from casp17.runtime.wandb import _wandb_available, log_run


def test_log_run_returns_silently_without_credentials(
    tmp_path: Path, monkeypatch  # type: ignore[no-untyped-def]
) -> None:
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setenv("WANDB_MODE", "disabled")
    # No manifest -> immediate return; no crash.
    log_run(manifest_path=tmp_path / "missing.json", target_id="L9999")


def test_log_run_returns_for_missing_manifest(tmp_path: Path) -> None:
    # We don't care whether wandb is installed: with a missing manifest the
    # helper bails before importing wandb.
    log_run(manifest_path=tmp_path / "nope.json", target_id="L1")


def test_wandb_available_false_when_disabled(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("WANDB_MODE", "disabled")
    assert _wandb_available() is False
