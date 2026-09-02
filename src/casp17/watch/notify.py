"""Notification + submission-command staging for the watcher.

The watcher communicates with the human through an append-only Markdown inbox
(default ``runs/watch_inbox.md``). It never POSTs to the submission endpoint;
instead it writes the exact ``curl`` command for the operator to run after
reviewing the LG. This keeps the irreversible outbound step gated.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

SUBMIT_ENDPOINT = "https://predictioncenter.org/casp17/submit"


def build_submit_cmd(lg_path: Path, email: str) -> str:
    """Return the exact curl command that submits an LG to the CASP endpoint."""
    return (
        f"curl -sS -F email={email} "
        f'-F prediction_file="@{lg_path}" {SUBMIT_ENDPOINT}'
    )


def append_inbox(inbox_path: Path, message: str) -> None:
    """Append a timestamp-free entry to the Markdown inbox."""
    inbox_path.parent.mkdir(parents=True, exist_ok=True)
    with inbox_path.open("a", encoding="utf-8") as fh:
        fh.write(message.rstrip() + "\n\n")


def notify_detected(inbox_path: Path, name: str, type_class: str) -> None:
    append_inbox(inbox_path, f"## {name} — detected ({type_class})")


def notify_dispatched(inbox_path: Path, name: str, job_id: str, cmd: list[str]) -> None:
    append_inbox(
        inbox_path,
        f"## {name} — dispatched (SLURM job {job_id})\n```\n{' '.join(cmd)}\n```",
    )


def notify_ready(inbox_path: Path, name: str, lg_path: Path, submit_cmd: str) -> None:
    append_inbox(
        inbox_path,
        f"## {name} — READY for submission\n"
        f"LG validated: `{lg_path}`\n\n"
        f"Review, then submit with:\n```bash\n{submit_cmd}\n```",
    )


def notify_failed(inbox_path: Path, name: str, reason: str) -> None:
    append_inbox(inbox_path, f"## {name} — FAILED\n{reason}")


_VERDICT_LABEL = {
    "pass": "PASS",
    "warn": "WARN",
    "fail": "FAIL",
}


def notify_validation(
    inbox_path: Path, name: str, verdict: dict[str, Any], report_path: Path
) -> None:
    """Append the advisory pose/binding-site verdict. Never gates submission."""
    label = _VERDICT_LABEL.get(str(verdict.get("verdict")), "UNKNOWN")
    confidence = verdict.get("confidence", "?")
    reasons = verdict.get("reasons") or []
    reason_lines = "\n".join(f"- {r}" for r in reasons[:4])
    refs = ", ".join(verdict.get("reference_structures") or []) or "none"
    rerun = verdict.get("rerun_recommendation") or {}
    rerun_line = ""
    if rerun.get("should_rerun"):
        actions = ", ".join(rerun.get("actions") or []) or "see report"
        rerun_line = f"\n**re-run recommended:** {actions}"
    body = (
        f"## {name} — science validation: {label} (advisory, confidence={confidence})\n"
        f"Pose / binding-site plausibility check. Does NOT gate submission.\n"
        f"reference: {refs}\n"
        f"{reason_lines}{rerun_line}\n\n"
        f"full report: `{report_path}`"
    )
    append_inbox(inbox_path, body)
