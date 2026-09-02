"""Persistent watcher state.

A single JSON file (default ``runs/watch_state.json``) records every target the
watcher has seen, the SLURM job dispatched for it, and where it is in the
lifecycle. The watcher is idempotent: a target already in the state is never
re-intaken or re-dispatched.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

# detected -> dispatched -> ready (LG validated, awaiting human submit) -> submitted
Status = Literal["detected", "dispatched", "ready", "submitted", "failed"]


@dataclass
class TargetRecord:
    name: str
    numeric_id: int
    type_class: str
    status: Status = "detected"
    job_id: str | None = None
    yaml_path: str | None = None
    lg_path: str | None = None
    submit_cmd: str | None = None
    note: str = ""
    # Advisory science verdict (pass|warn|fail) once surfaced; None until then.
    sci_verdict: str | None = None
    # Auto-submission bookkeeping (irreversible POST — see watch/submit.py).
    submitted_at: str | None = None
    submit_note: str | None = None
    submit_dry_logged: bool = False
    deadline: str | None = None  # latest YYYY-MM-DD cutoff from the target list
    # Two-stage flow for ligand-series targets (gap 6 — STUB).
    # stage 1: blind affinity before experimental poses public.
    # stage 2: with poses public; P/PA re-submission.
    # Full gating logic deferred — see docs/ligand_series.md "Open blockers".
    stage: int | None = None


@dataclass
class WatchState:
    targets: dict[str, TargetRecord] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> WatchState:
        if not path.is_file():
            return cls()
        raw = json.loads(path.read_text(encoding="utf-8"))
        targets = {
            name: TargetRecord(**rec) for name, rec in raw.get("targets", {}).items()
        }
        return cls(targets=targets)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"targets": {n: asdict(r) for n, r in self.targets.items()}}
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    def known(self, name: str) -> bool:
        return name in self.targets

    def upsert(self, record: TargetRecord) -> None:
        self.targets[record.name] = record
