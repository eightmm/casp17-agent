"""Run manifest: per-target provenance file written into runs/<id>/manifest.json.

Every stage appends to the manifest so reruns are self-describing. The schema
is intentionally permissive (a free-form dict per stage) — the only enforced
fields are the ones written at parse time.
"""

from __future__ import annotations

import getpass
import json
import os
import platform
import socket
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from casp17 import __version__


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def init_manifest(
    run_dir: Path,
    *,
    target_id: str,
    preset: str | None,
    target_yaml: Path,
) -> Path:
    """Create runs/<id>/manifest.json with a `parse` stage entry.

    Returns the manifest path. Caller may mutate it via `append_stage`.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "manifest.json"
    body: dict[str, Any] = {
        "schema_version": 2,
        "target_id": target_id,
        "preset": preset,
        "casp17_version": __version__,
        "git": git_provenance(),
        "host": socket.gethostname(),
        "user": getpass.getuser(),
        "platform": f"{platform.system()} {platform.release()}",
        "created_at": _now_iso(),
        "inputs": {"target_yaml": str(target_yaml.resolve())},
        "stages": {},
    }
    path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    return path


def git_provenance(repo_root: Path | None = None) -> dict[str, str]:
    """Capture the current commit SHA + dirty-flag for reproducibility.

    Returns ``{"sha": "unavailable", "dirty": False}`` when not in a git tree
    (CASP17_own may be rsync'd to fresh nodes that have no .git/).
    """
    cwd = str(repo_root) if repo_root else None
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {"sha": "unavailable", "dirty": "false"}
    if sha.returncode != 0:
        return {"sha": "unavailable", "dirty": "false"}
    return {
        "sha": sha.stdout.strip(),
        "dirty": "true" if dirty.stdout.strip() else "false",
    }


def append_stage(manifest_path: Path, stage: str, payload: dict[str, Any]) -> None:
    """Idempotently merge `{stage: {**payload, finished_at: ...}}` into the manifest."""
    body = json.loads(manifest_path.read_text(encoding="utf-8"))
    body.setdefault("stages", {})[stage] = {
        **payload,
        "finished_at": _now_iso(),
    }
    body["updated_at"] = _now_iso()
    manifest_path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")


def env_snapshot() -> dict[str, str]:
    """Tool versions and a few env vars worth pinning into the manifest."""
    return {
        "python": platform.python_version(),
        "rdkit": _safe_version("rdkit"),
        "biopython": _safe_version("Bio"),
        "gemmi": _safe_version("gemmi"),
        "pydantic": _safe_version("pydantic"),
        "numpy": _safe_version("numpy"),
        "torch": _safe_version("torch"),
        "PWD": os.environ.get("PWD", ""),
        "SLURM_JOB_ID": os.environ.get("SLURM_JOB_ID", ""),
        "WANDB_RUN_ID": os.environ.get("WANDB_RUN_ID", ""),
    }


def _safe_version(modname: str) -> str:
    try:
        mod = __import__(modname)
    except Exception:
        return "unavailable"
    return getattr(mod, "__version__", "unknown")


__all__ = [
    "append_stage",
    "env_snapshot",
    "git_provenance",
    "init_manifest",
]
