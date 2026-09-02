"""Optional W&B integration: push run manifest + summary metrics.

We never let wandb errors break the pipeline. The contract:

- If ``wandb`` is not installed, ``log_run(...)`` returns silently.
- If ``WANDB_API_KEY`` (or ``WANDB_MODE=offline``) is not set, returns silently.
- Otherwise we initialise a run named ``<target_id>``, log the manifest as a
  JSON artifact, and emit summary scalars (LSCORE, Kd, n_models).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def _wandb_available() -> bool:
    try:
        import wandb  # noqa: F401
    except Exception:
        return False
    mode = os.environ.get("WANDB_MODE")
    if mode == "disabled":
        return False
    return bool(os.environ.get("WANDB_API_KEY")) or mode in {"offline", "dryrun"}


def log_run(
    *,
    manifest_path: Path,
    target_id: str,
    project: str = "casp17",
    preset: str | None = None,
    tags: list[str] | None = None,
) -> None:
    """Push manifest + scalars to W&B. No-op when wandb is unavailable."""
    if not _wandb_available():
        return
    if not manifest_path.is_file():
        return
    try:
        import wandb
    except Exception:
        return

    body: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = {
        "target_id": target_id,
        "preset": preset,
        "casp17_version": body.get("casp17_version"),
        "host": body.get("host"),
    }
    run_tags = list(tags or [])
    if preset:
        run_tags.append(f"preset:{preset}")

    run = wandb.init(
        project=project,
        name=target_id,
        config=config,
        tags=run_tags,
        reinit=True,
        settings=wandb.Settings(
            silent=True,
            disable_git=True,
        ),
    )
    try:
        stages = body.get("stages") or {}

        # Per-stage finished_at -> step counter.
        for i, (stage_name, stage_body) in enumerate(stages.items()):
            wandb.log(
                {
                    "stage": stage_name,
                    "stage_index": i,
                    **{
                        f"{stage_name}.{k}": v
                        for k, v in (stage_body or {}).items()
                        if isinstance(v, (int, float))
                    },
                }
            )

        submit = stages.get("submit") or {}
        score = stages.get("score") or {}
        wandb.summary["n_models"] = submit.get("n_models")
        wandb.summary["affinity_kd_nm"] = submit.get("affinity_kd_nm")
        wandb.summary["lg_path"] = submit.get("lg_path")
        wandb.summary["score.n_records"] = score.get("n_records")

        # Persist the full manifest as an artifact for reproducibility.
        artifact = wandb.Artifact(name=f"manifest-{target_id}", type="manifest")
        artifact.add_file(str(manifest_path))
        run.log_artifact(artifact)
    finally:
        wandb.finish()


__all__ = ["log_run"]
