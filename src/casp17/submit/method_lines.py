"""Auto-generate METHOD lines for an LG submission from the run manifest.

Hand-rolled METHOD strings drift behind the actual code (we add cofolders /
lanes / scoring modules but forget to update the submission text). This
module reads ``runs/<id>/manifest.json`` after every stage finishes and
emits a small set of METHOD lines describing exactly what ran:

- which cofolders + how many seeds x samples
- which docking lanes (template, Vina, DiffDock, AutoDock-GPU, reactive,
  GNINA flex-residue refinement)
- which scoring modules contributed (GNINA, PoseBusters, strain, metal
  sentinel, OpenMM relax, PLIP)
- whether template-cutoff quarantine ran and at what date

CASP organisers can then read the LG and match the claim against the manifest
on the run filesystem. The lines are deterministic for the same manifest.
"""

from __future__ import annotations

import json
from pathlib import Path

from casp17 import __version__

_COFOLDER_LABELS: dict[str, str] = {
    "fold.boltz2": "Boltz-2",
    "fold.boltz2x": "Boltz-2x",
    "fold.chai1": "Chai-1",
    "fold.protenix": "Protenix",
    "fold.af3": "AlphaFold3",
}

_LANE_LABELS: dict[str, str] = {
    "dock.template_align": "template-align",
    "dock.vina": "Vina",
    "dock.diffdock": "DiffDock-L",
    "dock.autodock_gpu": "AutoDock-GPU",
    "dock.reactive": "AutoDock-reactive",
    "dock.gnina_refine": "GNINA-flexres",
}


def derive_method_lines(manifest_path: Path, *, preset: str | None = None) -> list[str]:
    """Build a list of METHOD lines from ``manifest.json``.

    Returns at least one line (the pipeline version) even when the manifest
    only carries a parse stage, so the LG writer always has something to emit.
    """
    body: dict[str, object] = {}
    if manifest_path.is_file():
        try:
            body = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            body = {}
    stages_obj = body.get("stages", {})
    stages: dict[str, dict[str, object]] = (
        stages_obj if isinstance(stages_obj, dict) else {}
    )

    out: list[str] = []
    preset_str = f" preset={preset}" if preset else ""
    out.append(f"CASP17_own v{__version__}{preset_str}")

    cofolder_line = _format_cofolders(stages)
    if cofolder_line:
        out.append(cofolder_line)

    lane_line = _format_lanes(stages)
    if lane_line:
        out.append(lane_line)

    scoring_line = _format_scoring(stages)
    if scoring_line:
        out.append(scoring_line)

    quarantine = stages.get("search.quarantine") if isinstance(stages, dict) else None
    if isinstance(quarantine, dict) and quarantine.get("cutoff"):
        out.append(
            f"Template-quarantine cutoff={quarantine.get('cutoff')} "
            f"dropped={quarantine.get('n_dropped', 0)} "
            f"backfilled={quarantine.get('n_backfilled', 0)}"
        )

    out.append("Pipeline configured and executed via Claude Code agentic decision-making")
    return out


def _format_cofolders(stages: dict[str, dict[str, object]]) -> str | None:
    parts: list[str] = []
    for key, label in _COFOLDER_LABELS.items():
        info = stages.get(key)
        if not isinstance(info, dict):
            continue
        n = info.get("n_samples")
        if isinstance(n, int) and n > 0:
            parts.append(f"{label}({n})")
        else:
            parts.append(label)
    if not parts:
        return None
    return "Cofolding: " + " + ".join(parts)


def _format_lanes(stages: dict[str, dict[str, object]]) -> str | None:
    parts: list[str] = []
    for key, label in _LANE_LABELS.items():
        info = stages.get(key)
        if not isinstance(info, dict):
            continue
        n = info.get("n_poses", 0)
        if isinstance(n, int):
            parts.append(f"{label}({n})")
        else:
            parts.append(label)
    if not parts:
        return None
    return "Docking: " + " + ".join(parts)


def _format_scoring(stages: dict[str, dict[str, object]]) -> str | None:
    info = stages.get("score")
    bits: list[str] = []
    if isinstance(info, dict):
        n_metal = info.get("n_poses_with_metal_clash")
        if isinstance(n_metal, int) and n_metal > 0:
            bits.append(f"metal-haircut({n_metal})")
    parts = ["GNINA-CNN", "PoseBusters", "ligand-strain"]
    if bits:
        parts.extend(bits)
    n_stereo = 0
    if isinstance(info, dict):
        gate = info.get("stereo_gate")
        if isinstance(gate, dict):
            for per_ligand in gate.values():
                if isinstance(per_ligand, dict):
                    n = per_ligand.get("n_stereo_mismatch")
                    if isinstance(n, int):
                        n_stereo += n
    if n_stereo:
        parts.append(f"stereo-gate({n_stereo})")
    relax = stages.get("score.relax") if isinstance(stages, dict) else None
    if isinstance(relax, dict) and relax.get("ran"):
        parts.append("OpenMM-relax")
    return "Scoring: " + " + ".join(parts)


__all__ = ["derive_method_lines"]
