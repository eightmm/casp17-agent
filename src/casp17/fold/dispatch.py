"""Dispatcher: run a named cofolder against a target and return a summary row.

Each cofolder gets a registry entry that knows:
- venv tool name (for `venv_python`)
- input prepare callable
- end-to-end runner callable
- staging callable
- a small adapter that turns the wrapper's sample list into a uniform
  :class:`FoldSummary` so the CLI doesn't need to know cofolder internals.

This keeps `casp17.cli._stage_fold` short and makes adding a new cofolder a
single registry entry plus a wrapper module.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from casp17.io.target import Target


@dataclass(frozen=True)
class FoldSummary:
    """One cofolder's result rolled up for display + manifest."""

    variant: str
    n_samples: int
    top_confidence: float | None
    top_plddt: float | None
    staged_paths: list[Path]
    extra_manifest: dict[str, Any]


@dataclass(frozen=True)
class CofolderSpec:
    """Registry entry for a Lane A cofolder."""

    venv_tool: str
    install_hint: str
    prepare_input: Callable[..., Path]
    run: Callable[..., list[Any]]
    stage_outputs: Callable[..., list[Path]]
    config_factory: Callable[..., Any]
    summarize: Callable[[list[Any], Path], FoldSummary]


def _boltz_summary(
    samples: list[Any], staged_dir: Path, *, variant: str, input_yaml: Path
) -> FoldSummary:
    from casp17.fold.boltz2 import predictions_subdir

    top = (
        max(samples, key=lambda s: s.confidence_score or -1.0) if samples else None
    )
    return FoldSummary(
        variant=variant,
        n_samples=len(samples),
        top_confidence=top.confidence_score if top else None,
        top_plddt=top.complex_plddt if top else None,
        staged_paths=[],  # filled in by caller
        extra_manifest={
            "input_yaml": str(input_yaml),
            "predictions_dir": str(predictions_subdir(staged_dir.parent, input_yaml)),
        },
    )


def _chai_summary(samples: list[Any]) -> FoldSummary:
    top = (
        max(samples, key=lambda s: s.confidence_score or -1.0) if samples else None
    )
    return FoldSummary(
        variant="chai1",
        n_samples=len(samples),
        top_confidence=top.confidence_score if top else None,
        top_plddt=top.plddt if top else None,
        staged_paths=[],
        extra_manifest={},
    )


def _protenix_summary(samples: list[Any]) -> FoldSummary:
    top = (
        max(samples, key=lambda s: s.confidence_score or -1.0) if samples else None
    )
    return FoldSummary(
        variant="protenix",
        n_samples=len(samples),
        top_confidence=top.confidence_score if top else None,
        top_plddt=top.plddt if top else None,
        staged_paths=[],
        extra_manifest={},
    )


def _af3_summary(samples: list[Any]) -> FoldSummary:
    top = (
        max(samples, key=lambda s: s.confidence_score or -1.0) if samples else None
    )
    return FoldSummary(
        variant="af3",
        n_samples=len(samples),
        top_confidence=top.confidence_score if top else None,
        top_plddt=top.plddt if top else None,
        staged_paths=[],
        extra_manifest={},
    )


def _cofolder_specs() -> dict[str, CofolderSpec]:
    """Lazy-import the wrappers so a missing optional dep doesn't break imports."""
    from casp17.fold import af3, boltz2, chai1, protenix

    def boltz_run(*, target: Target, out_dir: Path, config: Any) -> list[Any]:
        input_yaml = boltz2.prepare_input(
            target, out_yaml=out_dir / "input.yaml", msa_mode=config.msa_mode
        )
        return boltz2.run_boltz(input_yaml=input_yaml, out_dir=out_dir, config=config)

    def boltz_summarize(samples: list[Any], staged_dir: Path) -> FoldSummary:
        return _boltz_summary(
            samples,
            staged_dir,
            variant=samples[0].cif_path.parent.name if samples else "boltz2",
            input_yaml=staged_dir.parent / "input.yaml",
        )

    return {
        "boltz2": CofolderSpec(
            venv_tool="boltz",
            install_hint="scripts/install/boltz.sh",
            prepare_input=boltz2.prepare_input,
            run=boltz_run,
            stage_outputs=boltz2.stage_outputs,
            config_factory=boltz2.Boltz2Config,
            summarize=boltz_summarize,
        ),
        "boltz2x": CofolderSpec(
            venv_tool="boltz",
            install_hint="scripts/install/boltz.sh",
            prepare_input=boltz2.prepare_input,
            run=boltz_run,
            stage_outputs=boltz2.stage_outputs,
            config_factory=boltz2.Boltz2Config,
            summarize=boltz_summarize,
        ),
        "chai1": CofolderSpec(
            venv_tool="chai1",
            install_hint="scripts/install/chai1.sh",
            prepare_input=chai1.prepare_input,
            run=chai1.run_chai1,
            stage_outputs=chai1.stage_outputs,
            config_factory=chai1.Chai1Config,
            summarize=lambda samples, _staged: _chai_summary(samples),
        ),
        "protenix": CofolderSpec(
            venv_tool="protenix",
            install_hint="scripts/install/protenix.sh",
            prepare_input=protenix.prepare_input,
            run=protenix.run_protenix,
            stage_outputs=protenix.stage_outputs,
            config_factory=protenix.ProtenixConfig,
            summarize=lambda samples, _staged: _protenix_summary(samples),
        ),
        "af3": CofolderSpec(
            venv_tool="af3",
            install_hint="scripts/install/af3.sh",
            prepare_input=af3.prepare_input,
            run=af3.run_af3,
            stage_outputs=af3.stage_outputs,
            config_factory=af3.Af3Config,
            summarize=lambda samples, _staged: _af3_summary(samples),
        ),
    }


SUPPORTED_COFOLDERS: tuple[str, ...] = ("boltz2", "boltz2x", "chai1", "protenix", "af3")


def get_spec(variant: str) -> CofolderSpec:
    specs = _cofolder_specs()
    if variant not in specs:
        raise ValueError(
            f"unsupported cofolder {variant!r}; supported = {sorted(specs)}."
        )
    return specs[variant]


__all__ = [
    "SUPPORTED_COFOLDERS",
    "CofolderSpec",
    "FoldSummary",
    "get_spec",
]
