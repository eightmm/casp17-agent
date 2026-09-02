"""Command-line entry points for the CASP17 pipeline.

The CLI is the only stable surface — every stage is reachable here and the
orchestrator (`casp17 run`) chains them. Implementation lives in the lane modules
(`casp17.io`, `casp17.search`, `casp17.fold`, `casp17.dock`, `casp17.score`,
`casp17.submit`); this module only orchestrates them.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer
from rich.console import Console
from rich.table import Table

if TYPE_CHECKING:
    from casp17.dock.pocket import Pocket

from casp17 import __version__
from casp17.dock.lane_b import align_for_target, load_shortlist, write_lane_b_manifest
from casp17.fold.boltz2 import (
    Boltz2Config,
    prepare_input,
    prepare_series_inputs,
    run_boltz,
    stage_outputs,
)
from casp17.io.manifest import append_stage
from casp17.io.parse import parse_target
from casp17.io.target import Target
from casp17.runtime.doctor import Status as DoctorStatus
from casp17.runtime.doctor import exit_code as doctor_exit_code
from casp17.runtime.doctor import run_doctor
from casp17.runtime.env import have_bin, repo_root, tool_version, venv_python
from casp17.search.ligand_anchor import search_ligand_anchor
from casp17.search.merge import MergeWeights, merge_hits, write_shortlist
from casp17.search.sequence import MmseqsConfig, search_sequence
from casp17.search.structure import FoldseekConfig, search_structure

app = typer.Typer(
    name="casp17",
    help="CASP17 protein-ligand prediction pipeline.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


@app.command()
def status(
    target_id: str | None = typer.Argument(
        None,
        help="Target id under runs/. Omit to show CLI component summary instead.",
    ),
    runs_root: Path = typer.Option(Path("runs"), help="Run tree root."),
) -> None:
    """Show CLI status, or summarize a specific target run from its manifest."""
    if target_id is None:
        table = Table(title=f"casp17 v{__version__}")
        table.add_column("component", style="cyan")
        table.add_column("state")
        for name in ("io", "search", "fold", "dock", "score", "submit"):
            table.add_row(name, "wired")
        console.print(table)
        return

    manifest_path = runs_root / target_id / "manifest.json"
    if not manifest_path.is_file():
        raise typer.BadParameter(
            f"{manifest_path} missing. Run `casp17 parse data/targets/{target_id}/target.yaml` first."
        )
    body = json.loads(manifest_path.read_text(encoding="utf-8"))
    stages = body.get("stages", {})

    table = Table(title=f"status {target_id}")
    table.add_column("stage", style="cyan")
    table.add_column("finished_at")
    table.add_column("summary", overflow="fold")
    for stage in (
        "parse",
        "search",
        "fold.boltz2",
        "fold.boltz2x",
        "fold.chai1",
        "fold.protenix",
        "dock.template_align",
        "dock.pocket",
        "dock.vina",
        "score",
        "submit",
    ):
        info = stages.get(stage)
        if info is None:
            continue
        finished = info.get("finished_at", "")
        keys = [k for k in info if k not in {"finished_at"}]
        # Pull the most informative two keys for display.
        summary_bits = [f"{k}={info[k]}" for k in keys[:2]]
        table.add_row(stage, finished, ", ".join(summary_bits))
    console.print(table)

    # Surface the LG submission outcome when present.
    submit = stages.get("submit")
    if submit:
        kd = submit.get("affinity_kd_nm")
        kd_str = f"{kd:.3g} nM" if isinstance(kd, (int, float)) else "none"
        console.print(
            f"[green]submit[/green]: lg={submit.get('lg_path')} "
            f"models={submit.get('n_models')} affinity={kd_str}"
        )


@app.command()
def init(
    target_id: str = typer.Argument(..., help="Target id (e.g. L1234, T1234)."),
    out_dir: Path = typer.Option(
        Path("data/targets"),
        help="Parent dir where data/targets/<id>/target.yaml will be created.",
    ),
    force: bool = typer.Option(False, help="Overwrite if target.yaml already exists."),
) -> None:
    """Scaffold ``data/targets/<id>/target.yaml`` with the standard schema."""
    target_dir = out_dir / target_id
    target_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = target_dir / "target.yaml"
    if yaml_path.is_file() and not force:
        raise typer.BadParameter(
            f"{yaml_path} already exists. Pass --force to overwrite."
        )
    template = f"""# CASP17 target spec for {target_id}.
# Replace the placeholders before running `casp17 run`.

target_id: {target_id}

chains:
  - chain_id: A
    copies: 1
    sequence: |
      # PASTE THE PROTEIN SEQUENCE HERE (1-letter codes)

ligands:
  - index: 1
    name: LG1                  # 1-10 chars, lands in the LG LIGAND record
    smiles: "C(C(=O)O)N"       # PLACEHOLDER — replace with the real SMILES
    # Optional CCD code (lets cofolders reuse known-residue parameters):
    # ccd_code: GLY
    # is_ion: false
    # is_cofactor: false
    # Optional covalent link (turns on AutoDock-GPU reactive docking for this ligand):
    # covalent:
    #   chain_id: A
    #   resi: 145
    #   residue_name: CYS
    #   receptor_atom: SG
    #   ligand_atom: C7         # SDF atom name for the warhead C
    #   warhead_class: acrylamide   # acrylamide|epoxide|aldehyde|boronate|...

affinity:
  required: false              # CASP affinity track? aa | ra | lr
  unit: aa

notes: |
  Drafted via `casp17 init`. Verify chains/ligands match the official release.
"""
    yaml_path.write_text(template, encoding="utf-8")
    pocket_hint = target_dir / "pocket_hint.yaml"
    if not pocket_hint.is_file():
        pocket_hint.write_text(
            "# Optional manual pocket hints. Each entry is a 3-vector + label.\n"
            "# Centres are in the predicted-receptor frame.\n"
            "pockets: []\n",
            encoding="utf-8",
        )
    console.print(f"[green]wrote[/green] {yaml_path}")
    console.print(f"[green]wrote[/green] {pocket_hint}  (optional manual hints)")
    console.print(
        "Edit the YAML, then run "
        f"[cyan]casp17 run {yaml_path}[/cyan] (or --skip fold to stay on master)."
    )


@app.command()
def doctor(
    runs_root: Path = typer.Option(Path("runs"), help="Run tree to inspect (optional)."),
    show_optional: bool = typer.Option(True, help="Show OPTIONAL rows alongside required ones."),
) -> None:
    """Walk the install matrix and report what's ready vs missing.

    Exits 1 when any **required** component is missing (skeleton or required tool).
    OPTIONAL rows just remind us what still needs installing for later phases.
    """
    results = run_doctor(runs_root=runs_root)
    table = Table(title="casp17 doctor")
    table.add_column("component", style="cyan")
    table.add_column("status")
    table.add_column("detail", overflow="fold")
    for r in results:
        if not show_optional and r.status == DoctorStatus.OPTIONAL:
            continue
        color = {
            DoctorStatus.OK: "green",
            DoctorStatus.MISSING: "red",
            DoctorStatus.OPTIONAL: "yellow",
        }[r.status]
        table.add_row(r.name, f"[{color}]{r.status.value}[/{color}]", r.detail)
    console.print(table)
    code = doctor_exit_code(results)
    if code:
        raise typer.Exit(code)


# ---------------------------------------------------------------------------
# Stage helpers — pure Python entry points reused by the CLI commands and the
# orchestrator. Each helper returns a small dict the caller can render.
# ---------------------------------------------------------------------------


def _stage_parse(
    target_yaml: Path,
    *,
    runs_root: Path,
    n_conformers: int = 5,
    seed: int = 0xC457,
    preset: str | None = None,
) -> Target:
    result = parse_target(
        target_yaml,
        runs_root=runs_root,
        n_conformers=n_conformers,
        seed=seed,
        preset=preset,
    )
    table = Table(title=f"parsed {result.target.target_id}")
    table.add_column("artifact", style="cyan")
    table.add_column("path")
    table.add_row("manifest", str(result.manifest_path))
    table.add_row("target.json", str(result.input_dir / "target.json"))
    for p in result.fasta_paths:
        table.add_row("fasta", str(p))
    for p in result.smi_paths:
        table.add_row("smi", str(p))
    for p in result.sdf_paths:
        table.add_row("sdf", str(p))
    console.print(table)
    return result.target


def _stage_search(
    target_id: str,
    *,
    runs_root: Path,
    templates_dir: Path = Path("data/templates"),
    e_value: float = 1.0e-3,
    max_seqs: int = 200,
    sensitivity: float = 7.5,
    min_tanimoto: float = 0.40,
    min_mcs_ratio: float = 0.40,
    keep_top_k: int = 25,
    skip_axis_s: bool = False,
    axis_f_query: Path | None = None,
    axis_f_e_value: float = 1.0e-2,
    axis_f_max_seqs: int = 200,
    template_cutoff_date: str | None = None,
    drop_unknown_date: bool = True,
) -> Path:
    run_dir = runs_root / target_id
    input_dir = run_dir / "input"
    target_path = input_dir / "target.json"
    if not target_path.is_file():
        raise typer.BadParameter(
            f"{target_path} missing. Run `casp17 parse` first."
        )
    target = Target.model_validate_json(target_path.read_text(encoding="utf-8"))

    search_dir = run_dir / "search"
    search_dir.mkdir(parents=True, exist_ok=True)

    sequence_hits = []
    if not skip_axis_s:
        if not have_bin("mmseqs"):
            console.print(
                "[yellow]axis-S skipped: external/bin/mmseqs not present "
                "(install with scripts/install/mmseqs2.sh).[/yellow]"
            )
        else:
            target_db = templates_dir / "pdb_seq.mmseqs2"
            cfg = MmseqsConfig(e_value=e_value, max_seqs=max_seqs, sensitivity=sensitivity)
            for fasta in sorted(input_dir.glob("receptor_*.fasta")):
                hits = search_sequence(
                    fasta,
                    target_db,
                    config=cfg,
                    output_tsv=search_dir / f"{fasta.stem}.mmseqs.m8",
                )
                sequence_hits.extend(hits)

    structure_hits = []
    if axis_f_query is not None:
        struct_db = templates_dir / "pdb_struct.foldseek"
        if not (struct_db.parent / (struct_db.name + ".dbtype")).is_file():
            console.print(
                f"[yellow]axis-F skipped: {struct_db} not built "
                f"(run scripts/build_structure_db.py).[/yellow]"
            )
        elif not have_bin("foldseek"):
            console.print(
                "[yellow]axis-F skipped: external/bin/foldseek not present.[/yellow]"
            )
        else:
            cfg_f = FoldseekConfig(
                e_value=axis_f_e_value, max_seqs=axis_f_max_seqs
            )
            structure_hits = search_structure(
                axis_f_query,
                struct_db,
                config=cfg_f,
                output_tsv=search_dir / "foldseek.tsv",
            )

    ligand_hits = []
    ccd_parquet = templates_dir / "ccd_fp.parquet"
    pdb_ligand_sqlite = templates_dir / "pdb_ligand.sqlite"
    if ccd_parquet.is_file() and pdb_ligand_sqlite.is_file():
        for lig in target.ligands:
            _, lig_chain_hits = search_ligand_anchor(
                lig.smiles,
                ccd_parquet=ccd_parquet,
                pdb_ligand_sqlite=pdb_ligand_sqlite,
                min_tanimoto=min_tanimoto,
                min_mcs_ratio=min_mcs_ratio,
            )
            ligand_hits.extend(lig_chain_hits)
    else:
        console.print(
            "[yellow]axis-L skipped: ccd_fp.parquet / pdb_ligand.sqlite not in "
            f"{templates_dir} (build with scripts/build_ligand_db.py).[/yellow]"
        )

    merged = merge_hits(
        sequence_hits=sequence_hits,
        structure_hits=structure_hits,
        ligand_hits=ligand_hits,
        weights=MergeWeights(),
    )

    quarantine_summary: dict[str, object] | None = None
    if template_cutoff_date is not None:
        from casp17.search.quarantine import (
            backfill_dates,
            filter_by_cutoff,
            load_date_index,
        )

        date_index = load_date_index(templates_dir / "pdb_dates.json")
        merged, n_backfilled = backfill_dates(merged, date_index)
        result = filter_by_cutoff(
            merged, template_cutoff_date, drop_unknown=drop_unknown_date
        )
        quarantine_summary = {
            "cutoff": result.cutoff,
            "drop_unknown_date": drop_unknown_date,
            "date_index_loaded": bool(date_index),
            "n_backfilled": n_backfilled,
            "n_kept": result.n_kept,
            "n_dropped": result.n_dropped,
            "n_unknown_date": result.n_unknown_date,
        }
        if result.dropped or n_backfilled:
            console.print(
                f"[yellow]quarantine[/yellow] cutoff={result.cutoff} "
                f"backfilled={n_backfilled} dropped={result.n_dropped} "
                f"kept={result.n_kept} unknown_date={result.n_unknown_date}"
            )
        merged = result.kept

    out = write_shortlist(
        search_dir / "shortlist.json",
        target_id=target_id,
        pass_label="pass1",
        hits=merged,
        keep_top_k=keep_top_k,
    )
    if quarantine_summary is not None:
        append_stage(run_dir / "manifest.json", "search.quarantine", quarantine_summary)

    axis_counts: dict[str, int] = {}
    for h in merged:
        for ax in h.axes_passed:
            axis_counts[ax] = axis_counts.get(ax, 0) + 1
    append_stage(
        run_dir / "manifest.json",
        "search",
        {
            "pass_label": "pass1",
            "shortlist_json": str(out.relative_to(run_dir)),
            "n_hits": len(merged),
            "keep_top_k": keep_top_k,
            "axis_counts": axis_counts,
        },
    )

    table = Table(title=f"search shortlist for {target_id}")
    table.add_column("pdb_id")
    table.add_column("chain")
    table.add_column("axes")
    table.add_column("score", justify="right")
    table.add_column("seq_id", justify="right")
    table.add_column("mcs_ratio", justify="right")
    for h in merged[:10]:
        table.add_row(
            h.pdb_id,
            h.chain_id,
            "+".join(h.axes_passed),
            f"{h.hit_score:.3f}",
            f"{h.seq_id:.2f}" if h.seq_id is not None else "-",
            f"{h.mcs_ratio:.2f}" if h.mcs_ratio is not None else "-",
        )
    console.print(table)
    console.print(f"shortlist -> [cyan]{out}[/cyan]  (n_hits={len(merged)})")
    _ = repo_root, tool_version  # quiet unused-import lint while these are dev tooling
    return out


def _stage_fold(
    target_id: str,
    *,
    runs_root: Path,
    models: str = "boltz2",
    diffusion_samples: int = 5,
    recycling_steps: int = 3,
    sampling_steps: int = 200,
    msa_mode: str = "server",
    dry_run: bool = False,
    seeds: int = 1,
    base_seed: int = 0xC457,
    ligand_series: bool = False,
) -> None:
    run_dir = runs_root / target_id
    input_dir = run_dir / "input"
    target_path = input_dir / "target.json"
    if not target_path.is_file():
        raise typer.BadParameter(
            f"{target_path} missing. Run `casp17 parse` first."
        )
    target = Target.model_validate_json(target_path.read_text(encoding="utf-8"))

    from casp17.fold.dispatch import SUPPORTED_COFOLDERS, get_spec

    requested = [m.strip() for m in models.split(",") if m.strip()]
    if ligand_series:
        if target.experiment != "ligand_series":
            raise typer.BadParameter("--ligand-series requires target.experiment='ligand_series'")
        unsupported = [m for m in requested if m not in {"boltz2", "boltz2x"}]
        if unsupported:
            raise typer.BadParameter(
                "--ligand-series supports only Boltz-family cofolders for now; "
                f"unsupported = {unsupported}"
            )
    unknown = [m for m in requested if m not in SUPPORTED_COFOLDERS]
    if unknown:
        raise typer.BadParameter(
            f"unsupported cofolders {unknown}; supported = {list(SUPPORTED_COFOLDERS)}."
        )

    fold_dir = run_dir / "fold"
    fold_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[tuple[str, int, str, str]] = []
    n_seeds = max(1, int(seeds))
    for variant in requested:
        out_dir = fold_dir / variant
        out_dir.mkdir(parents=True, exist_ok=True)
        spec = get_spec(variant)
        if not dry_run and not venv_python(spec.venv_tool).is_file():
            raise typer.BadParameter(
                f"{variant} venv missing — run {spec.install_hint} on a GPU node."
            )
        if variant in {"boltz2", "boltz2x"}:
            import dataclasses as _dc

            from casp17.fold.boltz2 import Boltz2Sample

            samples: list[Boltz2Sample] = []
            for seed_i in range(n_seeds):
                seed_dir = out_dir / f"seed_{seed_i:02d}" if n_seeds > 1 else out_dir
                cfg = Boltz2Config(
                    variant=variant,  # type: ignore[arg-type]
                    diffusion_samples=diffusion_samples,
                    recycling_steps=recycling_steps,
                    sampling_steps=sampling_steps,
                    msa_mode=msa_mode,  # type: ignore[arg-type]
                    seed=base_seed + seed_i,
                )
                if ligand_series:
                    input_yamls = prepare_series_inputs(
                        target, seed_dir / "series_inputs", msa_mode=cfg.msa_mode
                    )
                else:
                    input_yamls = [
                        prepare_input(
                            target, out_yaml=seed_dir / "input.yaml", msa_mode=cfg.msa_mode
                        )
                    ]
                if dry_run:
                    for input_yaml in input_yamls:
                        console.print(
                            f"[cyan]{variant}[/cyan] seed {seed_i} input -> {input_yaml}"
                        )
                    continue
                seed_samples: list[Boltz2Sample] = []
                for input_yaml in input_yamls:
                    job_dir = (
                        seed_dir / "series_jobs" / input_yaml.stem
                        if ligand_series
                        else seed_dir
                    )
                    seed_samples.extend(
                        run_boltz(input_yaml=input_yaml, out_dir=job_dir, config=cfg)
                    )
                # Renumber model_index globally so cross-seed staging stays unique.
                offset = len(samples)
                for s in seed_samples:
                    samples.append(_dc.replace(s, model_index=offset))
                    offset += 1
            if dry_run:
                summary_rows.append((variant, 0, "dry-run", "—"))
                continue
            staged = stage_outputs(samples, out_dir / "staged")
            append_stage(
                run_dir / "manifest.json",
                f"fold.{variant}",
                {
                    "out_dir": str(out_dir.relative_to(run_dir)),
                    "n_samples": len(samples),
                    "n_seeds": n_seeds,
                    "diffusion_samples_per_seed": diffusion_samples,
                    "staged_paths": [str(p.relative_to(run_dir)) for p in staged],
                },
            )
            top_b = max(samples, key=lambda s: s.confidence_score or -1.0) if samples else None
            summary_rows.append(
                (
                    variant,
                    len(samples),
                    f"{top_b.confidence_score:.3f}"
                    if top_b and top_b.confidence_score is not None
                    else "—",
                    f"{top_b.complex_plddt:.3f}"
                    if top_b and top_b.complex_plddt is not None
                    else "—",
                )
            )
        elif variant == "chai1":
            from casp17.fold.chai1 import (
                Chai1Config,
                run_chai1,
            )
            from casp17.fold.chai1 import (
                stage_outputs as chai_stage,
            )

            if dry_run:
                from casp17.fold.chai1 import prepare_input as chai_prepare

                fasta = chai_prepare(target, out_dir / "input.fasta")
                console.print(f"[cyan]chai1[/cyan] input -> {fasta}")
                summary_rows.append((variant, 0, "dry-run", "—"))
                continue
            import dataclasses as _dc

            from casp17.fold.chai1 import Chai1Sample

            chai_samples: list[Chai1Sample] = []
            for seed_i in range(n_seeds):
                seed_dir = out_dir / f"seed_{seed_i:02d}" if n_seeds > 1 else out_dir
                seed_samples = run_chai1(
                    target=target,
                    out_dir=seed_dir,
                    config=Chai1Config(
                        num_diffn_samples=diffusion_samples,
                        seed=base_seed + seed_i,
                    ),
                )
                # Per-seed sample_index 0..N collides across seeds when staging
                # to a flat dir; renumber globally so model_<idx>.cif is unique.
                offset = len(chai_samples)
                for s in seed_samples:
                    chai_samples.append(_dc.replace(s, sample_index=offset))
                    offset += 1
            chai_staged = chai_stage(chai_samples, out_dir / "staged")
            append_stage(
                run_dir / "manifest.json",
                f"fold.{variant}",
                {
                    "out_dir": str(out_dir.relative_to(run_dir)),
                    "n_samples": len(chai_samples),
                    "staged_paths": [str(p.relative_to(run_dir)) for p in chai_staged],
                },
            )
            top_c = max(chai_samples, key=lambda s: s.confidence_score or -1.0) if chai_samples else None
            summary_rows.append(
                (
                    variant,
                    len(chai_samples),
                    f"{top_c.confidence_score:.3f}"
                    if top_c and top_c.confidence_score is not None
                    else "—",
                    f"{top_c.plddt:.3f}" if top_c and top_c.plddt is not None else "—",
                )
            )
        elif variant == "protenix":
            from casp17.fold.protenix import (
                ProtenixConfig,
                run_protenix,
            )
            from casp17.fold.protenix import (
                stage_outputs as proten_stage,
            )

            if dry_run:
                from casp17.fold.protenix import prepare_input as proten_prepare

                inp = proten_prepare(target, out_dir / "input.json")
                console.print(f"[cyan]protenix[/cyan] input -> {inp}")
                summary_rows.append((variant, 0, "dry-run", "—"))
                continue
            import dataclasses as _dc

            from casp17.fold.protenix import ProtenixSample

            proten_samples: list[ProtenixSample] = []
            for seed_i in range(n_seeds):
                seed_dir = out_dir / f"seed_{seed_i:02d}" if n_seeds > 1 else out_dir
                p_samples = run_protenix(
                    target=target,
                    out_dir=seed_dir,
                    config=ProtenixConfig(
                        n_sample=diffusion_samples,
                        seed=base_seed + seed_i,
                    ),
                )
                offset = len(proten_samples)
                for s in p_samples:
                    proten_samples.append(_dc.replace(s, sample_index=offset))
                    offset += 1
            proten_staged = proten_stage(proten_samples, out_dir / "staged")
            append_stage(
                run_dir / "manifest.json",
                f"fold.{variant}",
                {
                    "out_dir": str(out_dir.relative_to(run_dir)),
                    "n_samples": len(proten_samples),
                    "staged_paths": [str(p.relative_to(run_dir)) for p in proten_staged],
                },
            )
            top_p = (
                max(proten_samples, key=lambda s: s.confidence_score or -1.0)
                if proten_samples
                else None
            )
            summary_rows.append(
                (
                    variant,
                    len(proten_samples),
                    f"{top_p.confidence_score:.3f}"
                    if top_p and top_p.confidence_score is not None
                    else "—",
                    f"{top_p.plddt:.3f}" if top_p and top_p.plddt is not None else "—",
                )
            )

    table = Table(title=f"fold {target_id}")
    table.add_column("model", style="cyan")
    table.add_column("samples", justify="right")
    table.add_column("top conf", justify="right")
    table.add_column("top pLDDT", justify="right")
    for row in summary_rows:
        table.add_row(*[str(c) for c in row])
    console.print(table)


def _stage_dock(
    target_id: str,
    *,
    runs_root: Path,
    templates_dir: Path = Path("data/templates"),
    holo_cif_dir: Path = Path("data/templates/_raw/holo_pdb_cif"),
    max_hits_per_ligand: int = 8,
    min_mcs_ratio: float = 0.40,
    skip_lane_b: bool = False,
    pocket_hint: Path | None = None,
    cluster_cutoff_a: float = 4.0,
    cross_source_dedupe_a: float = 6.0,
    max_pockets: int = 8,
    enable_lane_c: bool = False,
    vina_box_size: float = 22.0,
    vina_exhaustiveness: int = 32,
    vina_num_modes: int = 9,
    enumerate_microstates: bool = False,
    max_microstates: int = 3,
    ph: float = 7.4,
    enable_gnina_refine: bool = False,
    gnina_flexdist_a: float = 4.0,
    gnina_refine_top_k: int = 5,
    enable_diffdock: bool = False,
    diffdock_samples: int = 10,
    diffdock_top_k: int = 5,
) -> None:
    run_dir = runs_root / target_id
    input_dir = run_dir / "input"
    target_path = input_dir / "target.json"
    if not target_path.is_file():
        raise typer.BadParameter(f"{target_path} missing. Run `casp17 parse` first.")
    target = Target.model_validate_json(target_path.read_text(encoding="utf-8"))

    shortlist_path = run_dir / "search" / "shortlist.json"
    if not shortlist_path.is_file():
        raise typer.BadParameter(
            f"{shortlist_path} missing. Run `casp17 search {target_id}` first."
        )
    shortlist = load_shortlist(shortlist_path)

    dock_dir = run_dir / "dock"
    dock_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[tuple[str, int, str]] = []

    from casp17.dock.lane_b import TemplatePose

    template_poses: list[TemplatePose] = []
    if skip_lane_b:
        summary_rows.append(("template_align", 0, "skipped"))
    else:
        ccd_parquet = templates_dir / "ccd_fp.parquet"
        if not ccd_parquet.is_file():
            raise typer.BadParameter(
                f"{ccd_parquet} missing — run scripts/build_ligand_db.py first."
            )
        if not holo_cif_dir.is_dir():
            raise typer.BadParameter(
                f"{holo_cif_dir} missing — run scripts/install/fetch_holo_pdb_cif.sh first."
            )
        out_dir = dock_dir / "template_align"
        template_poses = align_for_target(
            target=target,
            shortlist=shortlist,
            holo_cif_dir=holo_cif_dir,
            ccd_parquet=ccd_parquet,
            out_dir=out_dir,
            max_hits_per_ligand=max_hits_per_ligand,
            min_mcs_ratio=min_mcs_ratio,
        )
        manifest = write_lane_b_manifest(out_dir / "poses.json", template_poses)
        append_stage(
            run_dir / "manifest.json",
            "dock.template_align",
            {
                "n_poses": len(template_poses),
                "out_dir": str(out_dir.relative_to(run_dir)),
                "poses_json": str(manifest.relative_to(run_dir)),
                "max_hits_per_ligand": max_hits_per_ligand,
                "min_mcs_ratio": min_mcs_ratio,
            },
        )
        summary_rows.append(("template_align", len(template_poses), "ok"))

    pockets = _detect_pockets_for_run(
        run_dir=run_dir,
        target=target,
        template_poses=template_poses,
        pocket_hint=pocket_hint,
        cluster_cutoff_a=cluster_cutoff_a,
        cross_source_dedupe_a=cross_source_dedupe_a,
        max_pockets=max_pockets,
    )
    pockets_path = dock_dir / "pockets.json"
    from casp17.dock.pocket import write_pockets_json

    write_pockets_json(pockets, pockets_path)
    append_stage(
        run_dir / "manifest.json",
        "dock.pocket",
        {
            "n_pockets": len(pockets),
            "pockets_json": str(pockets_path.relative_to(run_dir)),
            "cluster_cutoff_a": cluster_cutoff_a,
            "cross_source_dedupe_a": cross_source_dedupe_a,
        },
    )
    summary_rows.append(("pocket", len(pockets), "ok"))

    # Optional PROPKA report on the predicted receptor — read-only; surfaces
    # shifted titratable residues into the manifest so downstream stages and
    # human review can flag risky pockets.
    if enable_lane_c or enumerate_microstates:
        _write_propka_report(run_dir, ph=ph)

    if enable_lane_c:
        from casp17.dock.lane_c import run_lane_c, write_lane_c_manifest

        lane_c_dir = dock_dir / "vina"
        try:
            vina_poses = run_lane_c(
                target=target,
                pockets=pockets,
                template_poses=template_poses,
                out_dir=lane_c_dir,
                run_dir=run_dir,
                box_size=vina_box_size,
                exhaustiveness=vina_exhaustiveness,
                num_modes=vina_num_modes,
                enumerate_microstates=enumerate_microstates,
                max_microstates=max_microstates,
                ph=ph,
            )
        except (RuntimeError, FileNotFoundError) as exc:
            console.print(f"[red]Lane C failed:[/red] {exc}")
            summary_rows.append(("vina", 0, f"failed: {exc}"))
        else:
            write_lane_c_manifest(lane_c_dir / "poses.json", vina_poses)
            n_microstates = len({p.microstate_label for p in vina_poses})
            append_stage(
                run_dir / "manifest.json",
                "dock.vina",
                {
                    "n_poses": len(vina_poses),
                    "out_dir": str(lane_c_dir.relative_to(run_dir)),
                    "exhaustiveness": vina_exhaustiveness,
                    "num_modes": vina_num_modes,
                    "enumerate_microstates": enumerate_microstates,
                    "n_microstates": n_microstates,
                },
            )
            summary_rows.append(("vina", len(vina_poses), "ok"))

        if enable_gnina_refine and vina_poses:
            from casp17.dock.gnina_refine import (
                GninaRefineConfig,
                run_gnina_refine_lane,
                write_refine_manifest,
            )

            refine_dir = dock_dir / "gnina_refine"
            try:
                refined_poses = run_gnina_refine_lane(
                    seed_poses=vina_poses,
                    out_dir=refine_dir,
                    config=GninaRefineConfig(flexdist_a=gnina_flexdist_a),
                    keep_top_per_ligand=gnina_refine_top_k,
                )
            except (RuntimeError, FileNotFoundError) as exc:
                console.print(f"[yellow]GNINA refine skipped:[/yellow] {exc}")
                summary_rows.append(("gnina_flex", 0, f"skipped: {exc}"))
            else:
                write_refine_manifest(refine_dir / "poses.json", refined_poses)
                append_stage(
                    run_dir / "manifest.json",
                    "dock.gnina_refine",
                    {
                        "n_poses": len(refined_poses),
                        "out_dir": str(refine_dir.relative_to(run_dir)),
                        "flexdist_a": gnina_flexdist_a,
                        "top_k_per_ligand": gnina_refine_top_k,
                    },
                )
                summary_rows.append(("gnina_flex", len(refined_poses), "ok"))
    else:
        summary_rows.append(("vina", 0, "disabled (pass --enable-lane-c)"))

    # DiffDock-L is independent of Lane C: it docks against the Lane A receptor
    # frame directly via its own ML sampler, so we run it whenever
    # --enable-diffdock is set, regardless of whether Vina was enabled.
    if enable_diffdock:
        from casp17.dock.diffdock import (
            DiffDockConfig,
            run_diffdock_lane,
            write_diffdock_manifest,
        )

        diffdock_dir = dock_dir / "diffdock"
        try:
            diffdock_poses = run_diffdock_lane(
                target=target,
                out_dir=diffdock_dir,
                run_dir=run_dir,
                config=DiffDockConfig(samples_per_complex=diffdock_samples),
                keep_top_k=diffdock_top_k,
            )
        except (RuntimeError, FileNotFoundError) as exc:
            console.print(f"[yellow]DiffDock-L skipped:[/yellow] {exc}")
            summary_rows.append(("diffdock", 0, f"skipped: {exc}"))
        else:
            write_diffdock_manifest(diffdock_dir / "poses.json", diffdock_poses)
            append_stage(
                run_dir / "manifest.json",
                "dock.diffdock",
                {
                    "n_poses": len(diffdock_poses),
                    "out_dir": str(diffdock_dir.relative_to(run_dir)),
                    "samples_per_complex": diffdock_samples,
                },
            )
            summary_rows.append(("diffdock", len(diffdock_poses), "ok"))

    # Reactive lane: any ligand with covalent= triggers AutoDock-GPU reactive
    # mode automatically when Lane C is also enabled (it shares PDBQT prep +
    # receptor frame with Vina). Skip silently when AutoDock-GPU isn't installed.
    has_covalent = any(lig.covalent is not None for lig in target.ligands)
    if enable_lane_c and has_covalent:
        from casp17.dock.reactive import run_reactive_dock, write_reactive_manifest

        reactive_dir = dock_dir / "reactive"
        try:
            reactive_poses = run_reactive_dock(
                target=target,
                pockets=pockets,
                out_dir=reactive_dir,
                run_dir=run_dir,
            )
        except (RuntimeError, FileNotFoundError) as exc:
            console.print(f"[yellow]reactive lane skipped:[/yellow] {exc}")
            summary_rows.append(("reactive", 0, f"skipped: {exc}"))
        else:
            write_reactive_manifest(reactive_dir / "poses.json", reactive_poses)
            append_stage(
                run_dir / "manifest.json",
                "dock.reactive",
                {
                    "n_poses": len(reactive_poses),
                    "out_dir": str(reactive_dir.relative_to(run_dir)),
                    "n_covalent_ligands": sum(
                        1 for lig in target.ligands if lig.covalent is not None
                    ),
                },
            )
            summary_rows.append(("reactive", len(reactive_poses), "ok"))

    table = Table(title=f"dock {target_id}")
    table.add_column("lane", style="cyan")
    table.add_column("n_poses", justify="right")
    table.add_column("status")
    for row in summary_rows:
        table.add_row(*[str(c) for c in row])
    console.print(table)


def _write_propka_report(run_dir: Path, *, ph: float) -> None:
    """Best-effort PROPKA report on the predicted receptor.

    Logged into the manifest as ``dock.propka`` so the surface that consumes
    LSCORE / submission output can flag pockets sitting on titratable residues
    with a shifted pKa. Falls back to a no-op when ``propka3`` is not on PATH.
    """
    from casp17.dock.microstate import run_propka

    receptor: Path | None = None
    cofold_root = run_dir / "dock" / "cofold"
    if cofold_root.is_dir():
        for cand in sorted(cofold_root.rglob("*.receptor.pdb")):
            if cand.is_file():
                receptor = cand
                break
    if receptor is None:
        template_root = run_dir / "dock" / "template_align"
        for cand in sorted(template_root.glob("*.receptor.pdb")):
            if cand.is_file():
                receptor = cand
                break
    if receptor is None:
        return

    out_dir = run_dir / "dock" / "propka"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = run_propka(receptor, out_dir=out_dir)
    if report is None:
        append_stage(
            run_dir / "manifest.json",
            "dock.propka",
            {"installed": False, "ph": ph},
        )
        return
    append_stage(
        run_dir / "manifest.json",
        "dock.propka",
        {
            "installed": True,
            "ph": ph,
            "receptor": str(receptor.relative_to(run_dir)),
            "n_shifted": len(report.shifted_residues),
            "shifted_residues": [
                {
                    "chain": r.chain,
                    "resi": r.resi,
                    "resname": r.resname,
                    "pka": round(r.pka, 2),
                    "shift": round(r.shift, 2),
                }
                for r in report.shifted_residues
            ],
            "pka_path": str(report.pka_path.relative_to(run_dir)),
        },
    )


def _detect_pockets_for_run(
    *,
    run_dir: Path,
    target: Target,
    template_poses: list[Any],
    pocket_hint: Path | None,
    cluster_cutoff_a: float,
    cross_source_dedupe_a: float,
    max_pockets: int,
) -> list[Pocket]:
    """Aggregate pocket centres from every available source and dedupe."""
    from casp17.dock.lane_c import _pick_receptor_pdb
    from casp17.dock.pocket import (
        PocketCandidate,
        detect_pockets,
        load_manual_hints,
    )

    # ADR-0002: one frame for pocket detection = the Lane C docking receptor, so
    # boxes are defined against the receptor they are docked against.
    canonical_receptor = _pick_receptor_pdb(run_dir)

    def _to_canonical(src: Path, centre: tuple[float, float, float]) -> tuple[float, float, float] | None:
        """Map a centre from ``src``'s frame into the canonical receptor frame.

        Same-protein CA Kabsch (cofold models share the target sequence). Returns
        None on superposition failure so the caller drops that mis-framed centre
        rather than docking it in the wrong place.
        """
        if canonical_receptor is None:
            return centre  # no reference; leave as-is (degraded, pre-ADR-0002 behaviour)
        try:
            from casp17.score.superpose import superpose_receptors

            # min_run=20 rejects coincidental short matches: same-protein cofold
            # models share the full sequence; an unrelated ligand-similarity
            # template shares only 3-5 residues by chance and is dropped.
            return superpose_receptors(src, canonical_receptor, min_run=20).apply(centre)
        except (ValueError, FileNotFoundError, RuntimeError):
            return None

    # Template poses live in each template's own crystal frame. Superpose the
    # template receptor onto the canonical receptor (sequence-LCS CA Kabsch): a
    # true homolog frames correctly; a ligand-similarity hit in an unrelated
    # protein has no common sequence run and is dropped (its frame is meaningless
    # as a pocket centre — better dropped than docked in the wrong place).
    template_centres = []
    for p in template_poses:
        centre = _to_canonical(p.receptor_pdb_path, p.centroid)
        if centre is None:
            continue
        template_centres.append(
            PocketCandidate(
                source="template",
                center=centre,
                confidence=1.0,
                label=f"{p.pdb_id}_{p.chain_id}",
            )
        )

    cofold_centres = []
    fold_dir = run_dir / "fold"
    if fold_dir.is_dir():
        from casp17.fold.extract import extract_cofolded_pose

        scratch_root = run_dir / "dock" / "_pocket_scratch"
        for variant_dir in sorted(fold_dir.iterdir()):
            staged = variant_dir / "staged"
            if not staged.is_dir():
                continue
            scratch = scratch_root / variant_dir.name
            scratch.mkdir(parents=True, exist_ok=True)
            for cif in sorted(staged.glob("model_*.cif")):
                try:
                    model_idx = int(cif.stem.rsplit("_", 1)[1])
                except (IndexError, ValueError):
                    continue
                for lig in target.ligands:
                    pose_id = f"pkt_{variant_dir.name}_{lig.index:03d}_m{model_idx}"
                    try:
                        cof = extract_cofolded_pose(
                            cif,
                            ligand_index=lig.index,
                            ligand_name=lig.name,
                            ligand_smiles=lig.smiles,
                            out_dir=scratch,
                            pose_id=pose_id,
                            model_index=model_idx,
                        )
                    except (LookupError, ValueError):
                        continue
                    # Bring this model's ligand centroid into the canonical frame
                    # (each staged model has its own frame — ADR-0002). Superpose
                    # the model's receptor PDB (same frame as the centroid).
                    centre = _to_canonical(cof.receptor_pdb_path, cof.centroid)
                    if centre is None:
                        continue
                    cofold_centres.append(
                        PocketCandidate(
                            source="cofolding",
                            center=centre,
                            confidence=0.8,
                            label=f"{variant_dir.name}_m{model_idx}",
                        )
                    )

    manual = load_manual_hints(pocket_hint) if pocket_hint else []

    p2rank_centres: list[PocketCandidate] = []
    if have_bin("prank"):
        # Run P2Rank on the canonical docking receptor so its pockets share the
        # frame (ADR-0002); fall back to a Lane B template receptor.
        receptor_pdb: Path | None = canonical_receptor
        if receptor_pdb is None and template_poses:
            receptor_pdb = template_poses[0].receptor_pdb_path
        if receptor_pdb is not None:
            from casp17.dock.p2rank import run_p2rank, to_pocket_candidates

            try:
                pockets = run_p2rank(
                    receptor_pdb,
                    out_dir=run_dir / "dock" / "p2rank",
                    keep_work_dir=True,
                )
                p2rank_centres.extend(to_pocket_candidates(pockets))
            except (RuntimeError, FileNotFoundError) as exc:
                console.print(f"[yellow]p2rank skipped:[/yellow] {exc}")

    # Research prior: catalytic residues from the phase-1 briefing grounded on
    # the folded models. Fail-open — empty when there is no briefing.
    from casp17.research.pocket_prior import research_pocket_candidates

    research_centres = research_pocket_candidates(
        run_dir, target, reference_receptor=canonical_receptor
    )

    return detect_pockets(
        template_centers=template_centres,
        cofolding_centers=cofold_centres,
        p2rank_centers=p2rank_centres,
        manual_hints=manual,
        research_centers=research_centres,
        cluster_cutoff_a=cluster_cutoff_a,
        cross_source_dedupe_a=cross_source_dedupe_a,
        max_pockets=max_pockets,
    )


def _gnina_has_cuda() -> bool:
    """Return True when a CUDA device is visible to the current process.

    GNINA v1.3 dies with ``Invalid model name: default`` on the master node
    not because of CUDA but because the wrapper used to pass ``--cnn default``;
    however the underlying CUDA call also fails when no GPU is bound. We
    sniff ``CUDA_VISIBLE_DEVICES`` + an actual ``nvidia-smi`` probe.
    """
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() in {"", "-1"}:
        return False
    try:
        proc = subprocess.run(
            ["nvidia-smi", "-L"], capture_output=True, text=True, timeout=3
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0 and "GPU" in proc.stdout


def _gnina_rescore_map(records: list[Any]) -> dict[str, float]:
    """Run ``gnina --score_only`` on every (pose) and return CNNscore-by-pose.

    Failures are logged silently — the ranker falls back to the 0.5 default
    for any pose where GNINA can't produce a score. We never let a single
    bad pose break the run. The wrapper auto-selects CPU mode when no CUDA
    device is bound (e.g. master node) so the CNN signal still reaches the
    ranker instead of dropping to the 0.5 placeholder. NaN scores (which
    GNINA emits for poses that crash mid-CNN) are dropped so they don't
    poison the per-pose blend.
    """
    import math as _math

    from casp17.score.gnina_rescore import score_pose

    cpu = not _gnina_has_cuda()
    out: dict[str, float] = {}
    for rec in records:
        try:
            res = score_pose(
                receptor_pdb=rec.receptor_pdb_path,
                ligand_path=rec.sdf_path,
                pose_id=rec.pose_id,
                cpu=cpu,
            )
        except (RuntimeError, FileNotFoundError):
            continue
        if res.cnn_score is None:
            continue
        if _math.isnan(res.cnn_score) or _math.isinf(res.cnn_score):
            continue
        out[rec.pose_id] = res.cnn_score
    return out


def _stage_score(
    target_id: str,
    *,
    runs_root: Path,
    rmsd_cutoff_a: float = 2.0,
    keep_top_k: int = 200,
) -> Path:
    from rdkit import Chem

    from casp17.score.affinity import (
        AffinitySource,
        boltz_log10_ic50_to_kd_nm,
        ensemble_kd,
        vina_to_kd_nm,
    )
    from casp17.score.collect import collect_all
    from casp17.score.consensus import PoseEntry, cluster_poses
    from casp17.score.posebusters import filter_valid, run_posebusters
    from casp17.score.ranker import RankerWeights, rank_clusters

    run_dir = runs_root / target_id
    input_dir = run_dir / "input"
    target_path = input_dir / "target.json"
    if not target_path.is_file():
        raise typer.BadParameter(f"{target_path} missing. Run `casp17 parse` first.")
    target = Target.model_validate_json(target_path.read_text(encoding="utf-8"))

    records = collect_all(run_dir, target=target)
    if not records:
        raise typer.BadParameter(
            f"no poses to score under {run_dir}/dock and {run_dir}/fold; run dock+fold first."
        )

    score_dir = run_dir / "score"
    score_dir.mkdir(parents=True, exist_ok=True)

    ranked_per_ligand: dict[int, list[dict[str, object]]] = {}
    affinity_per_ligand: dict[int, dict[str, object] | None] = {}
    metal_reports_all: dict[str, dict[str, object]] = {}
    stereo_per_ligand: dict[int, dict[str, object]] = {}

    from casp17.score.collect import PoseRecord

    for lig in target.ligands:
        per_lig = [r for r in records if r.ligand_index == lig.index]
        if not per_lig:
            continue
        valid_records: list[PoseRecord] = []
        pb_quality: dict[str, float] = {}
        by_receptor: dict[Path, list[PoseRecord]] = {}
        for r in per_lig:
            by_receptor.setdefault(r.receptor_pdb_path, []).append(r)
        for receptor_pdb, rs in by_receptor.items():
            ligand_sdfs = [(r.pose_id, r.sdf_path) for r in rs]
            reports = run_posebusters(receptor_pdb=receptor_pdb, ligand_sdfs=ligand_sdfs)
            for rep in reports:
                pb_quality[rep.pose_id] = rep.quality_score
            ok_ids = {rep.pose_id for rep in filter_valid(reports)}
            valid_records.extend(r for r in rs if r.pose_id in ok_ids)
        if not valid_records:
            continue

        entries: list[PoseEntry] = []
        for r in valid_records:
            suppl = Chem.SDMolSupplier(str(r.sdf_path), removeHs=False)
            mol = next((m for m in suppl if m is not None), None)
            if mol is None:
                continue
            entries.append(
                PoseEntry(
                    pose_id=r.pose_id,
                    mol=mol,
                    source=r.source,
                    plddt_pocket=r.plddt_pocket,
                    aux={"receptor_pdb": str(r.receptor_pdb_path)},
                )
            )

        from casp17.score.stereo import check_poses, rejected_pose_ids, summarize

        verdicts = check_poses([(e.pose_id, e.mol) for e in entries], lig.smiles)
        stereo_per_ligand[lig.index] = summarize(verdicts)
        dropped_stereo = rejected_pose_ids(verdicts)
        if dropped_stereo and len(dropped_stereo) < len(entries):
            entries = [e for e in entries if e.pose_id not in dropped_stereo]
            valid_records = [r for r in valid_records if r.pose_id not in dropped_stereo]
            console.print(
                f"[yellow]stereo gate[/yellow] ligand {lig.index} ({lig.name}): dropped "
                f"{len(dropped_stereo)}/{len(verdicts)} poses with inverted stereocentres"
            )
        elif dropped_stereo:
            console.print(
                f"[red]stereo gate[/red] ligand {lig.index} ({lig.name}): every pose "
                "disagrees with the target SMILES stereochemistry — keeping them so the "
                "target still gets a submission, but the ligand is the wrong isomer"
            )

        clusters = cluster_poses(entries, rmsd_cutoff_a=rmsd_cutoff_a)
        plddt_map = {e.pose_id: e.plddt_pocket for e in entries if e.plddt_pocket is not None}
        gnina_map = _gnina_rescore_map(valid_records) if have_bin("gnina") else {}

        from casp17.score.metal_sentinel import detect_metal_sites, measure_proximity
        from casp17.score.strain import compute_strain

        strain_map: dict[str, float] = {}
        metal_quality: dict[str, float] = {}
        receptor_metal_cache: dict[Path, list] = {}  # type: ignore[type-arg]
        import contextlib

        for r in valid_records:
            with contextlib.suppress(ValueError, RuntimeError):
                strain_map[r.pose_id] = compute_strain(r.sdf_path, pose_id=r.pose_id).quality
            sites = receptor_metal_cache.get(r.receptor_pdb_path)
            if sites is None:
                sites = detect_metal_sites(r.receptor_pdb_path)
                receptor_metal_cache[r.receptor_pdb_path] = sites
            try:
                report = measure_proximity(r.pose_id, r.sdf_path, sites)
            except (ValueError, RuntimeError):
                continue
            metal_quality[r.pose_id] = report.quality
            if report.nearest_metal is not None:
                metal_reports_all[r.pose_id] = {
                    "n_metal_sites": report.n_metal_sites,
                    "nearest_element": report.nearest_metal.element,
                    "nearest_distance_a": round(report.nearest_distance_a or 0.0, 3),
                    "inside_first_shell": report.inside_first_shell,
                    "quality": round(report.quality, 3),
                }
        # Blend GNINA CNN + PoseBusters quality + strain + metal-sentinel haircut.
        # GNINA still dominates the learned signal; the rest are independent
        # quality dimensions whose product would be too aggressive — sum-mean
        # keeps the contribution proportional. Each component is NaN-guarded
        # because upstream scorers can quietly return NaN (e.g. PoseBusters
        # on a degenerate pose) and a single NaN propagates through the
        # weighted sum into LSCORE, which the LG validator rejects.
        import math as _math

        def _safe(v: float | None, fallback: float = 1.0) -> float:
            if v is None:
                return fallback
            try:
                fv = float(v)
            except (TypeError, ValueError):
                return fallback
            if _math.isnan(fv) or _math.isinf(fv):
                return fallback
            return fv

        ranker_map: dict[str, float] = {}
        for pose_id in {*gnina_map, *pb_quality, *strain_map, *metal_quality}:
            gn_raw = gnina_map.get(pose_id)
            gn = _safe(gn_raw, fallback=float("nan")) if gn_raw is not None else None
            pb = _safe(pb_quality.get(pose_id), 1.0)
            st = _safe(strain_map.get(pose_id), 1.0)
            mt = _safe(metal_quality.get(pose_id), 1.0)
            if gn is not None and not _math.isnan(gn):
                ranker_map[pose_id] = 0.50 * gn + 0.20 * pb + 0.15 * st + 0.15 * mt
            else:
                ranker_map[pose_id] = 0.45 * pb + 0.30 * st + 0.25 * mt
        # Swap each cluster's representative from the geometric medoid to the
        # member with the highest pose-quality score within the cluster. Members
        # share the same binding mode (already RMSD-clustered), so we want LG
        # to surface the best-quality conformer rather than the geometric
        # centre — which can be a slightly worse model.
        import dataclasses as _dc

        def _member_score(
            pid: str,
            *,
            ranker_map: dict[str, float] = ranker_map,
            plddt_map: dict[str, float] = plddt_map,
        ) -> float:
            return ranker_map.get(pid, 0.5) + plddt_map.get(pid, 0.5)

        clusters = [
            _dc.replace(
                c,
                representative_id=max(c.member_ids, key=_member_score),
            )
            for c in clusters
        ]
        ranked = rank_clusters(
            clusters,
            plddt_pocket_by_pose=plddt_map,
            ranker_score_by_pose=ranker_map or None,
            weights=RankerWeights(),
        )
        # Carry per-residue pLDDT detail (only Lane A populates it) onto each
        # ranked row so the submission writer can REMARK it without re-reading
        # cofold output.
        residues_by_pose: dict[str, list[dict[str, object]]] = {}
        for r in valid_records:
            detail = r.aux.get("pocket_residue_plddt") if r.aux else None
            if isinstance(detail, list):
                residues_by_pose[r.pose_id] = list(detail)
        ranked_records = []
        for r in ranked[:keep_top_k]:
            rec = r.to_record()
            detail = residues_by_pose.get(r.pose_id)
            if detail:
                rec["pocket_residue_plddt"] = detail
            ranked_records.append(rec)
        ranked_per_ligand[lig.index] = ranked_records

        from casp17.score.affinity import apply_source_offset

        sources: list[AffinitySource] = []
        for r in per_lig:
            if r.affinity_kd_nm is not None:
                sources.append(
                    AffinitySource(
                        source=r.source,
                        kd_nm=apply_source_offset(r.source, r.affinity_kd_nm),
                        weight=1.0,
                    )
                )
            aux = r.aux or {}
            log10 = aux.get("affinity_pred_value")
            if isinstance(log10, (int, float)):
                kd = apply_source_offset(r.source, boltz_log10_ic50_to_kd_nm(float(log10)))
                sources.append(AffinitySource(source=r.source, kd_nm=kd, weight=1.0))
            kcal = aux.get("affinity_kcal_mol")
            if isinstance(kcal, (int, float)):
                kd = apply_source_offset("vina", vina_to_kd_nm(float(kcal)))
                sources.append(AffinitySource(source="vina", kd_nm=kd, weight=0.7))
        affinity = ensemble_kd(sources) if sources else None
        affinity_per_ligand[lig.index] = (
            {
                "kd_nm": round(affinity.kd_nm, 4),
                "log10_kd_nm": round(affinity.log10_kd_nm, 4),
                "n_sources": affinity.n_sources,
                "n_used": affinity.n_used,
                "sources": list(affinity.sources),
            }
            if affinity is not None
            else None
        )

    summary_path = score_dir / "ranked.json"
    series_ranking: list[dict[str, object]] | None = None
    series_ranking_blocker: str | None = None
    if target.experiment == "ligand_series":
        from casp17.score.ligand_screen import LigandScreenInput, rank_ligands

        missing_affinity = [
            lig.name for lig in target.ligands if affinity_per_ligand.get(lig.index) is None
        ]
        if missing_affinity:
            series_ranking_blocker = (
                f"missing affinity estimate for {len(missing_affinity)} ligand(s); "
                "refuse partial ligand-series ranking"
            )
        else:
            rank_inputs: dict[int, LigandScreenInput] = {}
            for lig in target.ligands:
                affinity_record = affinity_per_ligand.get(lig.index)
                kd_value = (
                    affinity_record.get("kd_nm") if isinstance(affinity_record, dict) else None
                )
                if not isinstance(kd_value, (int, float)):
                    raise RuntimeError("series ranking precondition violated: missing numeric Kd")
                rank_inputs[lig.index] = LigandScreenInput(
                    ligand_index=lig.index, kd_nm=float(kd_value)
                )
            rank_by_index = {row.ligand_index: row for row in rank_ligands(rank_inputs)}
            series_ranking = [
                {
                    "index": lig.index,
                    "casp_id": lig.name,
                    "lr": rank_by_index[lig.index].lr,
                    "kd_nm": rank_by_index[lig.index].kd_nm,
                }
                for lig in target.ligands
            ]
    summary_path.write_text(
        json.dumps(
            {
                "target_id": target_id,
                "ligands": [
                    {
                        "index": lig.index,
                        "name": lig.name,
                        "ranked": ranked_per_ligand.get(lig.index, []),
                        "affinity": affinity_per_ligand.get(lig.index),
                    }
                    for lig in target.ligands
                ],
                "series_ranking": series_ranking,
                "series_ranking_blocker": series_ranking_blocker,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    metal_summary: dict[str, object] = {}
    if metal_reports_all:
        n_with_metal = sum(
            1
            for v in metal_reports_all.values()
            if v.get("inside_first_shell") is True
        )
        metal_summary = {
            "n_poses_with_metal_clash": n_with_metal,
            "n_poses_with_metal_proximity": len(metal_reports_all),
        }
    append_stage(
        run_dir / "manifest.json",
        "score",
        {
            "ranked_json": str(summary_path.relative_to(run_dir)),
            "rmsd_cutoff_a": rmsd_cutoff_a,
            "keep_top_k": keep_top_k,
            "n_records": len(records),
            "stereo_gate": {str(k): v for k, v in stereo_per_ligand.items()},
            **metal_summary,
        },
    )

    table = Table(title=f"score {target_id}")
    table.add_column("ligand", style="cyan")
    table.add_column("ranked", justify="right")
    table.add_column("top LSCORE", justify="right")
    table.add_column("Kd (nM)", justify="right")
    for lig in target.ligands:
        rows = ranked_per_ligand.get(lig.index, [])
        top = f"{rows[0]['lscore']:.3f}" if rows else "—"
        aff = affinity_per_ligand.get(lig.index)
        kd_nm = f"{aff['kd_nm']:.3g}" if aff else "—"
        table.add_row(f"{lig.index} ({lig.name})", str(len(rows)), str(top), kd_nm)
    console.print(table)
    console.print(f"ranked -> [cyan]{summary_path}[/cyan]")
    return summary_path


def _remap_chain_id(receptor_pdb: str, new_chain_id: str) -> str:
    """Rewrite PDB chain id (column 22) on every ATOM/HETATM/TER line.

    Cofolders emit RNA chains with their own ids (typically ``A``) but the
    CASP RNA template uses ``0``. The verifier matches by chain id, so we
    rewrite the column before handing the receptor block to the LG writer.
    """
    out: list[str] = []
    for raw in receptor_pdb.splitlines(keepends=True):
        if raw.startswith(("ATOM ", "HETATM", "TER")):
            line = raw.rstrip("\n")
            if len(line) >= 22:
                trailing = "\n" if raw.endswith("\n") else ""
                raw = line[:21] + new_chain_id + line[22:] + trailing
        out.append(raw)
    return "".join(out)


_RNA_RES = {"A", "C", "G", "U"}


def _receptor_chain_info(receptor_pdb: str) -> list[tuple[str, str, str]]:
    """Per-chain ``(chain_id, molecule_type, sequence)`` in order of first appearance.

    molecule_type is ``rna`` when most residue names are single-char nucleotides,
    else ``protein``. Sequence is one letter per residue (dedup by resseq).
    """
    order: list[str] = []
    per: dict[str, dict[str, object]] = {}
    for line in receptor_pdb.splitlines():
        if not line.startswith(("ATOM ", "HETATM")) or len(line) < 26:
            continue
        cid = line[21]
        resname = line[17:20].strip()
        resseq = line[22:26].strip()
        if cid not in per:
            per[cid] = {"seen": set(), "seq": []}
            order.append(cid)
        seen = per[cid]["seen"]
        if resseq not in seen:  # type: ignore[operator]
            seen.add(resseq)  # type: ignore[union-attr]
            per[cid]["seq"].append(resname)  # type: ignore[union-attr]
    infos: list[tuple[str, str, str]] = []
    for cid in order:
        resnames: list[str] = per[cid]["seq"]  # type: ignore[assignment]
        is_rna = sum(1 for r in resnames if r in _RNA_RES) > len(resnames) / 2
        if is_rna:
            seq = "".join(r for r in resnames if r in _RNA_RES)
            infos.append((cid, "rna", seq))
        else:
            seq = "".join(_THREE_TO_ONE.get(r, "X") for r in resnames)
            infos.append((cid, "protein", seq))
    return infos


def _remap_chains_to_target(receptor_pdb: str, target: Target) -> str:
    """Rewrite chain ids of a mixed complex to the target's canonical scheme.

    Cofolder lanes label chains inconsistently — some emit RNA under alphabetic
    ids (``A``/``B``) and shift proteins, which the CASP verifier rejects (RNA
    must sit under numeric chain ids, and each chain's sequence must match a
    subunit). We match every receptor chain to a target chain by molecule type +
    sequence containment, then rewrite column 22 in a single pass (original ids
    and new ids overlap, so a per-line rewrite would double-map).
    """
    tgt: dict[str, list[tuple[str, str]]] = {"rna": [], "protein": []}
    for ch in target.chains:
        mt = "rna" if ch.molecule_type in {"rna", "dna"} else "protein"
        tgt[mt].append((ch.chain_id, ch.sequence.replace("\n", "").strip()))

    used: set[str] = set()
    mapping: dict[str, str] = {}
    infos = _receptor_chain_info(receptor_pdb)

    for cid, mtype, seq in infos:  # sequence-match pass
        for tcid, tseq in tgt[mtype]:
            if tcid in used or not seq:
                continue
            if seq in tseq or tseq in seq:
                mapping[cid] = tcid
                used.add(tcid)
                break
    for cid, mtype, _seq in infos:  # positional fill for unmatched chains
        if cid in mapping:
            continue
        for tcid, _tseq in tgt[mtype]:
            if tcid not in used:
                mapping[cid] = tcid
                used.add(tcid)
                break

    out: list[str] = []
    for raw in receptor_pdb.splitlines(keepends=True):
        if raw.startswith(("ATOM ", "HETATM", "TER")):
            line = raw.rstrip("\n")
            if len(line) >= 22 and line[21] in mapping:
                trailing = "\n" if raw.endswith("\n") else ""
                raw = line[:21] + mapping[line[21]] + line[22:] + trailing
        out.append(raw)
    return "".join(out)


_THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}


def _receptor_protein_seq(receptor_pdb: str) -> str:
    """One-letter protein sequence from a receptor PDB block (CA atoms, in order)."""
    out: list[str] = []
    for line in receptor_pdb.splitlines():
        if line.startswith("ATOM ") and line[12:16].strip() == "CA":
            out.append(_THREE_TO_ONE.get(line[17:20].strip(), "X"))
    return "".join(out)


def _receptor_matches_target(receptor_pdb: str, target: Target) -> bool:
    """True if the receptor's protein sequence matches a target protein chain.

    Template-track poses carry the *template* receptor (right ligand, wrong
    protein); CASP rejects those because chain A's sequence does not match any
    subunit. We compare against every protein chain and accept a containment
    match (cofolders may drop terminal residues).
    """
    rseq = _receptor_protein_seq(receptor_pdb)
    if not rseq:
        return False
    for ch in target.chains:
        if ch.molecule_type != "protein":
            continue
        tseq = ch.sequence.replace("\n", "").strip()
        if rseq in tseq or tseq in rseq:
            return True
    return False


def _select_ensemble_models(
    candidates: list[dict[str, object]],
    pose_files: dict[str, Path],
    pose_receptors: dict[str, Path],
    *,
    n_models: int,
    n_conformations: int = 2,
) -> tuple[list[dict[str, object]], str]:
    """Fill an ensemble target's model slots from distinct receptor conformations.

    CASP ensemble targets want conformation 1 in slots 1-5 and conformation 2 in
    6,7,8,9,0. Score ranking alone returns whichever conformation the cofolders
    preferred ten times over, so the candidate receptors are clustered first and
    each conformation is filled independently.

    Returns the ordered rows plus a human-readable note on the split, which the
    caller records in the LG REMARK — a weakly separated split means the pose
    set probably only ever sampled one conformation and the second block is a
    best-effort filler, and that has to be visible on review.
    """
    from casp17.score.conformers import split_conformations

    per_conf = n_models // n_conformations
    usable = {
        str(c["pose_id"]): pose_receptors[str(c["pose_id"])]
        for c in candidates
        if str(c["pose_id"]) in pose_receptors
    }
    if len(usable) < n_conformations:
        note = (
            f"conformation split skipped: only {len(usable)} pose receptors available"
        )
        return _select_diverse_top_n(candidates, pose_files, n=n_models), note

    split = split_conformations(usable, n_conformations=n_conformations)
    selected: list[dict[str, object]] = []
    for conf in range(n_conformations):
        members = [
            c
            for c in candidates
            if split.labels.get(str(c["pose_id"])) == conf
        ]
        picked = _select_diverse_top_n(members, pose_files, n=per_conf)
        # A thin cluster cannot fill its block; top up from everything unused so
        # the submission still carries the full complement of models.
        if len(picked) < per_conf:
            taken = {str(r["pose_id"]) for r in selected + picked}
            spare = [c for c in candidates if str(c["pose_id"]) not in taken]
            picked += _select_diverse_top_n(
                spare, pose_files, n=per_conf - len(picked)
            )
        selected.extend(picked)

    note = (
        f"conformations={n_conformations} sizes={split.sizes} "
        f"inter_rmsd={split.inter_rmsd:.2f}A intra_rmsd="
        f"{tuple(round(v, 2) for v in split.mean_intra_rmsd)} "
        f"separation={split.separation:.2f} "
        f"bimodal={'yes' if split.is_bimodal() else 'NO (single-conformation pose set)'}"
    )
    return selected, note


def _select_diverse_top_n(
    candidates: list[dict[str, object]],
    pose_files: dict[str, Path],
    *,
    n: int = 5,
    min_centroid_distance_a: float = 2.0,
) -> list[dict[str, object]]:
    """Greedy MMR-style selection: lane coverage, spatial spread, then score.

    Three passes over the score-ordered ``candidates``:

    1. Pick the best candidate from each cofolder lane (``boltz2`` / ``chai1`` /
       ``protenix`` / ...) so a single dominant lane can't monopolise the LG.
    2. Pick remaining slots greedily by score, skipping candidates whose ligand
       centroid is within ``min_centroid_distance_a`` of any already-selected
       pose — defeats near-duplicate poses that survive clustering.
    3. Top-score fallback regardless of distance, so we always return ``n``
       rows when the candidate pool is large enough.
    """
    import numpy as np
    from rdkit import Chem

    if not candidates:
        return []

    def lane_of(pose_id: str) -> str:
        return pose_id.split("_", 1)[0]

    centroids: dict[str, np.ndarray] = {}
    for c in candidates:
        pid = str(c["pose_id"])
        sdf = pose_files.get(pid)
        if sdf is None:
            continue
        mol = next(
            (m for m in Chem.SDMolSupplier(str(sdf), removeHs=False) if m is not None),
            None,
        )
        if mol is not None:
            centroids[pid] = mol.GetConformer().GetPositions().mean(axis=0)

    selected: list[dict[str, object]] = []
    selected_pids: set[str] = set()

    def far_enough(pid: str) -> bool:
        if pid not in centroids:
            return True
        for s in selected:
            other = centroids.get(str(s["pose_id"]))
            if other is None:
                continue
            if float(np.linalg.norm(centroids[pid] - other)) < min_centroid_distance_a:
                return False
        return True

    def add(c: dict[str, object]) -> None:
        pid = str(c["pose_id"])
        if pid in selected_pids:
            return
        selected.append(c)
        selected_pids.add(pid)

    seen_lanes: set[str] = set()
    for c in candidates:
        if len(selected) >= n:
            break
        lane = lane_of(str(c["pose_id"]))
        if lane in seen_lanes:
            continue
        if far_enough(str(c["pose_id"])):
            add(c)
            seen_lanes.add(lane)

    for c in candidates:
        if len(selected) >= n:
            break
        pid = str(c["pose_id"])
        if pid in selected_pids:
            continue
        if far_enough(pid):
            add(c)

    for c in candidates:
        if len(selected) >= n:
            break
        if str(c["pose_id"]) not in selected_pids:
            add(c)

    return selected[:n]


def _stage_submit(
    target_id: str,
    *,
    out: Path,
    runs_root: Path,
    author_code: str,
    method_lines: list[str],
    enable_relax: bool = False,
    relax_max_iter: int = 200,
    n_models: int = 5,
) -> Path:
    from rdkit import Chem

    from casp17.submit.lg_writer import (
        LgSubmission,
        LigandPose,
        ModelBlock,
        model_number_for_position,
        write_lg,
    )
    from casp17.submit.validator import validate_lg_file

    run_dir = runs_root / target_id
    target_path = run_dir / "input" / "target.json"
    if not target_path.is_file():
        raise typer.BadParameter(f"{target_path} missing. Run `casp17 parse` first.")
    target = Target.model_validate_json(target_path.read_text(encoding="utf-8"))

    ranked_path = run_dir / "score" / "ranked.json"
    if not ranked_path.is_file():
        raise typer.BadParameter(
            f"{ranked_path} missing. Run `casp17 score {target_id}` first."
        )
    ranked = json.loads(ranked_path.read_text(encoding="utf-8"))

    pose_lookup_root = run_dir / "dock"
    pose_files: dict[str, Path] = {}
    pose_receptors: dict[str, Path] = {}
    for sdf in pose_lookup_root.rglob("*.sdf"):
        pose_files[sdf.stem] = sdf
        receptor = sdf.with_name(sdf.stem + ".receptor.pdb")
        if receptor.is_file():
            pose_receptors[sdf.stem] = receptor

    primary = max(target.ligands, key=lambda lig: -lig.index)
    primary_ranked: list[dict[str, object]] = next(
        (
            entry["ranked"]
            for entry in ranked.get("ligands", [])
            if entry["index"] == primary.index
        ),
        [],
    )
    if not primary_ranked:
        raise typer.BadParameter(
            f"score has no ranked poses for primary ligand {primary.index} ({primary.name})"
        )

    primary_affinity = next(
        (
            entry["affinity"]
            for entry in ranked.get("ligands", [])
            if entry["index"] == primary.index
        ),
        None,
    )
    affinity_kd_nm: float | None = (
        float(primary_affinity["kd_nm"]) if primary_affinity else None
    )

    # Guard against wrong-isomer poses reaching a submission even when
    # score/ranked.json predates the stereo gate in `_stage_score`.
    from casp17.score.stereo import check_poses, rejected_pose_ids

    def _pose_mol(pose_id: str) -> Chem.Mol | None:
        sdf = pose_files.get(pose_id)
        if sdf is None:
            return None
        return Chem.MolFromMolFile(str(sdf), removeHs=False)

    stereo_verdicts = check_poses(
        [(str(row["pose_id"]), _pose_mol(str(row["pose_id"]))) for row in primary_ranked],
        primary.smiles,
    )
    stereo_dropped = rejected_pose_ids(stereo_verdicts)
    if stereo_dropped:
        stereo_kept = [r for r in primary_ranked if str(r["pose_id"]) not in stereo_dropped]
        if stereo_kept:
            console.print(
                f"[yellow]stereo gate[/yellow] dropped {len(stereo_dropped)}/"
                f"{len(primary_ranked)} ranked poses with inverted stereocentres"
            )
            primary_ranked = stereo_kept
        else:
            console.print(
                "[red]stereo gate[/red] every ranked pose disagrees with the target "
                "SMILES stereochemistry — submitting the wrong isomer"
            )

    ensemble_note: str | None = None
    if n_models > 5:
        diverse_top, ensemble_note = _select_ensemble_models(
            primary_ranked,
            pose_files,
            pose_receptors,
            n_models=n_models,
        )
        console.print(f"[cyan]ensemble[/cyan] {ensemble_note}")
        if "bimodal=NO" in ensemble_note:
            console.print(
                "[yellow]warning[/yellow] the pose set looks like a single "
                "conformation — models 6,7,8,9,0 are diversity fillers, not a "
                "second experimentally distinct state"
            )
    else:
        diverse_top = _select_diverse_top_n(
            primary_ranked,
            pose_files,
            n=n_models,
            min_centroid_distance_a=2.0,
        )

    if enable_relax:
        from casp17.score.relax import relax_top_poses

        relax_pairs: list[tuple[Path, Path]] = []
        relax_pose_ids: list[str] = []
        seen: set[str] = set()
        for ranked_row in diverse_top:
            pid = str(ranked_row["pose_id"])
            if pid in seen:
                continue
            sdf = pose_files.get(pid)
            rec = pose_receptors.get(pid)
            if sdf is None or rec is None:
                continue
            relax_pairs.append((rec, sdf))
            relax_pose_ids.append(pid)
            seen.add(pid)
        relax_dir = run_dir / "score" / "relax"
        if relax_pairs:
            results = relax_top_poses(
                poses=relax_pairs, out_dir=relax_dir, max_iterations=relax_max_iter
            )
            relaxed = 0
            for pid, res in zip(relax_pose_ids, results, strict=True):
                if not res.minimized:
                    continue
                if res.ligand_sdf.is_file():
                    pose_files[pid] = res.ligand_sdf
                if res.receptor_pdb.is_file():
                    pose_receptors[pid] = res.receptor_pdb
                relaxed += 1
            append_stage(
                run_dir / "manifest.json",
                "score.relax",
                {
                    "ran": relaxed > 0,
                    "n_attempted": len(relax_pairs),
                    "n_relaxed": relaxed,
                    "max_iterations": relax_max_iter,
                    "out_dir": str(relax_dir.relative_to(run_dir)),
                },
            )
        else:
            append_stage(
                run_dir / "manifest.json",
                "score.relax",
                {"ran": False, "reason": "no eligible poses"},
            )

    # Every MODEL's receptor must be the TARGET protein. Template-track poses
    # carry the template receptor (ligand already superposed into the canonical
    # frame); for a protein target we substitute a target-sequence receptor so
    # the verifier's chain-sequence check passes.
    has_protein_chain = any(ch.molecule_type == "protein" for ch in target.chains)
    canonical_target_receptor: str | None = None
    if has_protein_chain:
        for _row in diverse_top:
            _rec = pose_receptors.get(str(_row["pose_id"]))
            if _rec is None:
                continue
            _text = _rec.read_text(encoding="utf-8")
            if _receptor_matches_target(_text, target):
                canonical_target_receptor = _text
                break

    models: list[ModelBlock] = []
    for rank, ranked_row in enumerate(diverse_top, start=1):
        primary_pose_id = str(ranked_row["pose_id"])
        primary_sdf = pose_files.get(primary_pose_id)
        primary_receptor = pose_receptors.get(primary_pose_id)
        if primary_sdf is None or primary_receptor is None:
            continue
        primary_mol = next(
            (m for m in Chem.SDMolSupplier(str(primary_sdf), removeHs=False) if m is not None),
            None,
        )
        if primary_mol is None:
            continue
        ligand_poses = [
            LigandPose(
                ligand_index=primary.index,
                ligand_name=primary.name,
                mol=primary_mol,
                lscore=float(ranked_row["lscore"]),  # type: ignore[arg-type]
            )
        ]
        for lig in target.ligands:
            if lig.index == primary.index:
                continue
            lig_entries: list[dict[str, object]] = next(
                (
                    e["ranked"]
                    for e in ranked.get("ligands", [])
                    if e["index"] == lig.index
                ),
                [],
            )
            if not lig_entries:
                raise typer.BadParameter(
                    f"score has no ranked poses for co-ligand {lig.index} ({lig.name})"
                )
            row = lig_entries[min(rank - 1, len(lig_entries) - 1)]
            sdf2 = pose_files.get(str(row["pose_id"]))
            mol2 = (
                next(
                    (m for m in Chem.SDMolSupplier(str(sdf2), removeHs=False) if m is not None),
                    None,
                )
                if sdf2 is not None
                else None
            )
            if mol2 is None:
                raise typer.BadParameter(
                    f"could not load co-ligand pose {row['pose_id']!r} for MODEL {rank}"
                )
            ligand_poses.append(
                LigandPose(
                    ligand_index=lig.index,
                    ligand_name=lig.name,
                    mol=mol2,
                    lscore=float(row["lscore"]),  # type: ignore[arg-type]
                )
            )
        # Surface ranker provenance + pocket pLDDT in the REMARK lines.
        # Reviewers/organizers see a one-line breakdown explaining what's
        # behind LSCORE — pocket-confidence vs. consensus vs. ranker — which
        # is the cheapest hallucination tell when ligand-confidence looks fine.
        # A second REMARK enumerates per-residue pocket pLDDT so a single
        # poorly-modelled side chain can be spotted without re-reading the CIF.
        plddt_p = ranked_row.get("plddt_pocket")
        cs = ranked_row.get("consensus_score")
        rk = ranked_row.get("ranker_score")
        n_lanes = ranked_row.get("n_distinct_sources")
        remark_bits = [
            f"pocket_pLDDT={float(plddt_p):.3f}" if isinstance(plddt_p, (int, float)) else None,
            f"consensus={float(cs):.3f}" if isinstance(cs, (int, float)) else None,
            f"ranker={float(rk):.3f}" if isinstance(rk, (int, float)) else None,
            f"lanes={n_lanes}" if isinstance(n_lanes, int) else None,
            # which conformation block this model belongs to, for ensemble targets
            f"conformation={1 if rank <= n_models // 2 else 2}"
            if ensemble_note is not None
            else None,
        ]
        summary_remark = " ".join(b for b in remark_bits if b)
        per_residue = ranked_row.get("pocket_residue_plddt")
        residue_remark = ""
        if isinstance(per_residue, list) and per_residue:
            tokens: list[str] = []
            for rec in per_residue:
                if not isinstance(rec, dict):
                    continue
                ch = rec.get("chain")
                resi = rec.get("resi")
                pl = rec.get("plddt")
                if ch is None or resi is None or pl is None:
                    continue
                tokens.append(f"{ch}:{resi}({float(pl):.2f})")
            if tokens:
                residue_remark = "pocket_residues=" + ",".join(tokens)
        split_remark = ensemble_note if (ensemble_note and rank == 1) else ""
        remark_lines = [s for s in (summary_remark, residue_remark, split_remark) if s]
        remark = "\n".join(remark_lines) if remark_lines else None
        receptor_text = primary_receptor.read_text(encoding="utf-8")
        # Template-track poses carry a non-target receptor; swap in the canonical
        # target receptor (same canonical frame) so chain A matches the subunit.
        if (
            has_protein_chain
            and canonical_target_receptor is not None
            and not _receptor_matches_target(receptor_text, target)
        ):
            receptor_text = canonical_target_receptor
        # CASP RNA-target convention: chain id is "0" (column 22), not the
        # cofolders' default "A". Remap when every receptor chain in the spec
        # is a nucleic acid; otherwise leave the cofolder ids untouched.
        nucleic = [ch for ch in target.chains if ch.molecule_type in {"rna", "dna"}]
        if nucleic and len(target.chains) == len(nucleic) == 1:
            receptor_text = _remap_chain_id(receptor_text, "0")
        elif nucleic and has_protein_chain:
            # Mixed protein-nucleic complex (M*): normalize every chain id to the
            # target's canonical scheme (RNA numeric, protein alphabetic) so the
            # verifier can match each chain to a subunit. Cofolder lanes disagree
            # on labeling — some put RNA under alphabetic ids, which is rejected.
            receptor_text = _remap_chains_to_target(receptor_text, target)
        models.append(
            ModelBlock(
                receptor_pdb=receptor_text,
                ligand_poses=ligand_poses,
                affinity_value=(
                    affinity_kd_nm if rank == 1 and affinity_kd_nm is not None else None
                ),
                affinity_unit="aa" if rank == 1 and affinity_kd_nm is not None else None,
                remark=remark,
                model_index=model_number_for_position(rank),
                parent_pdb_id="N/A",
            )
        )

    if not models:
        raise typer.BadParameter("no MODEL blocks could be assembled — check pose paths")

    submission = LgSubmission(
        target=target,
        author_code=author_code,
        method_lines=list(method_lines),
        models=models,
        max_models=n_models,
    )
    out_path = write_lg(submission, out)
    result = validate_lg_file(out_path, max_models=n_models)
    if not result.ok:
        table = Table(title=f"LG validation issues: {out_path}")
        table.add_column("severity", style="red")
        table.add_column("line", justify="right")
        table.add_column("message")
        for issue in result.issues:
            table.add_row(issue.severity, str(issue.line_no), issue.message)
        console.print(table)
        raise typer.Exit(1)

    append_stage(
        run_dir / "manifest.json",
        "submit",
        {
            "lg_path": str(out_path),
            "n_models": len(models),
            "primary_ligand_index": primary.index,
            "affinity_kd_nm": affinity_kd_nm,
            "validated": True,
            "n_stereo_rejected_poses": len(stereo_dropped),
        },
    )
    aff_str = f"{affinity_kd_nm:.3g} nM" if affinity_kd_nm else "none"
    console.print(
        f"[green]LG OK[/green] {out_path}  (models={len(models)}, affinity={aff_str})"
    )
    return out_path


# ---------------------------------------------------------------------------
# CLI commands. Thin wrappers over the stage helpers above.
# ---------------------------------------------------------------------------


@app.command()
def parse(
    target_yaml: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    runs_root: Path = typer.Option(Path("runs"), help="Run tree root."),
    n_conformers: int = typer.Option(5, help="Conformers per ligand (RDKit ETKDGv3)."),
    seed: int = typer.Option(0xC457, help="Embedding seed."),
    preset: str | None = typer.Option(None, help="Preset name to record in manifest."),
) -> None:
    """Parse a target spec YAML and stage normalized inputs under runs/<id>/input/."""
    _stage_parse(
        target_yaml,
        runs_root=runs_root,
        n_conformers=n_conformers,
        seed=seed,
        preset=preset,
    )


@app.command()
def search(
    target_id: str,
    runs_root: Path = typer.Option(Path("runs"), help="Run tree root."),
    templates_dir_path: Path = typer.Option(
        Path("data/templates"),
        "--templates-dir",
        help="Template DB tree.",
    ),
    e_value: float = typer.Option(1.0e-3, help="MMseqs2 e-value (axis-S)."),
    max_seqs: int = typer.Option(200, help="MMseqs2 --max-seqs (axis-S)."),
    sensitivity: float = typer.Option(7.5, help="MMseqs2 -s sensitivity."),
    min_tanimoto: float = typer.Option(0.40, help="axis-L Tanimoto threshold."),
    min_mcs_ratio: float = typer.Option(0.40, help="axis-L MCS ratio threshold."),
    keep_top_k: int = typer.Option(25, help="Max hits in the shortlist."),
    skip_axis_s: bool = typer.Option(
        False, help="Skip MMseqs2 (axis-S); useful when the binary isn't installed yet."
    ),
    axis_f_query: Path | None = typer.Option(
        None,
        "--axis-f-query",
        help="Query PDB / mmCIF for axis-F (Foldseek). Skip flag = no axis-F.",
    ),
    axis_f_e_value: float = typer.Option(1.0e-2, help="axis-F Foldseek e-value."),
    axis_f_max_seqs: int = typer.Option(200, help="axis-F --max-seqs."),
    template_cutoff_date: str | None = typer.Option(
        None,
        "--template-cutoff-date",
        help=(
            "Drop shortlist hits whose PDB release date is after this ISO date "
            "(YYYY-MM-DD). Use the CASP17 release date for the target to defeat "
            "post-cutoff template leakage."
        ),
    ),
    drop_unknown_date: bool = typer.Option(
        True,
        "--drop-unknown-date/--keep-unknown-date",
        help="With --template-cutoff-date, drop hits whose release date is unknown "
        "(default ON for CASP safety). Pass --keep-unknown-date to allow them.",
    ),
) -> None:
    """Run available search axes (S + F + L), merge, write the shortlist."""
    _stage_search(
        target_id,
        runs_root=runs_root,
        templates_dir=templates_dir_path,
        e_value=e_value,
        max_seqs=max_seqs,
        sensitivity=sensitivity,
        min_tanimoto=min_tanimoto,
        min_mcs_ratio=min_mcs_ratio,
        keep_top_k=keep_top_k,
        skip_axis_s=skip_axis_s,
        axis_f_query=axis_f_query,
        axis_f_e_value=axis_f_e_value,
        axis_f_max_seqs=axis_f_max_seqs,
        template_cutoff_date=template_cutoff_date,
        drop_unknown_date=drop_unknown_date,
    )


@app.command()
def fold(
    target_id: str,
    models: str = typer.Option("boltz2", help="Comma-separated cofolders to run."),
    diffusion_samples: int = typer.Option(5, help="Boltz: --diffusion_samples"),
    recycling_steps: int = typer.Option(3, help="Boltz: --recycling_steps"),
    sampling_steps: int = typer.Option(200, help="Boltz: --sampling_steps"),
    runs_root: Path = typer.Option(Path("runs"), help="Run tree root."),
    msa_mode: str = typer.Option(
        "server",
        help=(
            "Boltz MSA mode: empty | server | file (file requires per-chain a3m). "
            "Default 'server' uses the ColabFold MSA endpoint and gives a "
            "much stronger fold than 'empty'."
        ),
    ),
    dry_run: bool = typer.Option(
        False,
        help="Build the Boltz input.yaml and print the command, but don't invoke the model.",
    ),
    seeds: int = typer.Option(
        1,
        help=(
            "Number of independent seeds per cofolder. Boltz scales "
            "diffusion_samples by this factor; Chai-1/Protenix run N times "
            "with seeds = base_seed + i."
        ),
    ),
    base_seed: int = typer.Option(0xC457, help="Starting seed for multi-seed runs."),
    ligand_series: bool = typer.Option(
        False,
        "--ligand-series",
        help="Fan out one Boltz input per ligand for CASP L-series targets.",
    ),
) -> None:
    """Run Lane A cofolding for ``target_id``. Boltz-2 / Chai-1 / Protenix wired."""
    _stage_fold(
        target_id,
        runs_root=runs_root,
        models=models,
        diffusion_samples=diffusion_samples,
        recycling_steps=recycling_steps,
        sampling_steps=sampling_steps,
        msa_mode=msa_mode,
        seeds=seeds,
        base_seed=base_seed,
        dry_run=dry_run,
        ligand_series=ligand_series,
    )


@app.command()
def dock(
    target_id: str,
    runs_root: Path = typer.Option(Path("runs"), help="Run tree root."),
    templates_dir_path: Path = typer.Option(
        Path("data/templates"),
        "--templates-dir",
        help="Template DB tree.",
    ),
    holo_cif_dir: Path = typer.Option(
        Path("data/templates/_raw/holo_pdb_cif"),
        help="Directory of holo PDB mmCIFs (.cif.gz).",
    ),
    max_hits_per_ligand: int = typer.Option(8, help="Cap on Lane B hits per target ligand."),
    min_mcs_ratio: float = typer.Option(0.40, help="Drop axis-L hits below this MCS ratio."),
    skip_lane_b: bool = typer.Option(False, help="Skip template alignment (Lane B)."),
    pocket_hint: Path | None = typer.Option(
        None,
        "--pocket-hint",
        help="Optional pocket_hint.yaml with manual binding-site centres.",
    ),
    cluster_cutoff_a: float = typer.Option(4.0, help="Pocket clustering cutoff (A)."),
    cross_source_dedupe_a: float = typer.Option(6.0, help="Cross-source dedupe cutoff (A)."),
    max_pockets: int = typer.Option(8, help="Max pockets to keep."),
    enable_lane_c: bool = typer.Option(False, help="Run Vina (Lane C). Requires Meeko."),
    vina_box_size: float = typer.Option(22.0, help="Vina box edge length (A)."),
    vina_exhaustiveness: int = typer.Option(32, help="Vina --exhaustiveness."),
    vina_num_modes: int = typer.Option(9, help="Vina --num_modes."),
    enumerate_microstates: bool = typer.Option(
        False,
        "--enumerate-microstates",
        help=(
            "Generate ligand protomers/tautomers around --ph and dock each. "
            "Adds ~Nx Lane C runtime (N = --max-microstates)."
        ),
    ),
    max_microstates: int = typer.Option(
        3, help="Cap on enumerated ligand microstates (incl. original)."
    ),
    ph: float = typer.Option(7.4, help="Target pH for protonation/PROPKA report."),
    enable_gnina_refine: bool = typer.Option(
        False,
        "--enable-gnina-refine",
        help="Refine top Vina poses with GNINA flex-residue minimization (induced-fit).",
    ),
    gnina_flexdist_a: float = typer.Option(
        4.0, help="GNINA --flexdist Å radius for flexible side chains around the seed ligand."
    ),
    gnina_refine_top_k: int = typer.Option(
        5, help="Per-ligand cap on Vina seeds passed into GNINA refinement."
    ),
    enable_diffdock: bool = typer.Option(
        False,
        "--enable-diffdock",
        help="Run DiffDock-L ML-based docking. GPU-only.",
    ),
    diffdock_samples: int = typer.Option(
        10, help="DiffDock-L --samples_per_complex when enabled."
    ),
    diffdock_top_k: int = typer.Option(
        5, help="Per-ligand cap on DiffDock-L poses retained."
    ),
) -> None:
    """Run Lane B (template alignment) + pocket detection + optional Lane C (Vina)."""
    _stage_dock(
        target_id,
        runs_root=runs_root,
        templates_dir=templates_dir_path,
        holo_cif_dir=holo_cif_dir,
        max_hits_per_ligand=max_hits_per_ligand,
        min_mcs_ratio=min_mcs_ratio,
        skip_lane_b=skip_lane_b,
        pocket_hint=pocket_hint,
        cluster_cutoff_a=cluster_cutoff_a,
        cross_source_dedupe_a=cross_source_dedupe_a,
        max_pockets=max_pockets,
        enable_lane_c=enable_lane_c,
        vina_box_size=vina_box_size,
        vina_exhaustiveness=vina_exhaustiveness,
        vina_num_modes=vina_num_modes,
        enumerate_microstates=enumerate_microstates,
        max_microstates=max_microstates,
        ph=ph,
        enable_gnina_refine=enable_gnina_refine,
        gnina_flexdist_a=gnina_flexdist_a,
        gnina_refine_top_k=gnina_refine_top_k,
        enable_diffdock=enable_diffdock,
        diffdock_samples=diffdock_samples,
        diffdock_top_k=diffdock_top_k,
    )


@app.command()
def score(
    target_id: str,
    runs_root: Path = typer.Option(Path("runs"), help="Run tree root."),
    rmsd_cutoff_a: float = typer.Option(2.0, help="Consensus clustering cutoff (A)."),
    keep_top_k: int = typer.Option(
        200,
        help=(
            "Candidate pool size kept in ranked.json. "
            "submit's diversity selector picks 5 from this pool."
        ),
    ),
) -> None:
    """Stages 4-7: PoseBusters validity + consensus + ranker + affinity."""
    _stage_score(
        target_id,
        runs_root=runs_root,
        rmsd_cutoff_a=rmsd_cutoff_a,
        keep_top_k=keep_top_k,
    )


@app.command("prepare-receptors")
def prepare_receptors(
    target_yaml: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    ensemble_yaml: Path | None = typer.Option(
        None,
        "--ensemble",
        help="Reference-state YAML. Defaults to receptor_ensembles.yaml next to target YAML.",
    ),
    runs_root: Path = typer.Option(Path("runs"), help="Run tree root."),
) -> None:
    """Materialize audited experimental receptor references; never runs docking."""
    from casp17.dock.receptor_prep import prepare_reference_ensemble
    from casp17.io.target import load_target

    target = load_target(target_yaml)
    config = ensemble_yaml or target_yaml.with_name("receptor_ensembles.yaml")
    if not config.is_file():
        raise typer.BadParameter(f"reference ensemble config missing: {config}")
    run_dir = runs_root / target.target_id
    results = prepare_reference_ensemble(
        target_yaml=target_yaml, ensemble_yaml=config, out_dir=run_dir / "receptor"
    )
    manifest = run_dir / "manifest.json"
    if manifest.is_file():
        append_stage(
            manifest,
            "receptor.prepare",
            {
                "ensemble_yaml": str(config),
                "states": [
                    {
                        "state_id": item.state_id,
                        "preparation": str(item.preparation_json.relative_to(run_dir)),
                        "docking_status": "blocked_pending_protocol",
                    }
                    for item in results
                ],
            },
        )
    for item in results:
        console.print(f"[cyan]{item.state_id}[/cyan] -> {item.preparation_json}")


@app.command("series-preflight")
def series_preflight(
    target_yaml: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    out: Path = typer.Option(..., help="Path for the structured readiness report."),
    ranked_json: Path | None = typer.Option(None, help="Optional score/ranked.json."),
    provenance_json: Path | None = typer.Option(None, help="Screening provenance sidecar."),
    gateway_contract_json: Path | None = typer.Option(
        None, help="Verified Prediction Center gateway contract JSON."
    ),
) -> None:
    """Write fail-closed ligand-series submission readiness report."""
    from casp17.io.target import load_target
    from casp17.submit.series_preflight import preflight_series_submission, write_series_preflight

    report = preflight_series_submission(
        load_target(target_yaml),
        ranked_json=ranked_json,
        provenance_json=provenance_json,
        gateway_contract_json=gateway_contract_json,
    )
    write_series_preflight(report, out)
    state = "ready" if report.ready else "blocked"
    console.print(f"[{'green' if report.ready else 'yellow'}]{state}[/] -> {out}")
    for issue in report.issues:
        console.print(f"  - {issue.code}: {issue.message}")


@app.command("series-stage1")
def series_stage1(
    target_yaml: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    runs_root: Path = typer.Option(Path("runs"), help="Run tree root."),
    group: int = typer.Option(172, help="CASP modeling group number."),
    fold_root: Path | None = typer.Option(
        None,
        help="Boltz-2 fold output root. Defaults to runs/<id>/fold/boltz2.",
    ),
    out: Path | None = typer.Option(
        None,
        help="Output path for the bind.txt file. Defaults to submissions/<id>LG<group>.bind.txt.",
    ),
    gnina_json: Path | None = typer.Option(
        None,
        help="Optional GNINA CNNscore map ({index: cnn_score}) to blend into the ranking. "
        "Defaults to runs/<id>/score/gnina_cnn.json if present.",
    ),
) -> None:
    """Build CASP stage-1 bind.txt for a ligand-series supertarget.

    Reads Boltz-2 affinity outputs from the series fold and writes one
    whitespace-separated row per ligand: casp_id  prob  [pocket_residues].
    Ligands with no fold output are written with prob=0.00. When a GNINA CNNscore
    map is available it is blended into the ranking (see fuse_binding_scores).
    """
    from casp17.io.target import load_target
    from casp17.score.binding_screen import (
        LigandBindingResult,
        extract_ligand_binding,
        format_bind_txt,
        fuse_binding_scores,
    )

    target = load_target(target_yaml)
    if target.experiment != "ligand_series":
        raise typer.BadParameter(
            f"target {target.target_id!r} has experiment={target.experiment!r}; "
            "series-stage1 requires experiment='ligand_series'."
        )

    run_dir = runs_root / target.target_id
    effective_fold_root = fold_root if fold_root is not None else run_dir / "fold" / "boltz2"
    work_dir = run_dir / "score" / "_binding_screen_scratch"
    work_dir.mkdir(parents=True, exist_ok=True)

    effective_out = (
        out if out is not None
        else Path("submissions") / f"{target.target_id}LG{group}.bind.txt"
    )
    effective_out.parent.mkdir(parents=True, exist_ok=True)

    results: list[LigandBindingResult] = []
    n_folded = 0
    n_missing = 0

    for lig in sorted(target.ligands, key=lambda lg: lg.index):
        result = extract_ligand_binding(
            effective_fold_root,
            lig.index,
            lig.name,
            lig.name,
            lig.smiles,
            work_dir=work_dir,
        )
        if result is not None:
            results.append(result)
            n_folded += 1
        else:
            results.append(
                LigandBindingResult(
                    ligand_index=lig.index,
                    casp_id=lig.name,
                    prob=0.0,
                    pocket_residues=[],
                )
            )
            n_missing += 1

    # Attach GNINA CNNscore (orthogonal physics signal) when available, so the
    # blend becomes 3-way. Defaults to the run's gnina_cnn.json.
    effective_gnina = gnina_json if gnina_json is not None else run_dir / "score" / "gnina_cnn.json"
    n_cnn = 0
    if effective_gnina.is_file():
        cnn_map = json.loads(effective_gnina.read_text(encoding="utf-8"))
        for r in results:
            v = cnn_map.get(str(r.ligand_index))
            if isinstance(v, (int, float)):
                r.cnn_score = float(v)
                n_cnn += 1

    fuse_binding_scores(results)  # rank-fuse raw_prob + iptm + cnn into the final score

    bind_txt = format_bind_txt(results)
    effective_out.write_text(bind_txt, encoding="utf-8")

    # Transparency sidecar: raw affinity prob, interface iptm, and fused score
    # per ligand, so the blend can be audited or re-weighted without re-folding.
    detail_path = run_dir / "score" / "stage1_detail.json"
    detail_path.parent.mkdir(parents=True, exist_ok=True)
    detail_path.write_text(
        json.dumps(
            [
                {
                    "casp_id": r.casp_id,
                    "index": r.ligand_index,
                    "raw_prob": round(r.raw_prob, 4),
                    "iptm": round(r.iptm, 4) if r.iptm is not None else None,
                    "cnn_score": round(r.cnn_score, 4) if r.cnn_score is not None else None,
                    "fused_score": round(r.prob, 4),
                    "n_pocket": len(r.pocket_residues),
                }
                for r in sorted(results, key=lambda x: x.ligand_index)
            ],
            indent=2,
        ),
        encoding="utf-8",
    )

    console.print(
        f"[green]bind.txt[/green] -> {effective_out}  "
        f"(folded={n_folded}, missing={n_missing}, cnn={n_cnn}, total={len(results)}); "
        f"detail -> {detail_path}"
    )


@app.command("series-stage2")
def series_stage2(
    target_id: str = typer.Argument(..., help="Ligand-series supertarget id, e.g. L01."),
    specs: Path = typer.Option(
        ...,
        exists=True,
        dir_okay=False,
        help="Organizers' phase-2 complex table, e.g. L01.smiles.stage2.csv.",
    ),
    smiles_dir: Path | None = typer.Option(
        None,
        help="Directory of the organizers' <casp_id>.smiles.txt files (from "
        "L0x.smiles.tgz). When given, the CSV expansion is verified against them.",
    ),
    runs_root: Path = typer.Option(Path("runs"), help="Run tree root."),
    fold_root: Path | None = typer.Option(
        None, help="Phase-2 fold root. Defaults to runs/<id>/fold/boltz2."
    ),
    group: int = typer.Option(172, help="CASP modeling group number."),
    author_code: str = typer.Option("XXXX-XXXX-XXXX", help="CASP author registration code."),
    method_lines: list[str] = typer.Option(
        [
            "CASP17_own ligand-series pipeline: Boltz-2 cofolding of the whole complex, all stoichiometric copies of the fragment plus the constitutive cofactor (Zn for BFT1, SFG for MmaA1)",
            "Receptor MSA from the ColabFold server, shared across every complex; pose = highest-confidence diffusion sample passing stereo, copy-separation and PoseBusters gates",
            "LSCORE = Boltz-2 per-ligand interface ipTM; pipeline configured and executed via Claude Code agentic decision-making",
        ],
        "--method",
        help="One METHOD line; pass --method multiple times to add more.",
    ),
    out_dir: Path | None = typer.Option(
        None, help="Where to stage model files. Defaults to submissions/<id>_phase2."
    ),
    tarball: Path | None = typer.Option(
        None, help="Tarball path. Defaults to submissions/<id>LG<group>.tgz."
    ),
    pack: bool = typer.Option(
        True, help="Pack the tarball after writing models. Disable to inspect files first."
    ),
) -> None:
    """Build the ligand-series phase-2 pose submission (one LG file per complex).

    Each file mirrors the organizers' per-complex SMILES file row for row: one
    LIGAND record per crystallographic copy of the fragment, then the cofactor.
    """
    from casp17.io.series_spec import load_complex_specs
    from casp17.submit.series_stage2 import build_stage2_models, pack_tarball, resolve_folds

    run_dir = runs_root / target_id
    effective_fold_root = fold_root if fold_root is not None else run_dir / "fold" / "boltz2"
    effective_out_dir = out_dir if out_dir is not None else Path("submissions") / f"{target_id}_phase2"
    effective_tarball = (
        tarball if tarball is not None else Path("submissions") / f"{target_id}LG{group}.tgz"
    )

    complex_specs = load_complex_specs(specs, smiles_dir=smiles_dir)
    folds = resolve_folds(complex_specs, effective_fold_root)
    report = build_stage2_models(
        target_id=target_id,
        group=group,
        author_code=author_code,
        method_lines=method_lines,
        folds=folds,
        out_dir=effective_out_dir,
        work_dir=run_dir / "submission" / "_phase2_scratch",
    )

    console.print(
        f"complexes={len(complex_specs)}  models={len(report.written)}  "
        f"unresolved={len(report.unresolved)}  invalid={len(report.invalid)}  "
        f"-> {report.models_dir}"
    )
    for fold in report.unresolved:
        console.print(f"  [yellow]unresolved[/yellow] {fold.spec.casp_id}: {fold.blocker}")
    for name, errors in report.invalid:
        console.print(f"  [red]invalid[/red] {name}: {errors[0] if errors else 'no usable sample'}")
    for name, rank in report.fallbacks:
        console.print(f"  [yellow]fallback[/yellow] {name}: used sample rank {rank + 1}")
    for name, flags in report.pose_flags.items():
        console.print(f"  [yellow]flagged[/yellow] {name}: no clean sample; kept with " + ", ".join(flags))

    if pack:
        if not report.ok:
            console.print(
                "[red]refusing to pack[/red]: resolve the reported issues first, "
                "or re-run with --no-pack to inspect the staged models."
            )
            raise typer.Exit(1)
        path = pack_tarball(report.models_dir, effective_tarball)
        console.print(f"[green]tarball[/green] -> {path}")


@app.command("series-stage2-verify")
def series_stage2_verify(
    target_id: str = typer.Argument(..., help="Ligand-series supertarget id, e.g. L01."),
    specs: Path = typer.Option(
        ...,
        exists=True,
        dir_okay=False,
        help="Organizers' phase-2 complex table, e.g. L01.smiles.stage2.csv.",
    ),
    smiles_dir: Path | None = typer.Option(
        None, help="Directory of the organizers' <casp_id>.smiles.txt files."
    ),
    models_dir: Path | None = typer.Option(
        None, help="Staged models. Defaults to submissions/<id>_phase2/<id>."
    ),
    group: int = typer.Option(172, help="CASP modeling group number."),
    author_code: str = typer.Option("XXXX-XXXX-XXXX", help="CASP author registration code."),
) -> None:
    """Re-verify a staged phase-2 bundle against the published complex table.

    Expectations are re-derived from the organizers' files, not from the
    builder's bookkeeping, so a confidently wrong build still fails here.
    """
    from casp17.io.series_spec import load_complex_specs
    from casp17.submit.series_phase2_verify import verify_bundle

    effective_models = (
        models_dir
        if models_dir is not None
        else Path("submissions") / f"{target_id}_phase2" / target_id
    )
    if not effective_models.is_dir():
        raise typer.BadParameter(f"staged models not found: {effective_models}")

    report = verify_bundle(
        load_complex_specs(specs, smiles_dir=smiles_dir),
        effective_models,
        target_id=target_id,
        group=group,
        author_code=author_code,
    )
    console.print(
        f"{target_id}: checked {report.n_checked}/{report.n_expected} members, "
        f"{len(report.issues)} with issues"
    )
    for name, messages in sorted(report.issues.items()):
        for message in messages:
            console.print(f"  [red]{name}[/red]: {message}")
    if not report.ok:
        raise typer.Exit(1)
    console.print("[green]bundle verified[/green]")


@app.command()
def submit(
    target_id: str,
    out: Path = typer.Option(..., help="Path to write the LG file."),
    runs_root: Path = typer.Option(Path("runs"), help="Run tree root."),
    author_code: str = typer.Option("XXXX-XXXX-XXXX", help="CASP author registration code."),
    method_lines: list[str] = typer.Option(
        [
            "CASP17_own ensemble pipeline (Boltz-2 + Chai-1 + Protenix) for RNA-ligand pose prediction",
            "Cluster representative = highest ranker_score + pLDDT_pocket per cluster; 5 MODELs selected by lane (cofolder) diversity + spatial MMR",
            "Pipeline configured and executed via Claude Code agentic decision-making",
        ],
        "--method",
        help="One METHOD line; pass --method multiple times to add more.",
    ),
    enable_relax: bool = typer.Option(
        False,
        "--enable-relax",
        help="OpenMM minimize the top-5 (receptor, ligand) pairs before writing the LG file.",
    ),
    relax_max_iter: int = typer.Option(
        200, help="OpenMM minimize iterations per pose."
    ),
    n_models: int = typer.Option(
        5,
        "--n-models",
        help=(
            "MODEL count. Multi-conformation ('Ensmbl') targets such as T2451 "
            "accept 10, numbered 1-5 then 6,7,8,9,0; every other target caps at 5."
        ),
    ),
) -> None:
    """Build and validate the LG submission (Stage 8)."""
    _stage_submit(
        target_id,
        out=out,
        runs_root=runs_root,
        author_code=author_code,
        method_lines=list(method_lines),
        enable_relax=enable_relax,
        relax_max_iter=relax_max_iter,
        n_models=n_models,
    )


_PRESET_FOLD_DEFAULTS: dict[str, tuple[str, int, int]] = {
    # (cofolders, seeds-per-cofolder, diffusion-samples-per-call)
    "fast": ("boltz2", 1, 3),
    "balanced": ("boltz2,chai1", 2, 5),
    "quality": ("boltz2,boltz2x,chai1,protenix", 5, 5),
}


def _preset_fold_defaults(preset: str) -> tuple[str, int, int]:
    """Return ``(cofold_models, seeds, diffusion_samples)`` for a preset.

    Unknown presets fall back to the ``balanced`` defaults so a typo never
    silently degrades to single-seed Boltz.
    """
    return _PRESET_FOLD_DEFAULTS.get(preset, _PRESET_FOLD_DEFAULTS["balanced"])


def _first_fold_receptor(run_dir: Path) -> Path | None:
    """Return a Lane A predicted receptor PDB for use as the axis-F query."""
    fold_dir = run_dir / "fold"
    if not fold_dir.is_dir():
        return None
    for variant_dir in sorted(fold_dir.iterdir()):
        staged = variant_dir / "staged"
        if not staged.is_dir():
            continue
        for cif in sorted(staged.glob("model_*.cif")):
            return cif
    return None


@app.command(name="run")
def run_pipeline(
    target_yaml: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    runs_root: Path = typer.Option(Path("runs"), help="Run tree root."),
    preset: str = typer.Option("balanced", help="fast | balanced | quality"),
    only: str | None = typer.Option(None, help="Comma-separated stage list to run"),
    skip: str | None = typer.Option(None, help="Comma-separated stage list to skip"),
    cofold_models: str | None = typer.Option(
        None,
        help=(
            "Cofolders for the fold stage. Overrides the preset default "
            "(fast=boltz2, balanced=boltz2+chai1, quality=boltz2+boltz2x+chai1+protenix)."
        ),
    ),
    seeds: int | None = typer.Option(
        None,
        help=(
            "Independent seeds per cofolder. Overrides the preset default "
            "(fast=1, balanced=2, quality=5). Applies to every cofolder."
        ),
    ),
    base_seed: int = typer.Option(0xC457, help="Starting seed for multi-seed runs."),
    diffusion_samples: int | None = typer.Option(
        None,
        help=(
            "Diffusion samples per cofolder call. Overrides preset "
            "(fast=3, balanced=5, quality=5)."
        ),
    ),
    holo_cif_dir: Path = typer.Option(
        Path("data/templates/_raw/holo_pdb_cif"),
        help="Holo PDB mmCIFs (Lane B).",
    ),
    pass2_search: bool = typer.Option(
        True,
        help="After fold, re-run search with the predicted receptor as axis-F query.",
    ),
    enable_lane_c: bool = typer.Option(False, help="Run Vina (Lane C). Requires Meeko."),
    ligand_series: bool = typer.Option(
        False,
        "--ligand-series",
        help="Run CASP L-series mode: one Boltz-family job per ligand.",
    ),
    pocket_hint: Path | None = typer.Option(
        None,
        "--pocket-hint",
        help="Optional pocket_hint.yaml with manual binding-site centres.",
    ),
    out_lg: Path | None = typer.Option(
        None, help="Path to write the final LG file. Defaults to submissions/<id>.lg."
    ),
    author_code: str = typer.Option("XXXX-XXXX-XXXX"),
    wandb: bool = typer.Option(
        False,
        "--wandb",
        help=(
            "Push the manifest + summary to Weights & Biases. "
            "Requires WANDB_API_KEY (or WANDB_MODE=offline)."
        ),
    ),
) -> None:
    """End-to-end orchestrator: parse -> search (pass 1) -> fold ->
    search (pass 2 with axis-F) -> dock -> score -> submit.

    Pass 2 search is what unlocks the structural axis: axis-F (Foldseek) needs
    a query structure, and the cheapest way to get one is the cofolder's first
    sample. The orchestrator wires them together so a single command produces
    a 3-axis shortlist + Lane B + Lane A consensus + LG submission.
    """
    if only is not None and skip is not None:
        raise typer.BadParameter("--only and --skip are mutually exclusive")
    pipeline = ["parse", "search", "fold", "dock", "score", "submit"]
    if only is not None:
        wanted = {s.strip() for s in only.split(",") if s.strip()}
        unknown = wanted - set(pipeline)
        if unknown:
            raise typer.BadParameter(f"unknown stages in --only: {sorted(unknown)}")
        stages = [s for s in pipeline if s in wanted]
    elif skip is not None:
        skipped = {s.strip() for s in skip.split(",") if s.strip()}
        unknown = skipped - set(pipeline)
        if unknown:
            raise typer.BadParameter(f"unknown stages in --skip: {sorted(unknown)}")
        stages = [s for s in pipeline if s not in skipped]
    else:
        stages = list(pipeline)

    # parse always runs first because every later stage reads target.json.
    target = _stage_parse(target_yaml, runs_root=runs_root, preset=preset)
    target_id = target.target_id
    run_dir = runs_root / target_id

    preset_models, preset_seeds, preset_diffusion = _preset_fold_defaults(preset)
    if ligand_series:
        effective_models = cofold_models if cofold_models is not None else "boltz2"
    else:
        effective_models = cofold_models if cofold_models is not None else preset_models
    effective_seeds = seeds if seeds is not None else preset_seeds
    effective_diffusion = (
        diffusion_samples if diffusion_samples is not None else preset_diffusion
    )

    if "search" in stages:
        _stage_search(target_id, runs_root=runs_root)
    if "fold" in stages:
        _stage_fold(
            target_id,
            runs_root=runs_root,
            models=effective_models,
            seeds=effective_seeds,
            base_seed=base_seed,
            diffusion_samples=effective_diffusion,
            ligand_series=ligand_series,
        )
    if "search" in stages and "fold" in stages and pass2_search:
        # Pass 2: refine the shortlist with axis-F now that we have a structure.
        receptor_query = _first_fold_receptor(run_dir)
        if receptor_query is not None:
            console.print(
                f"[cyan]search pass 2[/cyan] axis-F query -> {receptor_query.relative_to(run_dir)}"
            )
            _stage_search(target_id, runs_root=runs_root, axis_f_query=receptor_query)
    if "dock" in stages:
        _stage_dock(
            target_id,
            runs_root=runs_root,
            holo_cif_dir=holo_cif_dir,
            enable_lane_c=enable_lane_c,
            pocket_hint=pocket_hint,
        )
    if "score" in stages:
        _stage_score(target_id, runs_root=runs_root)
    if "submit" in stages:
        from casp17.submit.method_lines import derive_method_lines

        out_path = out_lg or repo_root() / "submissions" / f"{target_id}.lg"
        auto_lines = derive_method_lines(run_dir / "manifest.json", preset=preset)
        _stage_submit(
            target_id,
            out=out_path,
            runs_root=runs_root,
            author_code=author_code,
            method_lines=auto_lines,
        )
        console.print(f"[green]done[/green] manifest -> {run_dir / 'manifest.json'}")

    if wandb:
        from casp17.runtime.wandb import log_run

        log_run(
            manifest_path=run_dir / "manifest.json",
            target_id=target_id,
            preset=preset,
        )


@app.command(name="diff-submission")
def diff_submission(
    a_path: Path = typer.Argument(..., exists=True, dir_okay=False),
    b_path: Path = typer.Argument(..., exists=True, dir_okay=False),
    a_label: str = typer.Option("A", "--a-label"),
    b_label: str = typer.Option("B", "--b-label"),
) -> None:
    """Compare two LG submissions: per-MODEL LSCORE / Kd / RMSD diff."""
    from casp17.submit.diff import diff_lg_files, render_markdown

    rows = diff_lg_files(a_path, b_path)
    if not rows:
        console.print("[yellow]no comparable MODEL/LIGAND rows[/yellow]")
        raise typer.Exit(0)
    print(render_markdown(rows, a_label=a_label, b_label=b_label))


@app.command(name="solvent-model")
def solvent_model(
    target_id: str = typer.Argument(..., help="Solvent target id, e.g. R2386."),
    template: Path = typer.Option(
        ..., exists=True, dir_okay=False, help="Organizer template PDB (view=template)."
    ),
    out: Path = typer.Option(..., help="Path to write the TS submission."),
    scaffold_donor: list[str] = typer.Option(
        ["9C6I", "3G78"],
        "--scaffold-donor",
        help="PDB ids supplying RNA coordinates, in priority order.",
    ),
    solvent_donor: list[str] = typer.Option(
        ["3G78", "3IGI", "4FAR", "4FAU", "4E8Q", "3EOH", "9C6I", "9QU7", "9QU6"],
        "--solvent-donor",
        help="PDB ids whose ordered solvent is transferred.",
    ),
    donors_file: Path | None = typer.Option(
        None,
        "--donors-file",
        exists=True,
        dir_okay=False,
        help="Newline/comma-separated PDB ids to use as solvent donors, overriding the default.",
    ),
    cif_dir: Path = typer.Option(
        Path("data/templates/_raw/holo_pdb_cif"), help="Local mmCIF mirror."
    ),
    runs_root: Path = typer.Option(Path("runs"), help="Run tree root."),
    author_code: str = typer.Option("XXXX-XXXX-XXXX", help="CASP author registration code."),
    n_models: int = typer.Option(5, help="MODEL count (CASP caps TS at 5)."),
    max_sites: int = typer.Option(
        500, "--max-sites", help="Ligands per model; CASP asks for 500 on R2386."
    ),
    non_core: str | None = typer.Option(
        None,
        "--non-core",
        help="Residue ranges the assessors ignore, e.g. '6-7,56-60'. Defaults to the "
        "R2386 list for that target, empty otherwise.",
    ),
    alt_donor: str | None = typer.Option(
        None,
        "--alt-donor",
        help="Donor whose shell is transferred alone as one alternative model.",
    ),
    target_method: str | None = typer.Option(
        None,
        "--target-method",
        help="Experimental method of the target, e.g. 'ELECTRON MICROSCOPY'. Donors from "
        "another family are down-weighted; the un-prioritized ranking is still "
        "submitted as one of the models.",
    ),
) -> None:
    """Build the ordered-solvent TS submission for a water/ion target (Stage 8b)."""
    import gemmi

    from casp17.solvent.consensus import (
        apply_geometry_filter,
        cluster_sites,
        filter_with_alternates,
    )
    from casp17.solvent.model import graft_scaffold, load_template, render_solvent
    from casp17.solvent.select import (
        R2386_NON_CORE,
        compose_models,
        expand_ranges,
        parse_ranges,
        rank_sites,
    )
    from casp17.solvent.transfer import transfer_solvent
    from casp17.submit.ts_writer import TsModel, TsSubmission, serialize_ts
    from casp17.submit.validator import validate_ts_text

    def _is_pdb_id(token: str) -> bool:
        return len(token) == 4 and token[0].isdigit() and token.isalnum()

    def _cif(pdb_id: str) -> Path:
        # A donor may also be a local prediction (the 3' tail of R2386 has no
        # experimental structure), so accept a path as well as a PDB id.
        as_path = Path(pdb_id)
        if as_path.suffix in {".cif", ".pdb", ".gz"} or as_path.is_file():
            if not as_path.is_file():
                raise typer.BadParameter(f"{pdb_id}: file not found")
            return as_path
        for candidate in (cif_dir / f"{pdb_id.upper()}.cif.gz", cif_dir / f"{pdb_id.lower()}.cif.gz"):
            if candidate.is_file():
                return candidate
        raise typer.BadParameter(f"{pdb_id}: no mmCIF under {cif_dir}")

    if donors_file is not None:
        solvent_donor = [
            token.strip().upper()
            for token in donors_file.read_text(encoding="utf-8").replace(",", "\n").split()
            if token.strip()
        ]

    entries = load_template(template)
    donors: list[tuple[str, gemmi.Structure]] = []
    for pdb_id in scaffold_donor:
        path = _cif(pdb_id)
        structure = gemmi.read_structure(str(path))
        structure.setup_entities()
        structure.remove_alternative_conformations()
        # A donor given as a path is one of our own predictions; name it after the
        # file so METHOD stays readable and PARENT can tell it from a PDB entry.
        label = pdb_id.upper() if _is_pdb_id(pdb_id) else path.stem
        donors.append((label, structure))
    atom_block, coverage = graft_scaffold(entries, donors)
    console.print(
        f"[cyan]scaffold[/cyan] {coverage.n_modelled}/{coverage.n_residues} residues "
        f"from {', '.join(coverage.donors_used)}; gaps={list(coverage.missing_ranges)}"
    )

    scaffold = gemmi.read_pdb_string(atom_block)
    scaffold.setup_entities()

    sites: list = []
    sites_by_donor: dict[str, list] = {}
    donor_reports: list[dict[str, object]] = []
    for pdb_id in solvent_donor:
        donor_sites, report = transfer_solvent(_cif(pdb_id), scaffold=scaffold, donor_id=pdb_id.upper())
        sites.extend(donor_sites)
        sites_by_donor[report.donor] = donor_sites
        donor_reports.append(
            {
                "donor": report.donor,
                "resolution": report.resolution,
                "method": report.method,
                "n_sites": report.n_sites,
                "n_by_species": report.n_by_species,
                "dropped_components": report.n_dropped_components,
                "global_rmsd_a": report.global_rmsd_a,
                "matched_residues": report.matched_residues,
            }
        )
        console.print(
            f"  [cyan]{report.donor}[/cyan] res={report.resolution} "
            f"sites={report.n_sites} {report.n_by_species} dropped={report.n_dropped_components}"
        )

    clusters = cluster_sites(sites, target_method=target_method)
    filtered = apply_geometry_filter(clusters, scaffold)
    kept, rejected = filtered.kept, filtered.rejected
    _, alternate_positions = filter_with_alternates(clusters, scaffold)
    console.print(
        f"[cyan]consensus[/cyan] {len(sites)} transferred -> {len(clusters)} clusters -> "
        f"{len(kept)} kept + {len(alternate_positions)} alternate positions "
        f"(rejected {rejected})"
    )
    if not kept:
        raise typer.BadParameter("no solvent sites survived the geometry filter")

    if non_core is not None:
        ignored = expand_ranges(parse_ranges(non_core))
    elif target_id.upper() == "R2386":
        ignored = expand_ranges(R2386_NON_CORE)
    else:
        ignored = frozenset()

    alternates: list[tuple[str, list]] = []
    if target_method:
        # The method prior trades one species' recall for another's; the
        # organizers keep our best model, so the un-prioritized ranking rides
        # along rather than being replaced.
        neutral, neutral_alt = filter_with_alternates(cluster_sites(sites), scaffold)
        alternates.append(
            (
                "consensus without the method prior, alternate positions first",
                rank_sites(neutral_alt, ignored) + rank_sites(neutral, ignored),
            )
        )
    if alt_donor:
        alt_sites = sites_by_donor.get(alt_donor.upper())
        if not alt_sites:
            raise typer.BadParameter(f"{alt_donor}: not among the solvent donors")
        alt_pool = apply_geometry_filter(
            cluster_sites(alt_sites, target_method=target_method), scaffold
        ).kept
        alternates.append(
            (f"{alt_donor.upper()} shell alone, core-first", rank_sites(alt_pool, ignored))
        )

    # Every model fills the budget: the organizers scale a model's maximum score
    # by how far short of 500 ligands it falls, so a smaller, purer selection is
    # capped no matter how accurate it is.
    solvent_models = compose_models(
        kept,
        budget=max_sites,
        non_core=ignored,
        alternate_positions=alternate_positions,
        alternates=alternates,
    )[:n_models]
    variants = [(m.label, list(m.sites)) for m in solvent_models]

    max_score = max(c.score for c in kept)
    chain = entries[0].chain
    first_solvent_seqid = max(e.seqid for e in entries) + 1
    method_lines = [
        f"CASP17_own v{__version__} solvent-shell prediction",
        "RNA scaffold grafted onto the organizer template from "
        + ", ".join(f"{name}({coverage.per_donor.get(name, 0)}nt)" for name in coverage.donors_used),
        "Ordered solvent transferred per site on a local backbone frame from "
        + ", ".join(sorted({r["donor"] for r in donor_reports})),  # type: ignore[misc]
        "Ion surrogates normalized (Tl/Rb/Cs/NH4 -> K, Ca -> Mg); "
        "crystallization additives dropped; donors aligning to under 250 of the "
        "417 residues excluded as unreliable frames",
        "Site score = per-experiment-family share of donor weight (resolution-ramped), "
        "not a raw donor sum, so a numerous family cannot outvote a small one on count; "
        "clash / support / overlap filtered against the scaffold with "
        "coordination-distance-aware separation (Mg-O 2.07 A shell retained)",
        "Donor families weighted by agreement with the target's experimental method; "
        "leave-one-donor-out against a held-out cryoEM donor raises Mg recall from "
        "0.43 to 0.62 (precision 0.29 to 0.38) versus the unweighted consensus",
        "Separation cut-offs are the distances at which two solvent atoms cannot both be "
        "real in one structure, but transferred positions carry about an angstrom of "
        "error, so the displaced candidate is often a second ordered site rather than a "
        "duplicate; those alternate positions are re-filtered against the scaffold and "
        "submitted. Leave-one-donor-out over seven held-out donors: 340 solvent atoms "
        "recovered at this budget with them, 245 without",
        f"Every model carries the full {max_sites}-ligand budget because a short model is "
        "scored down in proportion; the five differ in where the sites come from: MODEL 1 "
        "alternate positions first then consensus fill, MODEL 2 both pools merged by "
        "score, MODEL 3 the consensus alone (no alternate positions), MODEL 4 the same "
        "without the method prior (higher K recall, 0.46 vs 0.33), MODEL 5 the single "
        "richest water donor's shell padded from the merged ranking",
        "Pipeline configured and executed via Claude Code agentic decision-making",
    ]
    models = [
        TsModel(
            atom_records=atom_block
            + render_solvent(
                group,
                chain=chain,
                first_seqid=first_solvent_seqid,
                max_score=max_score,
                start_serial=atom_block.count("\n"),
            ),
            # PARENT declares what the coordinates came from; the solvent donor
            # set is provenance for the shell and lives in METHOD instead. Only
            # released entries belong here — a donor of ours is not a template.
            parents=tuple(
                name.lower() for name in coverage.donors_used if _is_pdb_id(name)
            ),
            remark=(
                f"solvent_selection={label} n_sites={len(group)} "
                + " ".join(
                    f"{species}={sum(1 for c in group if c.species == species)}"
                    for species in ("MG", "K", "NA", "HOH")
                )
            ),
        )
        for label, group in variants
    ]

    body = serialize_ts(
        TsSubmission(
            target=target_id,
            author_code=author_code,
            method_lines=method_lines,
            models=models,
            max_models=n_models,
        )
    )
    result = validate_ts_text(body, max_models=n_models)
    if not result.ok:
        for issue in result.errors[:10]:
            console.print(f"[red]{issue}[/red]")
        raise typer.Exit(1)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(body, encoding="utf-8")

    run_dir = runs_root / target_id / "solvent"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "sites.json").write_text(
        json.dumps(
            {
                "target_id": target_id,
                "scaffold": {
                    "n_residues": coverage.n_residues,
                    "n_modelled": coverage.n_modelled,
                    "donors_used": list(coverage.donors_used),
                    "per_donor": coverage.per_donor,
                    "missing_ranges": [list(r) for r in coverage.missing_ranges],
                },
                "donors": donor_reports,
                "rejected": rejected,
                "budget": max_sites,
                "n_non_core_kept": sum(1 for c in kept if c.nearest_residue in ignored),
                "models": [
                    {
                        "model": i,
                        "selection": label,
                        "n_sites": len(group),
                        "n_by_species": {
                            s: sum(1 for c in group if c.species == s)
                            for s in ("MG", "K", "NA", "HOH")
                        },
                        "n_non_core": sum(
                            1 for c in group if c.nearest_residue in ignored
                        ),
                    }
                    for i, (label, group) in enumerate(variants, start=1)
                ],
                "clusters": [c.to_record() for c in kept],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    append_stage(
        runs_root / target_id / "manifest.json",
        "solvent",
        {
            "ts_path": str(out),
            "n_models": len(models),
            "n_template_atoms": sum(len(e.atoms) for e in entries),
            "scaffold_residues": f"{coverage.n_modelled}/{coverage.n_residues}",
            "n_sites_kept": len(kept),
            "budget": max_sites,
            "models": [
                {"model": i, "selection": label, "n_sites": len(group)}
                for i, (label, group) in enumerate(variants, start=1)
            ],
            "validated": True,
        },
    )
    for index, (label, group) in enumerate(variants, start=1):
        console.print(f"  MODEL {index}: {label} -> {len(group)} sites")
    console.print(f"[green]TS OK[/green] {out}  (models={len(models)})")


@app.command(name="validate-ts")
def validate_ts(ts_path: Path = typer.Argument(..., exists=True)) -> None:
    """Validate a PFRMAT TS file against the CASP17 spec."""
    from casp17.submit.validator import validate_ts_file

    result = validate_ts_file(ts_path)
    if result.ok:
        console.print(f"[green]TS OK[/green]: {ts_path}")
        return
    table = Table(title=f"validation errors: {ts_path}")
    table.add_column("severity", style="red")
    table.add_column("line", justify="right")
    table.add_column("message")
    for issue in result.issues:
        table.add_row(issue.severity, str(issue.line_no), issue.message)
    console.print(table)
    raise typer.Exit(1)


@app.command(name="validate-submission")
def validate_submission(
    lg_path: Path = typer.Argument(..., exists=True),
    max_models: int = typer.Option(
        5,
        "--max-models",
        help="10 for multi-conformation targets, whose models run 1-5 then 6,7,8,9,0.",
    ),
) -> None:
    """Validate an LG file against the CASP17 spec."""
    from casp17.submit.validator import validate_lg_file

    result = validate_lg_file(lg_path, max_models=max_models)
    if result.ok:
        console.print(f"[green]LG OK[/green]: {lg_path}")
        return
    table = Table(title=f"validation errors: {lg_path}")
    table.add_column("severity", style="red")
    table.add_column("line", justify="right")
    table.add_column("message")
    for issue in result.issues:
        table.add_row(issue.severity, str(issue.line_no), issue.message)
    console.print(table)
    raise typer.Exit(1)


@app.command()
def fetch(
    name: str = typer.Argument(..., help="Official target name, e.g. R2390."),
    out_dir: Path = typer.Option(Path("data/targets"), help="Parent dir for target.yaml."),
    nucleic: bool = typer.Option(
        False, help="Treat as nucleic-acid target (prior for molecule-type detection)."
    ),
) -> None:
    """Fetch official sequence/SMILES/template and write target.yaml + template.pdb."""
    from casp17.watch.intake import fetch_target

    fetched = fetch_target(name, out_dir, is_nucleic=nucleic)
    target = fetched.target
    console.print(f"[green]wrote[/green] {out_dir / name / 'target.yaml'}")
    for ch in target.chains:
        console.print(f"  chain {ch.chain_id}: {ch.molecule_type}, {len(ch.sequence)} res")
    for lig in target.ligands:
        console.print(f"  ligand {lig.index} {lig.name}: {lig.smiles}", markup=False)


@app.command()
def watch(
    config: Path = typer.Option(
        Path("config/watch.yaml"), help="Watcher config file."
    ),
    dry_run: bool = typer.Option(
        False, help="Detect + intake but do not dispatch to SLURM or persist state."
    ),
) -> None:
    """Poll the CASP target list and dispatch the pipeline for new ligand targets."""
    from casp17.watch.runner import WatchConfig, run_watch

    cfg = WatchConfig.load(config, repo_root=repo_root())
    outcome = run_watch(cfg, dry_run=dry_run)
    console.print(
        f"detected={outcome.detected} dispatched={outcome.dispatched} "
        f"skipped_known={len(outcome.skipped_known)} failed={outcome.failed}"
    )
    if outcome.detected:
        console.print(f"see inbox: [cyan]{cfg.inbox_path}[/cyan]")


@app.command(name="watch-reconcile")
def watch_reconcile(
    config: Path = typer.Option(
        Path("config/watch.yaml"), help="Watcher config file."
    ),
) -> None:
    """Validate finished watcher jobs and stage gated submission commands."""
    from casp17.watch.runner import WatchConfig, run_reconcile

    cfg = WatchConfig.load(config, repo_root=repo_root())
    ready = run_reconcile(cfg)
    if ready:
        console.print(f"[green]ready for submission[/green]: {ready}")
        console.print(f"submit commands staged in [cyan]{cfg.inbox_path}[/cyan]")
    else:
        console.print("no targets transitioned to ready")


@app.command()
def research(
    target: str = typer.Argument(..., help="Target ID, e.g. T2409."),
    model: str = typer.Option("sonnet", help="Model for the headless research agent."),
    timeout: float = typer.Option(1800.0, help="Agent wall-clock timeout (seconds)."),
    slack: bool = typer.Option(True, help="Post the summary to the Slack webhook."),
    force: bool = typer.Option(False, help="Re-run even if a briefing already exists."),
) -> None:
    """Research a target's protein + ligand via science-skills; write a briefing."""
    from casp17.research.agent import run_research
    from casp17.watch import slack as slack_mod

    root = repo_root()
    secrets = root / "config" / "watch.secrets.yaml"

    report_path = root / "runs" / target / "research" / "report.md"
    if report_path.is_file() and not force:
        console.print(f"[yellow]skip[/yellow] {target}: briefing exists (use --force to redo)")
        return

    result = run_research(target, model=model, timeout=timeout, root=root)
    if not result.ok:
        console.print(f"[red]research failed[/red] for {target}; see {result.log_path}")
        if slack:
            url = slack_mod.load_webhook_url(secrets)
            slack_mod.post(url, f":x: *{target}* research 실패 — 로그 확인: `{result.log_path}`")
        raise typer.Exit(1)
    console.print(f"[green]wrote[/green] {result.report_path}")
    if slack and result.slack_path.is_file():
        url = slack_mod.load_webhook_url(secrets)
        posted = slack_mod.post(url, result.slack_path.read_text(encoding="utf-8"))
        console.print("posted to Slack" if posted else "[yellow]Slack not posted[/yellow]")


@app.command(name="validate-results")
def validate_results(
    target: str = typer.Argument(..., help="Target ID, e.g. T2409."),
    model: str = typer.Option("sonnet", help="Model for the headless validation agent."),
    timeout: float = typer.Option(1800.0, help="Agent wall-clock timeout (seconds)."),
    slack: bool = typer.Option(True, help="Post the summary to the Slack webhook."),
    force: bool = typer.Option(False, help="Re-run even if a verdict already exists."),
) -> None:
    """Advisory science check on a finished result's pose / binding-site plausibility.

    Drives the vendored science-skills via a headless agent to compare the top
    predicted pose against known holo structures. Writes report + verdict; never
    gates submission.
    """
    from casp17.research.validate import run_validation
    from casp17.watch import slack as slack_mod

    root = repo_root()
    secrets = root / "config" / "watch.secrets.yaml"

    lg_path = root / "submissions" / f"{target}.lg"
    if not lg_path.is_file():
        console.print(f"[red]no LG[/red] for {target}: {lg_path} — run the pipeline first")
        raise typer.Exit(1)

    verdict_path = root / "runs" / target / "validation" / "verdict.json"
    if verdict_path.is_file() and not force:
        console.print(f"[yellow]skip[/yellow] {target}: verdict exists (use --force to redo)")
        return

    result = run_validation(target, model=model, timeout=timeout, root=root)
    if not result.ok:
        console.print(f"[red]validation failed[/red] for {target}; see {result.log_path}")
        if slack:
            url = slack_mod.load_webhook_url(secrets)
            slack_mod.post(url, f":x: *{target}* pose validation 실패 — 로그: `{result.log_path}`")
        raise typer.Exit(1)
    console.print(f"[green]verdict[/green] {target}: {result.verdict} -> {result.report_path}")
    if slack and result.slack_path.is_file():
        url = slack_mod.load_webhook_url(secrets)
        posted = slack_mod.post(url, result.slack_path.read_text(encoding="utf-8"))
        console.print("posted to Slack" if posted else "[yellow]Slack not posted[/yellow]")


if __name__ == "__main__":
    app()
