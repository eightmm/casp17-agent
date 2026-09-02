"""Headless-agent target research.

Drives the vendored Google DeepMind science-skills (external/src/science-skills)
through a non-interactive ``claude -p`` run to produce, for one protein-ligand
target, a Markdown briefing plus a short Slack summary. Fully self-contained:
binaries resolve via :mod:`casp17.runtime.env`, skills are in-repo.

The agent gathers protein identity/function/structures and ligand
profile/bioactivity from public databases and writes:
- ``runs/<target>/research/report.md``  — full briefing
- ``runs/<target>/research/slack.md``    — Slack summary (posted if a webhook set)
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from casp17.runtime.env import find_bin, repo_root

_KST = timezone(timedelta(hours=9))

_SENTINELS = (
    "%%TARGET%%",
    "%%TODAY%%",
    "%%TARGET_YAML%%",
    "%%TARGET_PAGE%%",
    "%%SKILLS_DIR%%",
    "%%RAW_DIR%%",
    "%%REPORT_PATH%%",
    "%%SLACK_PATH%%",
    "%%JSON_PATH%%",
)

# Tools the research agent may use without an interactive permission prompt.
_ALLOWED_TOOLS = "Bash,Read,Write,Edit,Glob,Grep,WebFetch"


@dataclass(frozen=True)
class ResearchResult:
    target: str
    report_path: Path
    slack_path: Path
    json_path: Path
    log_path: Path
    ok: bool


def _resolve_target_yaml(target: str, root: Path) -> Path:
    """Locate the target spec, preferring the normalized run input."""
    candidates = [
        root / "runs" / target / "input" / "target.yaml",
        root / "data" / "targets" / target / "target.yaml",
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        f"no target.yaml for {target}; looked in {[str(c) for c in candidates]}"
    )


def stage_target_page(target: str, raw_dir: Path) -> Path | None:
    """Save the official target page as Markdown for the research agent to read.

    The page carries the organizers' own words — multimer flag, experimental
    method, expiration dates, and the free-text instructions that define things
    like the two-conformation ten-model scheme. None of that is in target.yaml,
    so research done without it can be complete about the protein and still miss
    what the submission has to look like.

    Best-effort: predictioncenter.org is flaky under crawler load, and a briefing
    without the page beats no briefing at all.
    """
    from casp17.watch.targetpage import fetch_target_page

    raw_dir.mkdir(parents=True, exist_ok=True)
    out = raw_dir / "target_page.md"
    try:
        page = fetch_target_page(target)
    except Exception as exc:  # network/parse — never block the briefing
        out.write_text(
            f"# CASP17 target page — {target}\n\n"
            f"_fetch failed: {type(exc).__name__}: {exc}_\n",
            encoding="utf-8",
        )
        return None
    out.write_text(page.as_markdown(), encoding="utf-8")
    (raw_dir / "target_page.txt").write_text(page.text, encoding="utf-8")
    return out


def build_prompt(target: str, root: Path) -> tuple[str, Path, Path, Path, Path]:
    """Render the research prompt; return (prompt, report, slack, json, raw_dir)."""
    template = (root / "prompts" / "target_research.md").read_text(encoding="utf-8")
    target_yaml = _resolve_target_yaml(target, root)
    research_dir = root / "runs" / target / "research"
    raw_dir = research_dir / "raw"
    report_path = research_dir / "report.md"
    slack_path = research_dir / "slack.md"
    json_path = research_dir / "research.json"
    skills_dir = root / "external" / "src" / "science-skills" / "skills"

    stage_target_page(target, raw_dir)

    values = {
        "%%TARGET%%": target,
        # The briefing reports days-remaining per deadline; a headless agent has
        # no reliable clock of its own, so the date is pinned here (KST, the
        # project timezone) rather than left to the model to guess.
        "%%TODAY%%": datetime.now(_KST).date().isoformat(),
        "%%TARGET_YAML%%": str(target_yaml),
        "%%TARGET_PAGE%%": str(raw_dir / "target_page.md"),
        "%%SKILLS_DIR%%": str(skills_dir),
        "%%RAW_DIR%%": str(raw_dir),
        "%%REPORT_PATH%%": str(report_path),
        "%%SLACK_PATH%%": str(slack_path),
        "%%JSON_PATH%%": str(json_path),
    }
    prompt = template
    for sentinel in _SENTINELS:
        prompt = prompt.replace(sentinel, values[sentinel])
    return prompt, report_path, slack_path, json_path, raw_dir


def run_research(
    target: str,
    *,
    model: str = "sonnet",
    timeout: float = 1800.0,
    root: Path | None = None,
) -> ResearchResult:
    """Run the headless research agent for ``target``; write report + slack files."""
    root = root or repo_root()
    prompt, report_path, slack_path, json_path, raw_dir = build_prompt(target, root)
    raw_dir.mkdir(parents=True, exist_ok=True)
    log_path = report_path.parent / "agent.log"

    claude = find_bin("claude").path
    cmd = [
        str(claude),
        "-p",
        prompt,
        "--model",
        model,
        "--permission-mode",
        "acceptEdits",
        "--allowedTools",
        _ALLOWED_TOOLS,
    ]
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(
            cmd,
            cwd=str(root),
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
    ok = proc.returncode == 0 and report_path.is_file() and slack_path.is_file()
    if ok:
        _record_provenance(target, root, report_path, slack_path, json_path)
    return ResearchResult(
        target=target,
        report_path=report_path,
        slack_path=slack_path,
        json_path=json_path,
        log_path=log_path,
        ok=ok,
    )


def _record_provenance(
    target: str, root: Path, report: Path, slack: Path, json_path: Path
) -> None:
    """Append a ``research`` stage to the run manifest if one already exists.

    Best-effort: research runs on the master in parallel with the fold job that
    creates the manifest, so it may not exist yet — that is fine, ``research.json``
    stands on its own as the provenance record.
    """
    from casp17.io.manifest import append_stage

    manifest = root / "runs" / target / "manifest.json"
    if not manifest.is_file():
        return
    try:
        append_stage(
            manifest,
            "research",
            {
                "report": str(report.relative_to(root)),
                "slack": str(slack.relative_to(root)),
                "hints_json": str(json_path.relative_to(root)) if json_path.is_file() else None,
            },
        )
    except (OSError, ValueError):
        return
