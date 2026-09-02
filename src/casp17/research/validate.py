"""Headless-agent pose / binding-site validation.

Drives the vendored science-skills (external/src/science-skills) through a
non-interactive ``claude -p`` run to judge whether ONE finished prediction's
binding site and ligand pose are biologically plausible, by comparing against
known holo structures and the literature. This is an advisory scientific sanity
check on top of the pipeline's format + PoseBusters checks — it never gates the
submission.

Writes, for one target:
- ``runs/<target>/validation/report.md``   — full Korean report
- ``runs/<target>/validation/slack.md``    — Slack summary
- ``runs/<target>/validation/verdict.json``— machine-readable verdict
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from casp17.runtime.env import find_bin, repo_root

_SENTINELS = (
    "%%TARGET%%",
    "%%TARGET_YAML%%",
    "%%SKILLS_DIR%%",
    "%%RAW_DIR%%",
    "%%RUN_DIR%%",
    "%%LG_PATH%%",
    "%%RESEARCH_JSON%%",
    "%%REPORT_PATH%%",
    "%%SLACK_PATH%%",
    "%%VERDICT_PATH%%",
)

# Tools the validation agent may use without an interactive permission prompt.
_ALLOWED_TOOLS = "Bash,Read,Write,Edit,Glob,Grep,WebFetch"

_VALID_VERDICTS = {"pass", "warn", "fail"}


@dataclass(frozen=True)
class ValidationResult:
    target: str
    report_path: Path
    slack_path: Path
    verdict_path: Path
    log_path: Path
    verdict: str | None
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


def validation_dir(target: str, root: Path | None = None) -> Path:
    """Directory holding this target's validation artifacts."""
    root = root or repo_root()
    return root / "runs" / target / "validation"


def build_prompt(
    target: str, root: Path
) -> tuple[str, Path, Path, Path, Path]:
    """Render the validation prompt.

    Returns ``(prompt, report_path, slack_path, verdict_path, raw_dir)``.
    """
    template = (root / "prompts" / "result_validation.md").read_text(encoding="utf-8")
    target_yaml = _resolve_target_yaml(target, root)
    run_dir = root / "runs" / target
    lg_path = root / "submissions" / f"{target}.lg"
    research_json = run_dir / "research" / "research.json"
    val_dir = run_dir / "validation"
    raw_dir = val_dir / "raw"
    report_path = val_dir / "report.md"
    slack_path = val_dir / "slack.md"
    verdict_path = val_dir / "verdict.json"
    skills_dir = root / "external" / "src" / "science-skills" / "skills"

    values = {
        "%%TARGET%%": target,
        "%%TARGET_YAML%%": str(target_yaml),
        "%%SKILLS_DIR%%": str(skills_dir),
        "%%RAW_DIR%%": str(raw_dir),
        "%%RUN_DIR%%": str(run_dir),
        "%%LG_PATH%%": str(lg_path),
        "%%RESEARCH_JSON%%": str(research_json),
        "%%REPORT_PATH%%": str(report_path),
        "%%SLACK_PATH%%": str(slack_path),
        "%%VERDICT_PATH%%": str(verdict_path),
    }
    prompt = template
    for sentinel in _SENTINELS:
        prompt = prompt.replace(sentinel, values[sentinel])
    return prompt, report_path, slack_path, verdict_path, raw_dir


def read_verdict(target: str, root: Path | None = None) -> dict[str, Any] | None:
    """Load and lightly validate ``verdict.json``; return None if absent/malformed."""
    root = root or repo_root()
    verdict_path = validation_dir(target, root) / "verdict.json"
    if not verdict_path.is_file():
        return None
    try:
        data = json.loads(verdict_path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None
    if not isinstance(data, dict) or data.get("verdict") not in _VALID_VERDICTS:
        return None
    return data


def run_validation(
    target: str,
    *,
    model: str = "sonnet",
    timeout: float = 1800.0,
    root: Path | None = None,
) -> ValidationResult:
    """Run the headless validation agent for ``target``; write report + verdict."""
    root = root or repo_root()
    prompt, report_path, slack_path, verdict_path, raw_dir = build_prompt(target, root)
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
    verdict_data = read_verdict(target, root)
    verdict = verdict_data["verdict"] if verdict_data else None
    ok = (
        proc.returncode == 0
        and report_path.is_file()
        and slack_path.is_file()
        and verdict is not None
    )
    return ValidationResult(
        target=target,
        report_path=report_path,
        slack_path=slack_path,
        verdict_path=verdict_path,
        log_path=log_path,
        verdict=verdict,
        ok=ok,
    )
