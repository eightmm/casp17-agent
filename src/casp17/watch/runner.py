"""Watcher orchestration: poll -> intake -> dispatch, and reconcile -> stage submit.

Two entry points:
- :func:`run_watch` detects new ligand targets, intakes them, and dispatches the
  pipeline to SLURM (idempotent against the state file).
- :func:`run_reconcile` checks dispatched jobs, validates finished LGs, and stages
  the gated submission command in the inbox.

By default neither POSTs to the submission endpoint. :func:`_auto_submit` (called
from reconcile) can POST, but only when ``cfg.auto_submit`` is explicitly enabled
and the science verdict is not ``fail`` — see that function and ``watch/submit.py``.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from datetime import UTC
from pathlib import Path

import yaml

from casp17.runtime.env import have_bin, repo_root
from casp17.submit.validator import validate_lg_file
from casp17.watch import dispatch as dispatch_mod
from casp17.watch import intake as intake_mod
from casp17.watch import notify, slack, targetlist
from casp17.watch.state import TargetRecord, WatchState

# Targets the watcher must leave entirely alone: no detect/dispatch, no reconcile,
# no Slack. L01/L02 are handled manually in the CASP17 repo (per-fragment holo
# screen) and this watcher can't parse their SMILES view anyway ("no ligand rows
# parsed"), so every tick would otherwise re-fail and re-notify. Muting here stops
# all Slack noise for them and prevents duplicate dispatch.
MUTED_TARGETS = frozenset({"L01", "L02"})


@dataclass(frozen=True)
class WatchConfig:
    author_code: str
    email: str
    preset: str
    sbatch_script: Path
    targets_dir: Path
    runs_root: Path
    state_path: Path
    inbox_path: Path
    submissions_dir: Path
    slack_webhook_url: str | None = None
    auto_submit: bool = False
    auto_submit_dry_run: bool = True
    submit_endpoint: str = "https://predictioncenter.org/casp17/submit"

    @classmethod
    def load(cls, path: Path, *, repo_root: Path) -> WatchConfig:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))

        def p(key: str) -> Path:
            return repo_root / str(raw[key])

        return cls(
            author_code=raw["author_code"],
            email=raw["email"],
            preset=raw.get("preset", "quality"),
            sbatch_script=p("sbatch_script"),
            targets_dir=p("targets_dir"),
            runs_root=p("runs_root"),
            state_path=p("state_path"),
            inbox_path=p("inbox_path"),
            submissions_dir=p("submissions_dir"),
            slack_webhook_url=_load_slack_url(path),
            auto_submit=_env_bool("CASP17_AUTO_SUBMIT", bool(raw.get("auto_submit", False))),
            auto_submit_dry_run=_env_bool(
                "CASP17_AUTO_SUBMIT_DRYRUN", bool(raw.get("auto_submit_dry_run", True))
            ),
            submit_endpoint=str(raw.get("submit_endpoint", cls.submit_endpoint)),
        )


def _now_iso() -> str:
    """UTC timestamp for submission bookkeeping."""
    from datetime import datetime

    return datetime.now(UTC).isoformat()


def _env_bool(var: str, default: bool) -> bool:
    """Read a boolean env override; unset falls back to ``default``."""
    val = os.environ.get(var)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _load_slack_url(config_path: Path) -> str | None:
    """Read the Slack webhook URL from env or the gitignored secrets sibling."""
    env_url = os.environ.get("SLACK_WEBHOOK_URL")
    if env_url:
        return env_url
    secrets_path = config_path.parent / "watch.secrets.yaml"
    if not secrets_path.is_file():
        return None
    secrets = yaml.safe_load(secrets_path.read_text(encoding="utf-8")) or {}
    url = secrets.get("slack_webhook_url")
    return str(url) if url else None


@dataclass
class WatchOutcome:
    detected: list[str]
    dispatched: list[str]
    skipped_known: list[str]
    failed: list[str]


def run_watch(
    cfg: WatchConfig,
    *,
    dry_run: bool = False,
    page_html: str | None = None,
) -> WatchOutcome:
    """Detect new ligand targets, intake them, and dispatch the pipeline."""
    state = WatchState.load(cfg.state_path)
    if page_html is not None:
        html_text = page_html
    else:
        try:
            html_text = targetlist.fetch_targetlist()
        except Exception as exc:
            # A dead tick must stay visible: crashing here used to lose the whole
            # run silently (cron swallows the traceback), so report and bail.
            reason = f"{type(exc).__name__}: {exc}"
            notify.notify_failed(cfg.inbox_path, "targetlist", reason)
            slack.post(
                cfg.slack_webhook_url,
                f":warning: target list fetch 실패 — 이번 tick 건너뜀 ({reason})",
            )
            return WatchOutcome(
                detected=[], dispatched=[], skipped_known=[], failed=["targetlist"]
            )
    entries = targetlist.ligand_targets(html_text)

    outcome = WatchOutcome(detected=[], dispatched=[], skipped_known=[], failed=[])
    for entry in entries:
        if entry.name in MUTED_TARGETS:
            continue
        if state.known(entry.name):
            outcome.skipped_known.append(entry.name)
            continue
        outcome.detected.append(entry.name)
        if dry_run:
            # report only — no fetch, no file writes, no dispatch, no state change
            continue
        notify.notify_detected(cfg.inbox_path, entry.name, entry.type_class)
        slack.post(
            cfg.slack_webhook_url,
            f":satellite: *{entry.name}* 신규 ligand 타겟 감지 ({entry.type_class}) — fold 디스패치 중",
        )
        rec = TargetRecord(
            name=entry.name,
            numeric_id=entry.numeric_id,
            type_class=entry.type_class,
            status="detected",
            deadline=entry.deadline,
        )
        try:
            fetched = intake_mod.fetch_target(
                entry.name,
                cfg.targets_dir,
                is_nucleic=entry.is_nucleic,
                chain_copies=entry.chain_copies,
            )
            rec.yaml_path = str(cfg.targets_dir / entry.name / "target.yaml")
            job_id, cmd = dispatch_mod.dispatch(
                fetched.target,
                Path(rec.yaml_path),
                sbatch_script=cfg.sbatch_script,
                preset=cfg.preset,
                dry_run=dry_run,
            )
            rec.job_id = job_id
            rec.status = "dispatched"
            notify.notify_dispatched(cfg.inbox_path, entry.name, job_id or "DRY-RUN", cmd)
            outcome.dispatched.append(entry.name)
            _spawn_research(entry.name)
        except Exception as exc:
            rec.status = "failed"
            rec.note = f"{type(exc).__name__}: {exc}"
            notify.notify_failed(cfg.inbox_path, entry.name, rec.note)
            slack.post(
                cfg.slack_webhook_url,
                f":x: *{entry.name}* intake/dispatch 실패 — {rec.note}",
            )
            outcome.failed.append(entry.name)
        state.upsert(rec)

    if not dry_run:
        state.save(cfg.state_path)
    return outcome


def _spawn_research(target: str) -> None:
    """Fire-and-forget launch of the research agent for a dispatched target.

    Best-effort: any failure here must never break the watcher tick, so the whole
    body is guarded and the child is detached (``start_new_session``) to survive
    the cron parent exiting.
    """
    try:
        root = repo_root()
        if not have_bin("claude"):
            return
        casp17_bin = root / ".venv" / "bin" / "casp17"
        if not casp17_bin.is_file():
            return
        research_dir = root / "runs" / target / "research"
        if (research_dir / "report.md").is_file():
            return  # already briefed; idempotent against re-dispatch
        research_dir.mkdir(parents=True, exist_ok=True)
        spawn_log = research_dir / "spawn.log"
        with spawn_log.open("w", encoding="utf-8") as log:
            subprocess.Popen(
                [str(casp17_bin), "research", target],
                cwd=str(root),
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
    except Exception:
        return


def _spawn_validation(target: str) -> None:
    """Fire-and-forget launch of the pose/binding-site validation agent.

    Mirrors :func:`_spawn_research`: best-effort, detached, guarded so a failure
    never breaks the reconcile tick. Idempotent against a completed verdict.
    """
    try:
        root = repo_root()
        if not have_bin("claude"):
            return
        casp17_bin = root / ".venv" / "bin" / "casp17"
        if not casp17_bin.is_file():
            return
        val_dir = root / "runs" / target / "validation"
        if (val_dir / "verdict.json").is_file():
            return  # already validated; idempotent against re-runs
        val_dir.mkdir(parents=True, exist_ok=True)
        spawn_log = val_dir / "spawn.log"
        with spawn_log.open("w", encoding="utf-8") as log:
            subprocess.Popen(
                [str(casp17_bin), "validate-results", target],
                cwd=str(root),
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
    except Exception:
        return


def _job_active(job_id: str) -> bool:
    """True while the SLURM job is still pending/running."""
    try:
        result = subprocess.run(
            ["squeue", "-j", job_id, "-h", "-o", "%T"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return False
    return bool(result.stdout.strip())


def run_reconcile(cfg: WatchConfig) -> list[str]:
    """Validate finished dispatched jobs and stage their submit command.

    Returns the names that transitioned to ``ready``.
    """
    state = WatchState.load(cfg.state_path)
    ready: list[str] = []
    for rec in state.targets.values():
        if rec.name in MUTED_TARGETS:
            continue
        if rec.status != "dispatched":
            continue
        lg_path = cfg.submissions_dir / f"{rec.name}.lg"
        if not lg_path.is_file():
            # job still running, or finished without an LG
            if rec.job_id and not _job_active(rec.job_id):
                rec.status = "failed"
                rec.note = "job finished but no LG produced"
                notify.notify_failed(cfg.inbox_path, rec.name, rec.note)
                slack.post(
                    cfg.slack_webhook_url,
                    f":x: *{rec.name}* fold job 끝났지만 LG 미생성",
                )
            continue
        result = validate_lg_file(lg_path)
        if not result.ok:
            rec.status = "failed"
            rec.note = "; ".join(i.message for i in result.issues[:3])
            notify.notify_failed(cfg.inbox_path, rec.name, f"LG invalid: {rec.note}")
            slack.post(
                cfg.slack_webhook_url,
                f":x: *{rec.name}* LG 검증 실패 — {rec.note}",
            )
            continue
        submit_cmd = notify.build_submit_cmd(lg_path, cfg.email)
        rec.lg_path = str(lg_path)
        rec.submit_cmd = submit_cmd
        rec.status = "ready"
        notify.notify_ready(cfg.inbox_path, rec.name, lg_path, submit_cmd)
        slack.post(
            cfg.slack_webhook_url,
            f":white_check_mark: *{rec.name}* 제출 준비 완료 (LG 검증 통과)\n"
            f"`{lg_path}`\n제출 명령:\n```\n{submit_cmd}\n```",
        )
        # Advisory science check on the finished result; never gates submission.
        _spawn_validation(rec.name)
        ready.append(rec.name)
    _surface_validation(cfg, state)
    _auto_submit(cfg, state)
    state.save(cfg.state_path)
    return ready


def _past_deadline(deadline: str | None) -> bool:
    """True only when ``deadline`` (YYYY-MM-DD) is confidently in the past (UTC).

    Fail-open: an absent or unparseable deadline returns False so a real
    submission is never blocked on uncertainty (a late POST is harmlessly
    rejected by the server; a wrongly-blocked one is a lost prediction).
    """
    if not deadline:
        return False
    from datetime import datetime

    try:
        d = datetime.strptime(deadline, "%Y-%m-%d").date()
    except ValueError:
        return False
    return datetime.now(UTC).date() > d


def _auto_submit(cfg: WatchConfig, state: WatchState) -> None:
    """Auto-POST ready results whose science verdict is not ``fail``.

    IRREVERSIBLE, so heavily gated: off unless ``cfg.auto_submit``; requires a
    completed phase-2 verdict (waits across ticks until it exists); a ``fail``
    verdict holds the target for manual review; each target is submitted exactly
    once (``ready`` → ``submitted``). Honors ``cfg.auto_submit_dry_run`` — a
    dry-run logs the request once and leaves the target ``ready`` so a later live
    tick can send it. Fail-soft: never breaks the reconcile tick.
    """
    if not cfg.auto_submit:
        return
    from casp17.research.validate import read_verdict
    from casp17.watch import submit as submit_mod

    for rec in state.targets.values():
        if rec.name in MUTED_TARGETS:
            continue
        if rec.status != "ready" or not rec.lg_path:
            continue
        verdict = read_verdict(rec.name)
        if verdict is None:
            continue  # phase-2 not finished yet; try again next tick
        v = str(verdict.get("verdict"))
        if v == "fail":
            if rec.submit_note is None:
                rec.submit_note = "held: science verdict fail"
                slack.post(
                    cfg.slack_webhook_url,
                    f":no_entry: *{rec.name}* 자동 제출 보류 — 과학 검증 fail, 수동 검토 필요",
                )
            continue
        if _past_deadline(rec.deadline):
            if rec.submit_note is None:
                rec.submit_note = f"skipped: past deadline {rec.deadline}"
                slack.post(
                    cfg.slack_webhook_url,
                    f":hourglass: *{rec.name}* 자동 제출 skip — 마감 지남 ({rec.deadline})",
                )
            continue
        try:
            result = submit_mod.post_submission(
                cfg.submit_endpoint,
                cfg.email,
                Path(rec.lg_path),
                dry_run=cfg.auto_submit_dry_run,
            )
        except Exception as exc:  # defensive: submit module is already fail-soft
            rec.submit_note = f"submit error: {type(exc).__name__}: {exc}"
            continue
        if result.dry_run:
            if not rec.submit_dry_logged:
                rec.submit_dry_logged = True
                slack.post(
                    cfg.slack_webhook_url,
                    f":lock: *{rec.name}* 자동 제출 DRY-RUN (verdict={v}) — 실제 전송 안 함\n"
                    f"{result.response}",
                )
            continue  # stay ready; a live tick will actually send it
        if result.ok:
            rec.status = "submitted"
            rec.submitted_at = _now_iso()
            rec.submit_note = f"auto-submitted (verdict={v}, http={result.http_status})"
            slack.post(
                cfg.slack_webhook_url,
                f":rocket: *{rec.name}* 자동 제출 완료 (verdict={v}, http={result.http_status})",
            )
        else:
            rec.submit_note = f"submit failed: {result.error}"
            slack.post(
                cfg.slack_webhook_url,
                f":x: *{rec.name}* 자동 제출 실패 — {result.error} (다음 tick 재시도)",
            )


def _surface_validation(cfg: WatchConfig, state: WatchState) -> None:
    """Post the advisory pose/binding-site verdict once the agent has written it.

    Runs every reconcile tick. The verdict is surfaced exactly once per target
    (guarded by ``rec.sci_verdict``) and never changes the target's status.
    """
    from casp17.research.validate import read_verdict, validation_dir

    for rec in state.targets.values():
        if rec.name in MUTED_TARGETS:
            continue
        if rec.status not in {"ready", "submitted"} or rec.sci_verdict is not None:
            continue
        verdict = read_verdict(rec.name)
        if verdict is None:
            continue
        rec.sci_verdict = str(verdict["verdict"])
        report_path = validation_dir(rec.name) / "report.md"
        notify.notify_validation(cfg.inbox_path, rec.name, verdict, report_path)
        emoji = {"pass": ":white_check_mark:", "warn": ":warning:", "fail": ":x:"}.get(
            rec.sci_verdict, ":test_tube:"
        )
        slack_path = validation_dir(rec.name) / "slack.md"
        summary = (
            slack_path.read_text(encoding="utf-8")
            if slack_path.is_file()
            else f"*{rec.name}* pose validation — {rec.sci_verdict.upper()}"
        )
        slack.post(
            cfg.slack_webhook_url,
            f"{emoji} *{rec.name}* science 검증 (advisory, 제출 게이트 아님)\n{summary}",
        )
