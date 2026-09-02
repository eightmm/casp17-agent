"""Slack Incoming Webhook poster for the watcher.

Fail-soft by contract: a webhook error must never crash the watcher tick, so
:func:`post` swallows network errors and returns a bool the caller can ignore.
The webhook URL is a secret — it is read from the environment or the gitignored
``config/watch.secrets.yaml``, never from the committed ``watch.yaml``.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

import yaml


def load_webhook_url(secrets_path: Path) -> str | None:
    """Read the webhook URL from ``$SLACK_WEBHOOK_URL`` or a gitignored secrets file."""
    env_url = os.environ.get("SLACK_WEBHOOK_URL")
    if env_url:
        return env_url
    if not secrets_path.is_file():
        return None
    secrets = yaml.safe_load(secrets_path.read_text(encoding="utf-8")) or {}
    url = secrets.get("slack_webhook_url")
    return str(url) if url else None


# Slack rejects a `text` payload over 40k characters outright. Splitting below
# that keeps a long briefing deliverable instead of silently lost to fail-soft.
MAX_TEXT_CHARS = 39_000


def split_for_slack(text: str, *, limit: int = MAX_TEXT_CHARS) -> list[str]:
    """Split ``text`` into webhook-sized chunks, breaking on line boundaries."""
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for line in text.splitlines(keepends=True):
        # A single monstrous line still has to go somewhere: hard-cut it.
        while len(line) > limit:
            if current:
                chunks.append("".join(current))
                current, size = [], 0
            chunks.append(line[:limit])
            line = line[limit:]
        if size + len(line) > limit:
            chunks.append("".join(current))
            current, size = [], 0
        current.append(line)
        size += len(line)
    if current:
        chunks.append("".join(current))
    return chunks


def _post_one(webhook_url: str, text: str, timeout: float) -> bool:
    data = json.dumps({"text": text}).encode("utf-8")
    req = urllib.request.Request(
        webhook_url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return bool(200 <= resp.status < 300)
    except (urllib.error.URLError, OSError):
        return False


def post(webhook_url: str | None, text: str, *, timeout: float = 10.0) -> bool:
    """POST a plain-text message to a Slack incoming webhook; never raises.

    Over-long text is sent as consecutive messages rather than dropped. Returns
    True only when every chunk was accepted.
    """
    if not webhook_url:
        return False
    chunks = split_for_slack(text)
    if len(chunks) == 1:
        return _post_one(webhook_url, chunks[0], timeout)
    ok = True
    total = len(chunks)
    for i, chunk in enumerate(chunks, start=1):
        ok &= _post_one(webhook_url, f"({i}/{total})\n{chunk}", timeout)
    return ok
