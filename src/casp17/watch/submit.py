"""Auto-submission POST to the CASP17 endpoint.

IRREVERSIBLE + outward-facing: a successful POST publishes a prediction to the
competition and cannot be undone. This module therefore:
- defaults callers to ``dry_run`` (log the exact request, send nothing),
- is fail-soft (never raises; returns a :class:`SubmitResult`),
- uses only the stdlib (no ``requests``, no reliance on a system ``curl``).

The endpoint form matches the operator ``curl`` recipe: fields ``email`` and
``prediction_file`` (multipart/form-data).
"""

from __future__ import annotations

import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

_BOUNDARY = "----casp17autosubmitboundary7Qx"


@dataclass(frozen=True)
class SubmitResult:
    ok: bool
    dry_run: bool
    http_status: int | None
    response: str
    error: str | None


def _multipart_body(email: str, lg_path: Path) -> bytes:
    """Encode ``email`` + ``prediction_file`` as a multipart/form-data body."""
    file_bytes = lg_path.read_bytes()
    crlf = b"\r\n"
    b = _BOUNDARY.encode()
    parts = [
        b"--" + b + crlf,
        b'Content-Disposition: form-data; name="email"' + crlf + crlf,
        email.encode() + crlf,
        b"--" + b + crlf,
        (
            b'Content-Disposition: form-data; name="prediction_file"; '
            b'filename="' + lg_path.name.encode() + b'"'
        )
        + crlf,
        b"Content-Type: application/octet-stream" + crlf + crlf,
        file_bytes + crlf,
        b"--" + b + b"--" + crlf,
    ]
    return b"".join(parts)


def post_submission(
    endpoint: str,
    email: str,
    lg_path: Path,
    *,
    dry_run: bool = True,
    timeout: float = 60.0,
) -> SubmitResult:
    """POST an LG file to the CASP submission endpoint. Never raises.

    With ``dry_run`` (the default) the request is built but NOT sent — the return
    value records what would have been transmitted.
    """
    if not lg_path.is_file():
        return SubmitResult(False, dry_run, None, "", f"LG not found: {lg_path}")
    body = _multipart_body(email, lg_path)
    if dry_run:
        return SubmitResult(
            ok=True,
            dry_run=True,
            http_status=None,
            response=f"DRY-RUN: would POST {len(body)} bytes ({lg_path.name}) to {endpoint}",
            error=None,
        )
    req = urllib.request.Request(
        endpoint,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={_BOUNDARY}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", "replace")[:2000]
            return SubmitResult(
                ok=200 <= resp.status < 300,
                dry_run=False,
                http_status=resp.status,
                response=text,
                error=None,
            )
    except (urllib.error.URLError, OSError) as exc:
        return SubmitResult(False, False, None, "", str(exc))
