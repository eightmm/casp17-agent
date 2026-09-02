"""Tool & data path resolver.

Centralizes the rule that all binaries, weights, and DBs live inside the repo.
Wrappers must call into this module instead of hardcoding paths or relying on
``$PATH``. Resolution order:

1. ``CASP17_<TOOL_UPPER>_BIN`` env var (CI override, never used in production)
2. ``external/bin/<tool>``
3. raise ``ToolNotFoundError`` — we never fall back to system tools.

The repo root is auto-detected as the first ancestor of this file containing a
``pyproject.toml``. That keeps tests and SLURM jobs working regardless of CWD.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


class ToolNotFoundError(RuntimeError):
    """Raised when a binary is not present in the self-contained tree."""


@dataclass(frozen=True)
class ToolPath:
    name: str
    path: Path
    source: str  # "env" | "external"


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here, *here.parents]:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise RuntimeError("could not locate pyproject.toml from runtime.env")


def external_dir() -> Path:
    return repo_root() / "external"


def templates_dir() -> Path:
    return repo_root() / "data" / "templates"


def venv_dir(tool: str) -> Path:
    """Per-tool venv root (e.g. external/.venvs/boltz)."""
    return external_dir() / ".venvs" / tool


def venv_python(tool: str) -> Path:
    """Python interpreter inside a tool's venv."""
    return venv_dir(tool) / "bin" / "python"


def weights_dir(tool: str) -> Path:
    return external_dir() / "weights" / tool


def find_bin(tool: str) -> ToolPath:
    """Resolve a tool binary, never falling back to system PATH."""
    env_var = f"CASP17_{tool.upper().replace('-', '_')}_BIN"
    override = os.environ.get(env_var)
    if override:
        path = Path(override).expanduser().resolve()
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ToolNotFoundError(f"{env_var} is set to {path}, which is not an executable file")
        return ToolPath(tool, path, "env")

    candidate = external_dir() / "bin" / tool
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return ToolPath(tool, candidate.resolve(), "external")

    raise ToolNotFoundError(
        f"{tool} not found. Place a binary at external/bin/{tool} or set {env_var}. "
        f"This repo is self-contained and never uses $PATH."
    )


def have_bin(tool: str) -> bool:
    try:
        find_bin(tool)
    except ToolNotFoundError:
        return False
    return True


def tool_version(tool: str, version_arg: str = "--version") -> str | None:
    """Run ``<tool> <version_arg>`` and return its first line of output, or None."""
    try:
        binp = find_bin(tool).path
    except ToolNotFoundError:
        return None
    try:
        out = subprocess.run(
            [str(binp), version_arg],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = (out.stdout or out.stderr).strip().splitlines()
    return text[0] if text else None


def assert_no_system_fallback(name: str) -> None:
    """Sanity check used in tests: confirm the tool is *not* shadowed by $PATH alone."""
    if not have_bin(name) and shutil.which(name):
        raise AssertionError(
            f"{name} is on $PATH but not in external/bin/. Self-contained policy "
            f"forbids relying on system installs; copy the binary into external/bin/{name}."
        )
