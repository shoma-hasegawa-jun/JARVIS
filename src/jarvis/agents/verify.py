"""Independent verification of agent claims.

An agent saying "tests passed" is a claim. A verifier re-runs the *envelope's*
acceptance tests (written by JARVIS/the owner, never by the agent). Only one
command shape is accepted:

    pytest <path under tests/> [more paths] [-q] [-k <expr>]

SECURITY BOUNDARY (Codex review of 809624c, P1-2): argument checks and
shell=False do NOT contain what the tests themselves do. Test modules and
`conftest.py` run with the owner's full user rights (files, network). Therefore
`UnsandboxedTestVerifier`:

- must be explicitly acknowledged by the owner when constructed;
- runs the tests from a fresh snapshot of the commit recorded when the handoff
  was issued, materialized from hash-verified git objects (`gitsnap`), never
  from the working tree — so edits hidden from `git status`, untracked files,
  replace refs and attribute tricks in the checkout are not executed;
- is refused by the ledger for handoffs that allowed `edit_repo`.

Residual risk: the snapshot pins the *test and source files*, not the runtime.
The interpreter, `.venv` site-packages and the `git` binary belong to the same
OS user and can be tampered with by a same-user process. Running tests is still
not a sandbox; agent-modified code needs a real one (ADR-0002).
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from jarvis.agents.gitsnap import SnapshotError, export_commit
from jarvis.security.paths import PathPolicyError, validate_relative

_SAFE_K = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_ ")


@dataclass(frozen=True)
class VerificationResult:
    command: str
    outcome: str  # passed | failed | unsupported | timeout | not_run | refused
    exit_code: int | None
    tail: str = ""
    # Container verifiers only: "ok" = container confirmed gone after the run (always checked),
    # "unknown" = it may still be running (owner must check). "n/a" = no container was started.
    cleanup: str = "n/a"


class Verifier(Protocol):
    def verify(self, command: str) -> VerificationResult: ...


class NoVerifier:
    """Default: nothing is re-run, so claims stay unverified."""

    isolation = "n/a"

    def verify(self, command: str) -> VerificationResult:
        return VerificationResult(command, "not_run", None)


PYTEST_PREFIX = ["-I", "-B", "-m", "pytest", "-p", "no:cacheprovider"]  # -B: leave no __pycache__


def parse_pytest_command(command: str) -> list[str]:
    """Return host argv for an allowed pytest command or raise ValueError."""
    return [sys.executable, *PYTEST_PREFIX, *pytest_args(command)]


def pytest_args(command: str) -> list[str]:
    """Validate an acceptance-test command and return only its pytest arguments."""
    tokens = shlex.split(command, posix=True)
    if not tokens or tokens[0] != "pytest":
        raise ValueError("only 'pytest ...' acceptance tests are supported")
    argv: list[str] = []
    paths = 0
    i = 1
    while i < len(tokens):
        tok = tokens[i]
        if tok == "-q":
            argv.append(tok)
        elif tok == "-k" and i + 1 < len(tokens):
            expr = tokens[i + 1]
            if not expr or set(expr) - _SAFE_K:
                raise ValueError("unsafe -k expression")
            argv += ["-k", expr]
            i += 1
        elif tok.startswith("-"):
            raise ValueError(f"option not allowed: {tok}")
        else:
            try:
                parts = validate_relative(tok.split("::")[0])
            except PathPolicyError as exc:
                raise ValueError(str(exc)) from exc
            if parts[0] != "tests":
                raise ValueError("test paths must be under tests/")
            argv.append(tok)
            paths += 1
        i += 1
    if paths == 0:
        raise ValueError("at least one tests/ path is required")
    return argv


def _git(repo: Path, *args: str) -> str | None:
    try:
        proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout if proc.returncode == 0 else None


def repo_head(repo: Path) -> str | None:
    out = _git(repo, "rev-parse", "HEAD")
    return out.strip() if out else None


def repo_is_clean(repo: Path) -> bool:
    """Informational only: `git status` can be fooled (assume-unchanged/skip-worktree)."""
    out = _git(repo, "status", "--porcelain", "--untracked-files=all")
    return out is not None and out.strip() == ""


class UnsandboxedTestVerifier:
    """Runs acceptance tests in a normal child process. Not a sandbox — see module docstring."""

    isolation = "none"

    def __init__(self, repo_root: Path, *, expected_head: str | None, owner_acknowledged_unsandboxed: bool,
                 timeout_s: float = 300.0) -> None:
        if not owner_acknowledged_unsandboxed:
            raise PermissionError("unsandboxed test execution requires explicit owner acknowledgement")
        self.repo_root = repo_root
        self.expected_head = expected_head
        self.timeout_s = timeout_s

    def verify(self, command: str) -> VerificationResult:
        try:
            argv = parse_pytest_command(command)
        except ValueError as exc:
            return VerificationResult(command, "unsupported", None, str(exc))
        if not self.expected_head:
            return VerificationResult(command, "refused", None,
                                      "no repository commit was recorded when the handoff was issued")
        snapshot = Path(tempfile.mkdtemp(prefix="jarvis-verify-"))
        try:
            try:
                export_commit(self.repo_root, self.expected_head, snapshot)
            except SnapshotError as exc:
                return VerificationResult(command, "refused", None, f"snapshot failed: {exc}")
            env = {k: v for k, v in os.environ.items() if k.upper() in {"SYSTEMROOT", "PATH", "TEMP", "TMP"}}
            env["PYTHONIOENCODING"] = "utf-8"  # import paths come from the snapshot's pyproject, not env
            try:
                proc = subprocess.run(argv, cwd=snapshot, env=env, capture_output=True, text=True,
                                      encoding="utf-8", errors="replace", timeout=self.timeout_s, check=False)
            except subprocess.TimeoutExpired:
                return VerificationResult(command, "timeout", None)
        finally:
            shutil.rmtree(snapshot, ignore_errors=True)
        tail = (proc.stdout + proc.stderr).strip().splitlines()[-3:]
        return VerificationResult(command, "passed" if proc.returncode == 0 else "failed", proc.returncode,
                                  "\n".join(tail)[:500])
