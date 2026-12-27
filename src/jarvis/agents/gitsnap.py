"""Materialize one git commit from its objects, verifying every object hash.

Why not the working tree or `git archive`? (Codex re-review of 79be47b, P1)

- The working tree can differ from HEAD while `git status` reports clean
  (`update-index --assume-unchanged` / `--skip-worktree`).
- `git archive` honours `$GIT_DIR/info/attributes` (export-ignore/export-subst)
  and replace refs, both writable by any same-user process.

This module reads objects through `git --no-replace-objects cat-file --batch`
and recomputes the SHA-1 object id of every commit, tree and blob it uses, so
the files written are cryptographically bound to the recorded commit id
(within SHA-1's collision resistance). Symlinks and submodules are not
materialized. Paths are validated before anything is written.

Not addressed: the Python interpreter, `.venv` and the `git` binary are still
the user's own and could be tampered with by a same-user process (ADR-0002).
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from pathlib import Path
from typing import IO

from jarvis.security.paths import PathPolicyError, validate_relative

SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
MAX_FILES = 20_000
MAX_TOTAL_BYTES = 256 * 1024 * 1024
MAX_DEPTH = 64


class SnapshotError(RuntimeError):
    """The commit could not be materialized safely."""


class _ObjectReader:
    def __init__(self, repo: Path) -> None:
        env = {k: v for k, v in os.environ.items() if k.upper() in {"SYSTEMROOT", "PATH", "TEMP", "TMP", "HOME",
                                                                    "USERPROFILE"}}
        env["GIT_NO_REPLACE_OBJECTS"] = "1"
        env["GIT_CONFIG_NOSYSTEM"] = "1"
        try:
            self.proc = subprocess.Popen(
                ["git", "--no-replace-objects", "-C", str(repo), "cat-file", "--batch"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env)
        except OSError as exc:
            raise SnapshotError(f"cannot start git: {exc}") from exc
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.stdin: IO[bytes] = self.proc.stdin
        self.stdout: IO[bytes] = self.proc.stdout

    def read(self, sha: str) -> tuple[str, bytes]:
        if not SHA1_RE.match(sha):
            raise SnapshotError(f"invalid object id {sha!r}")
        self.stdin.write(sha.encode("ascii") + b"\n")
        self.stdin.flush()
        header = self.stdout.readline().decode("ascii", errors="replace").strip()
        parts = header.split(" ")
        if len(parts) != 3 or parts[0] != sha:
            raise SnapshotError(f"object {sha} unavailable ({header})")
        obj_type, size = parts[1], int(parts[2])
        if size > MAX_TOTAL_BYTES:
            raise SnapshotError(f"object {sha} too large")
        content = self.stdout.read(size)
        self.stdout.read(1)  # trailing newline
        actual = hashlib.sha1(f"{obj_type} {size}\0".encode("ascii") + content, usedforsecurity=True).hexdigest()
        if len(content) != size or actual != sha:
            raise SnapshotError(f"object {sha} failed hash verification")
        return obj_type, content

    def close(self) -> None:
        try:
            self.stdin.close()
        finally:
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def _tree_entries(data: bytes) -> list[tuple[str, str, str]]:
    entries: list[tuple[str, str, str]] = []
    i = 0
    while i < len(data):
        sp = data.index(b" ", i)
        nul = data.index(b"\0", sp)
        mode = data[i:sp].decode("ascii")
        name = data[sp + 1:nul].decode("utf-8")
        sha = data[nul + 1:nul + 21].hex()
        if len(sha) != 40:
            raise SnapshotError("truncated tree object")
        entries.append((mode, name, sha))
        i = nul + 21
    return entries


def export_commit(repo: Path, commit: str, dest: Path) -> int:
    """Write the files of `commit` into the empty directory `dest`. Returns the file count."""
    if not SHA1_RE.match(commit):
        raise SnapshotError("a full 40-character commit id is required")
    if any(dest.iterdir()):
        raise SnapshotError("snapshot destination must be empty")
    reader = _ObjectReader(repo)
    counters = {"files": 0, "bytes": 0}
    try:
        obj_type, data = reader.read(commit)
        if obj_type != "commit":
            raise SnapshotError(f"{commit} is a {obj_type}, not a commit")
        first = data.split(b"\n", 1)[0].decode("ascii", errors="replace")
        if not first.startswith("tree "):
            raise SnapshotError("malformed commit object")
        _write_tree(reader, first[5:].strip(), dest, [], counters)
    finally:
        reader.close()
    return counters["files"]


def _write_tree(reader: _ObjectReader, tree_sha: str, dest: Path, parts: list[str],
                counters: dict[str, int]) -> None:
    if len(parts) > MAX_DEPTH:
        raise SnapshotError("tree too deep")
    obj_type, data = reader.read(tree_sha)
    if obj_type != "tree":
        raise SnapshotError(f"expected tree, got {obj_type}")
    for mode, name, sha in _tree_entries(data):
        if name in ("", ".", "..") or "/" in name or "\\" in name:
            raise SnapshotError(f"unsafe name in tree: {name!r}")
        rel = [*parts, name]
        try:
            validate_relative("/".join(rel))
        except PathPolicyError as exc:
            raise SnapshotError(str(exc)) from exc
        if mode == "40000":
            try:
                dest.joinpath(*rel).mkdir()
            except FileExistsError as exc:
                raise SnapshotError(f"path collision in snapshot: {'/'.join(rel)}") from exc
            _write_tree(reader, sha, dest, rel, counters)
        elif mode in ("100644", "100755"):
            blob_type, content = reader.read(sha)
            if blob_type != "blob":
                raise SnapshotError(f"expected blob, got {blob_type}")
            counters["files"] += 1
            counters["bytes"] += len(content)
            if counters["files"] > MAX_FILES or counters["bytes"] > MAX_TOTAL_BYTES:
                raise SnapshotError("commit too large to snapshot")
            try:
                with open(dest.joinpath(*rel), "xb") as fh:  # x: case-colliding names fail loudly
                    fh.write(content)
            except FileExistsError as exc:
                raise SnapshotError(f"path collision in snapshot: {'/'.join(rel)}") from exc
        # 120000 (symlink) and 160000 (submodule) entries are intentionally not materialized.
