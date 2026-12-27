"""Path-scoped filesystem access for the vault.

Every vault path is a *relative* POSIX-style string that is validated
component by component. Absolute paths, drive letters, UNC prefixes,
parent references, NTFS alternate data streams, Windows reserved device
names and reparse points (symlinks / junctions) anywhere along the path
are rejected. The final resolved path must remain inside the root.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}
_FORBIDDEN_CHARS = set('<>:"|?*') | {chr(c) for c in range(32)}


class PathPolicyError(ValueError):
    """Raised when a requested path violates the vault path policy."""


def is_reparse_point(path: Path) -> bool:
    """Return True for symlinks, junctions and other reparse points."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    if attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400):
        return True
    isjunction = getattr(os.path, "isjunction", None)
    return bool(isjunction and isjunction(path))


def is_hardlinked_file(path: Path) -> bool:
    """True for a regular file with more than one directory entry (hard link).

    A hard link is not a reparse point, so it passes symlink/junction checks,
    yet its content may be shared with a file outside the vault.
    """
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    return stat.S_ISREG(st.st_mode) and st.st_nlink > 1


def validate_relative(rel: str) -> list[str]:
    """Validate a vault-relative path string and return its components."""
    if not isinstance(rel, str) or not rel.strip():
        raise PathPolicyError("empty path")
    if "\x00" in rel:
        raise PathPolicyError("NUL byte in path")
    norm = rel.replace("\\", "/")
    if norm.startswith("/"):  # also covers UNC "//server"
        raise PathPolicyError("absolute or UNC path not allowed")
    if len(norm) >= 2 and norm[1] == ":":
        raise PathPolicyError("drive-qualified path not allowed")
    parts = [p for p in norm.split("/") if p not in ("", ".")]
    if not parts:
        raise PathPolicyError("empty path")
    for part in parts:
        if part == "..":
            raise PathPolicyError("parent reference not allowed")
        if any(ch in _FORBIDDEN_CHARS for ch in part):
            raise PathPolicyError(f"forbidden character in component {part!r}")
        if part.endswith((" ", ".")):
            raise PathPolicyError("component may not end with space or dot")
        if part.split(".")[0].upper() in _RESERVED:
            raise PathPolicyError(f"reserved device name {part!r}")
    return parts


class VaultFS:
    """Resolve vault-relative paths safely under a fixed root."""

    def __init__(self, root: Path) -> None:
        root = Path(root)
        if is_reparse_point(root):
            raise PathPolicyError("vault root may not be a reparse point")
        root.mkdir(parents=True, exist_ok=True)
        self.root = root.resolve(strict=True)

    def resolve(self, rel: str) -> Path:
        parts = validate_relative(rel)
        current = self.root
        for part in parts:
            current = current / part
            if is_reparse_point(current):
                raise PathPolicyError(f"reparse point in path: {rel!r}")
        final = current.resolve(strict=False)
        try:
            final.relative_to(self.root)
        except ValueError as exc:
            raise PathPolicyError(f"path escapes vault: {rel!r}") from exc
        if is_hardlinked_file(current):
            raise PathPolicyError(f"hard-linked file not allowed: {rel!r}")
        return current

    def relative(self, path: Path) -> str:
        """Return the vault-relative POSIX string for an absolute path."""
        return path.resolve(strict=False).relative_to(self.root).as_posix()
