"""Atomic file writes and simple cross-process exclusive locks."""

from __future__ import annotations

import contextlib
import os
import time
import uuid
from collections.abc import Iterator
from pathlib import Path


def atomic_write_text(path: Path, text: str) -> None:
    """Write text via temp file + fsync + os.replace in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "x", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()


class LockTimeout(TimeoutError):
    pass


@contextlib.contextmanager
def exclusive_lock(lock_dir: Path, name: str, timeout: float = 5.0) -> Iterator[None]:
    """Acquire an O_EXCL lock file; release on exit.

    `name` must already be a validated identifier (no path separators).
    """
    if not name or any(c in name for c in "/\\:") or name in (".", ".."):
        raise ValueError("invalid lock name")
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / f"{name}.lock"
    deadline = time.monotonic() + timeout
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if time.monotonic() > deadline:
                raise LockTimeout(f"lock busy: {name}") from None
            time.sleep(0.01)
        except PermissionError:
            # Windows may report a pending-delete lock file as access denied.
            if time.monotonic() > deadline:
                raise LockTimeout(f"lock busy: {name}") from None
            time.sleep(0.01)
    try:
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        yield
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(lock_path)
