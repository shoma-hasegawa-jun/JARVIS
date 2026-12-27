"""Approval persistence and signing-key custody.

`SqliteApprovalStore` keeps issued approvals across restarts so a used,
expired or revoked approval stays unusable after a reboot. Consumption is
a single conditional UPDATE, so two workers can never both consume one
approval.

`DpapiKeyFile` keeps the HMAC signing key on disk encrypted with Windows
DPAPI (CurrentUser scope, via ctypes; no third-party dependency). Only the
same Windows user on the same machine can decrypt it. The key is never
written to the vault, the database, logs or backups; losing it simply
invalidates outstanding approvals (fail closed).
"""

from __future__ import annotations

import ctypes
import os
import secrets
import sqlite3
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Protocol

from jarvis.storage.index import StateStore, utcnow


class ApprovalRecord(Protocol):
    @property
    def approval_id(self) -> str: ...
    @property
    def digest(self) -> str: ...
    @property
    def owner_id(self) -> str: ...
    @property
    def expires_at(self) -> datetime: ...
    @property
    def nonce(self) -> str: ...
    @property
    def signature(self) -> str: ...


class ApprovalStore(Protocol):
    def save(self, record: ApprovalRecord) -> None: ...
    def load(self, approval_id: str) -> tuple[str, str, str, str, str] | None:
        """Return (digest, owner_id, expires_at_iso, nonce, signature) or None."""
        ...
    def consume(self, approval_id: str) -> bool: ...
    def revoke(self, approval_id: str) -> bool: ...
    def status(self, approval_id: str) -> str: ...


class InMemoryApprovalStore:
    def __init__(self) -> None:
        self._rows: dict[str, list[str | None]] = {}
        self._lock = threading.Lock()

    def save(self, record: ApprovalRecord) -> None:
        with self._lock:
            self._rows[record.approval_id] = [record.digest, record.owner_id, record.expires_at.isoformat(),
                                              record.nonce, record.signature, None, None]

    def load(self, approval_id: str) -> tuple[str, str, str, str, str] | None:
        row = self._rows.get(approval_id)
        if row is None:
            return None
        return (str(row[0]), str(row[1]), str(row[2]), str(row[3]), str(row[4]))

    def consume(self, approval_id: str) -> bool:
        with self._lock:
            row = self._rows.get(approval_id)
            if row is None or row[5] is not None or row[6] is not None:
                return False
            row[5] = utcnow()
            return True

    def revoke(self, approval_id: str) -> bool:
        with self._lock:
            row = self._rows.get(approval_id)
            if row is None or row[5] is not None or row[6] is not None:
                return False
            row[6] = utcnow()
            return True

    def status(self, approval_id: str) -> str:
        row = self._rows.get(approval_id)
        if row is None:
            return "unknown"
        return "used" if row[5] else "revoked" if row[6] else "issued"


class SqliteApprovalStore:
    def __init__(self, state: StateStore) -> None:
        self.state = state

    def save(self, record: ApprovalRecord) -> None:
        def op(c: sqlite3.Connection) -> None:
            c.execute(
                "INSERT INTO approvals(approval_id, digest, owner_id, expires_at, nonce, signature, created_at)"
                " VALUES (?,?,?,?,?,?,?)",
                (record.approval_id, record.digest, record.owner_id, record.expires_at.isoformat(),
                 record.nonce, record.signature, utcnow()),
            )
            self.state.append_audit(c, record.owner_id, "approval.issue", {"digest": record.digest},
                                    target=record.approval_id)

        self.state.transaction(op)

    def load(self, approval_id: str) -> tuple[str, str, str, str, str] | None:
        rows = self.state.query(
            "SELECT digest, owner_id, expires_at, nonce, signature FROM approvals WHERE approval_id=?",
            (approval_id,),
        )
        return (rows[0][0], rows[0][1], rows[0][2], rows[0][3], rows[0][4]) if rows else None

    def _mark(self, approval_id: str, column: str, action: str) -> bool:
        def op(c: sqlite3.Connection) -> bool:
            cur = c.execute(
                f"UPDATE approvals SET {column}=? WHERE approval_id=? AND used_at IS NULL AND revoked_at IS NULL",
                (utcnow(), approval_id),
            )
            if cur.rowcount == 1:
                self.state.append_audit(c, "policy", action, {}, target=approval_id)
                return True
            return False

        return bool(self.state.transaction(op))

    def consume(self, approval_id: str) -> bool:
        return self._mark(approval_id, "used_at", "approval.consume")

    def revoke(self, approval_id: str) -> bool:
        return self._mark(approval_id, "revoked_at", "approval.revoke")

    def status(self, approval_id: str) -> str:
        rows = self.state.query("SELECT used_at, revoked_at FROM approvals WHERE approval_id=?", (approval_id,))
        if not rows:
            return "unknown"
        return "used" if rows[0][0] else "revoked" if rows[0][1] else "issued"


# -- signing keys ----------------------------------------------------------


class KeyProvider(Protocol):
    def get_key(self) -> bytes: ...


class EphemeralKey:
    """Process-local key: approvals die with the process (M1 behaviour)."""

    def __init__(self) -> None:
        self._key = secrets.token_bytes(32)

    def get_key(self) -> bytes:
        return self._key


class KeyUnavailable(RuntimeError):
    pass


class _Blob(ctypes.Structure):
    _fields_ = [("cbData", ctypes.c_uint32), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]


def _dpapi(data: bytes, protect: bool) -> bytes:
    if sys.platform != "win32":
        raise KeyUnavailable("DPAPI is only available on Windows")
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    buf = ctypes.create_string_buffer(data, len(data))
    blob_in = _Blob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_ubyte)))
    blob_out = _Blob()
    entropy_raw = b"jarvis-policy-signing-key-v1"
    ebuf = ctypes.create_string_buffer(entropy_raw, len(entropy_raw))
    entropy = _Blob(len(entropy_raw), ctypes.cast(ebuf, ctypes.POINTER(ctypes.c_ubyte)))
    flags = 0x1  # CRYPTPROTECT_UI_FORBIDDEN
    fn = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
    ok = fn(ctypes.byref(blob_in), None, ctypes.byref(entropy), None, None, flags, ctypes.byref(blob_out))
    if not ok:
        raise KeyUnavailable(f"DPAPI call failed (error {ctypes.get_last_error()})")
    try:
        return ctypes.string_at(blob_out.pbData, blob_out.cbData)
    finally:
        kernel32.LocalFree(blob_out.pbData)


class DpapiKeyFile:
    """Signing key persisted under DPAPI protection at `path`."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._cached: bytes | None = None
        self._lock = threading.Lock()

    def get_key(self) -> bytes:
        with self._lock:
            if self._cached is None:
                self._cached = self._load_or_create()
            return self._cached

    def _load_or_create(self) -> bytes:
        if self.path.exists():
            key = _dpapi(self.path.read_bytes(), protect=False)
            if len(key) != 32:
                raise KeyUnavailable("signing key file is corrupt")
            return key
        key = secrets.token_bytes(32)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0), 0o600)
        except FileExistsError:  # another process created it first
            return self._load_or_create()
        try:
            os.write(fd, _dpapi(key, protect=True))
            os.fsync(fd)
        finally:
            os.close(fd)
        return key
