"""SQLite operational state: document index, tombstones and audit chain.

Operational state lives outside the vault (spec §4.1). The audit log is a
hash chain: each event's hash covers the previous hash, so any edit or
deletion of a past event is detectable by `verify_audit_chain`.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jarvis.storage.migrations import migrate

GENESIS = "0" * 64


def utcnow() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


@dataclass(frozen=True)
class DocRow:
    id: str
    vault_path: str
    status: str
    title: str
    content_hash: str
    revision: int
    sensitivity: str


class StateStore:
    """Thread-safe wrapper around a single SQLite connection."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        # Overwrite deleted content with zeros so "forget" does not leave text in free pages.
        self._conn.execute("PRAGMA secure_delete=ON")
        self.applied_migrations = migrate(self._conn)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # -- transactions -------------------------------------------------
    def transaction(self, fn: Any) -> Any:
        """Run `fn(conn)` inside one IMMEDIATE transaction (public for M2 stores)."""
        return self._tx(fn)

    def query(self, sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
        with self._lock:
            return list(self._conn.execute(sql, params).fetchall())

    def _tx(self, fn: Any) -> Any:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                result = fn(self._conn)
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._conn.execute("COMMIT")
            return result

    # -- documents ----------------------------------------------------
    def get(self, doc_id: str) -> DocRow | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, vault_path, status, title, content_hash, revision, sensitivity"
                " FROM memory_documents WHERE id=?",
                (doc_id,),
            ).fetchone()
        return DocRow(*row) if row else None

    def find_by_hash(self, content_hash: str) -> DocRow | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, vault_path, status, title, content_hash, revision, sensitivity"
                " FROM memory_documents WHERE content_hash=?",
                (content_hash,),
            ).fetchone()
        return DocRow(*row) if row else None

    def is_tombstoned(self, content_hash: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM memory_tombstones WHERE content_hash=?", (content_hash,)
            ).fetchone()
        return row is not None

    def insert_document(self, row: DocRow, audit: tuple[str, str, dict[str, Any]]) -> None:
        def op(c: sqlite3.Connection) -> None:
            now = utcnow()
            c.execute(
                "INSERT INTO memory_documents VALUES (?,?,?,?,?,?,?,?,?)",
                (row.id, row.vault_path, row.status, row.title, row.content_hash,
                 row.revision, row.sensitivity, now, now),
            )
            self._append_audit(c, *audit, target=row.id)

        self._tx(op)

    def update_document(
        self, row: DocRow, expected_revision: int, audit: tuple[str, str, dict[str, Any]],
        fts_body: str | None = None,
        fts_title: str | None = None,
    ) -> None:
        def op(c: sqlite3.Connection) -> None:
            cur = c.execute(
                "UPDATE memory_documents SET vault_path=?, status=?, title=?, content_hash=?,"
                " revision=?, sensitivity=?, updated_at=? WHERE id=? AND revision=?",
                (row.vault_path, row.status, row.title, row.content_hash, row.revision,
                 row.sensitivity, utcnow(), row.id, expected_revision),
            )
            if cur.rowcount != 1:
                raise RevisionConflict(row.id)
            c.execute("DELETE FROM memory_fts WHERE id=?", (row.id,))
            if fts_body is not None:
                c.execute("INSERT INTO memory_fts(id, title, body) VALUES (?,?,?)",
                          (row.id, fts_title if fts_title is not None else row.title, fts_body))
            self._append_audit(c, *audit, target=row.id)

        self._tx(op)

    def forget_document(self, doc_id: str, content_hash: str, audit: tuple[str, str, dict[str, Any]]) -> None:
        def op(c: sqlite3.Connection) -> None:
            c.execute("DELETE FROM memory_fts WHERE id=?", (doc_id,))
            c.execute("DELETE FROM memory_documents WHERE id=?", (doc_id,))
            c.execute("INSERT OR REPLACE INTO memory_tombstones VALUES (?,?,?)",
                      (content_hash, doc_id, utcnow()))
            self._append_audit(c, *audit, target=doc_id)

        self._tx(op)
        with self._lock:
            # Merge FTS segments (drops deleted tokens) and flush the WAL so old pages vanish.
            self._conn.execute("INSERT INTO memory_fts(memory_fts) VALUES('optimize')")
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def search(self, terms: list[str], statuses: tuple[str, ...], limit: int) -> list[tuple[str, str]]:
        """Return (id, snippet) for documents whose title/body contains all terms."""
        if not terms:
            return []
        clauses = " AND ".join("(f.title LIKE ? ESCAPE '\\' OR f.body LIKE ? ESCAPE '\\')" for _ in terms)
        params: list[Any] = []
        for t in terms:
            esc = t.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            params += [f"%{esc}%", f"%{esc}%"]
        placeholders = ",".join("?" for _ in statuses)
        sql = (
            "SELECT f.id, substr(f.body, 1, 200) FROM memory_fts f JOIN memory_documents d ON d.id=f.id"
            f" WHERE d.status IN ({placeholders}) AND {clauses} ORDER BY d.updated_at DESC LIMIT ?"
        )
        with self._lock:
            return [(r[0], r[1]) for r in self._conn.execute(sql, (*statuses, *params, limit))]

    # -- audit --------------------------------------------------------
    def audit(self, actor: str, action: str, target: str, details: dict[str, Any]) -> None:
        self._tx(lambda c: self._append_audit(c, actor, action, details, target=target))

    @staticmethod
    def _event_hash(prev: str, ts: str, actor: str, action: str, target: str, details: str) -> str:
        payload = json.dumps([prev, ts, actor, action, target, details], ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def append_audit(
        self, c: sqlite3.Connection, actor: str, action: str, details: dict[str, Any], *, target: str
    ) -> None:
        """Append an audit event inside a caller-owned transaction."""
        self._append_audit(c, actor, action, details, target=target)

    def _append_audit(
        self, c: sqlite3.Connection, actor: str, action: str, details: dict[str, Any], *, target: str
    ) -> None:
        last = c.execute("SELECT hash FROM audit_events ORDER BY seq DESC LIMIT 1").fetchone()
        prev = last[0] if last else GENESIS
        ts = utcnow()
        det = json.dumps(details, ensure_ascii=False, sort_keys=True)
        h = self._event_hash(prev, ts, actor, action, target, det)
        c.execute(
            "INSERT INTO audit_events(ts, actor, action, target, details, prev_hash, hash)"
            " VALUES (?,?,?,?,?,?,?)",
            (ts, actor, action, target, det, prev, h),
        )

    def audit_events(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT seq, ts, actor, action, target, details, prev_hash, hash FROM audit_events ORDER BY seq"
            ).fetchall()
        keys = ("seq", "ts", "actor", "action", "target", "details", "prev_hash", "hash")
        return [dict(zip(keys, r, strict=True)) for r in rows]

    def verify_audit_chain(self) -> bool:
        prev = GENESIS
        for e in self.audit_events():
            if e["prev_hash"] != prev:
                return False
            if self._event_hash(prev, e["ts"], e["actor"], e["action"], e["target"], e["details"]) != e["hash"]:
                return False
            prev = e["hash"]
        return True

    def raw_execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        """Test hook for tamper simulation. Not used by production code paths."""
        with self._lock:
            self._conn.execute(sql, params)

    def backup_to(self, dest: Path) -> None:
        """Consistent online copy using the SQLite backup API."""
        with self._lock:
            target = sqlite3.connect(dest)
            try:
                self._conn.backup(target)
            finally:
                target.close()


class RevisionConflict(RuntimeError):
    """Optimistic concurrency check failed."""
