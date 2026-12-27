"""Durable SQLite job queue (spec §6.3, M2).

Guarantees:
- Every state change is one transaction that also writes a `job_events`
  row and an audit-chain event; the transition table is enforced here.
- Optimistic concurrency: a transition names the version it read; a stale
  writer gets `StaleJob` instead of overwriting.
- Idempotent submission: `idempotency_key` is UNIQUE in the database, so
  resubmitting (even from another process) returns the original job.
- Leases: a worker claims a queued job with an expiring lease; an expired
  lease marks the worker as presumed dead for recovery.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from jarvis.jobs.queue import TRANSITIONS, InvalidTransition, JobState
from jarvis.storage.index import StateStore


def iso(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class StaleJob(RuntimeError):
    """Job changed since it was read (optimistic concurrency)."""


class JobNotFound(KeyError):
    pass


@dataclass(frozen=True)
class JobRecord:
    job_id: str
    kind: str
    idempotency_key: str
    payload: dict[str, Any]
    state: JobState
    version: int
    attempts: int
    max_attempts: int
    not_before: str | None
    lease_owner: str | None
    lease_expires: str | None
    approval_id: str | None
    last_error: str | None


_COLS = ("job_id, kind, idempotency_key, payload, state, version, attempts, max_attempts,"
         " not_before, lease_owner, lease_expires, approval_id, last_error")


def _row(r: tuple[Any, ...]) -> JobRecord:
    return JobRecord(r[0], r[1], r[2], json.loads(r[3]), JobState(r[4]), *r[5:])


class SqliteJobQueue:
    def __init__(self, state: StateStore, clock: Callable[[], datetime] | None = None) -> None:
        self.state = state
        self.clock = clock or (lambda: datetime.now(UTC))

    # -- reads -------------------------------------------------------------
    def get(self, job_id: str) -> JobRecord:
        rows = self.state.query(f"SELECT {_COLS} FROM jobs WHERE job_id=?", (job_id,))
        if not rows:
            raise JobNotFound(job_id)
        return _row(rows[0])

    def list_jobs(self, *states: JobState) -> list[JobRecord]:
        if not states:
            rows = self.state.query(f"SELECT {_COLS} FROM jobs ORDER BY created_at")
        else:
            marks = ",".join("?" for _ in states)
            rows = self.state.query(f"SELECT {_COLS} FROM jobs WHERE state IN ({marks}) ORDER BY created_at",
                                    tuple(s.value for s in states))
        return [_row(r) for r in rows]

    def events(self, job_id: str) -> list[tuple[str | None, str, str, str]]:
        rows = self.state.query(
            "SELECT from_state, to_state, actor, reason FROM job_events WHERE job_id=? ORDER BY seq", (job_id,))
        return [(r[0], r[1], r[2], r[3]) for r in rows]

    # -- writes ------------------------------------------------------------
    def submit(self, kind: str, idempotency_key: str, payload: dict[str, Any], *,
               max_attempts: int = 3, actor: str = "owner") -> JobRecord:
        if not idempotency_key or len(idempotency_key) > 200:
            raise ValueError("idempotency_key must be 1..200 characters")
        if not 1 <= max_attempts <= 10:
            raise ValueError("max_attempts must be within 1..10")
        body = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        job_id = str(uuid.uuid4())
        now = iso(self.clock())

        def op(c: sqlite3.Connection) -> str:
            existing = c.execute("SELECT job_id FROM jobs WHERE idempotency_key=?", (idempotency_key,)).fetchone()
            if existing:
                return str(existing[0])
            c.execute(
                "INSERT INTO jobs(job_id, kind, idempotency_key, payload, state, version, attempts, max_attempts,"
                " created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (job_id, kind, idempotency_key, body, JobState.RECEIVED.value, 1, 0, max_attempts, now, now),
            )
            c.execute("INSERT INTO job_events(job_id, from_state, to_state, actor, reason, ts) VALUES (?,?,?,?,?,?)",
                      (job_id, None, JobState.RECEIVED.value, actor, "submitted", now))
            self.state.append_audit(c, actor, "job.submit", {"kind": kind}, target=job_id)
            return job_id

        return self.get(str(self.state.transaction(op)))

    def transition(self, job: JobRecord, new_state: JobState, *, actor: str, reason: str,
                   **fields: Any) -> JobRecord:
        """Move `job` (as read at `job.version`) to `new_state`, updating optional columns."""
        if new_state not in TRANSITIONS[job.state]:
            raise InvalidTransition(f"{job.state.value} -> {new_state.value}")
        allowed = {"attempts", "not_before", "lease_owner", "lease_expires", "approval_id", "last_error"}
        if set(fields) - allowed:
            raise ValueError(f"unexpected fields: {set(fields) - allowed}")
        now = iso(self.clock())
        sets = ", ".join(f"{k}=?" for k in fields)
        sql = (f"UPDATE jobs SET state=?, version=version+1, updated_at=?{', ' + sets if sets else ''}"
               " WHERE job_id=? AND version=? AND state=?")
        params = (new_state.value, now, *fields.values(), job.job_id, job.version, job.state.value)

        def op(c: sqlite3.Connection) -> None:
            if c.execute(sql, params).rowcount != 1:
                raise StaleJob(job.job_id)
            c.execute("INSERT INTO job_events(job_id, from_state, to_state, actor, reason, ts) VALUES (?,?,?,?,?,?)",
                      (job.job_id, job.state.value, new_state.value, actor, reason[:500], now))
            self.state.append_audit(c, actor, "job.transition",
                                    {"from": job.state.value, "to": new_state.value, "reason": reason[:200]},
                                    target=job.job_id)

        self.state.transaction(op)
        return self.get(job.job_id)

    def claim(self, worker_id: str, lease: timedelta) -> JobRecord | None:
        """Atomically lease the oldest runnable queued job, or return None."""
        now_dt = self.clock()
        now = iso(now_dt)
        expires = iso(now_dt + lease)

        def op(c: sqlite3.Connection) -> str | None:
            row = c.execute(
                "SELECT job_id, version FROM jobs WHERE state=? AND (not_before IS NULL OR not_before<=?)"
                " ORDER BY created_at LIMIT 1", (JobState.QUEUED.value, now)).fetchone()
            if row is None:
                return None
            c.execute("UPDATE jobs SET state=?, version=version+1, updated_at=?, lease_owner=?, lease_expires=?"
                      " WHERE job_id=? AND version=?",
                      (JobState.EXECUTING.value, now, worker_id, expires, row[0], row[1]))
            c.execute("INSERT INTO job_events(job_id, from_state, to_state, actor, reason, ts) VALUES (?,?,?,?,?,?)",
                      (row[0], JobState.QUEUED.value, JobState.EXECUTING.value, worker_id, "claimed", now))
            self.state.append_audit(c, worker_id, "job.claim", {}, target=row[0])
            return str(row[0])

        job_id = self.state.transaction(op)
        return self.get(job_id) if job_id else None

    def expired_leases(self) -> list[JobRecord]:
        now = iso(self.clock())
        rows = self.state.query(
            f"SELECT {_COLS} FROM jobs WHERE state IN (?, ?) AND (lease_expires IS NULL OR lease_expires<=?)",
            (JobState.EXECUTING.value, JobState.VERIFYING.value, now))
        return [_row(r) for r in rows]

    # -- tool execution ledger ------------------------------------------------
    def execution_status(self, key: str) -> tuple[str, str | None] | None:
        rows = self.state.query("SELECT status, receipt FROM tool_executions WHERE idempotency_key=?", (key,))
        return (rows[0][0], rows[0][1]) if rows else None

    def record_execution_start(self, key: str, job_id: str, action: str) -> bool:
        """Insert a 'started' ledger row. False if any row already exists for the key."""
        now = iso(self.clock())

        def op(c: sqlite3.Connection) -> bool:
            try:
                c.execute("INSERT INTO tool_executions(idempotency_key, job_id, action, status, started_at)"
                          " VALUES (?,?,?,?,?)", (key, job_id, action, "started", now))
            except sqlite3.IntegrityError:
                return False
            self.state.append_audit(c, "worker", "tool.start", {"action": action, "key": key}, target=job_id)
            return True

        return bool(self.state.transaction(op))

    def record_execution_end(self, key: str, status: str, receipt: dict[str, Any] | None) -> None:
        now = iso(self.clock())

        def op(c: sqlite3.Connection) -> None:
            cur = c.execute("UPDATE tool_executions SET status=?, receipt=?, finished_at=?"
                            " WHERE idempotency_key=? AND status='started'",
                            (status, json.dumps(receipt, sort_keys=True) if receipt is not None else None, now, key))
            if cur.rowcount != 1:
                raise StaleJob(f"execution ledger not in 'started' state: {key}")
            self.state.append_audit(c, "worker", f"tool.{status}", {"key": key}, target=key)

        self.state.transaction(op)
