"""Ordered, forward-only SQLite schema migrations.

Each migration runs in its own IMMEDIATE transaction together with the
version bump, so a failed migration leaves the previous version intact.
Opening a database whose version is newer than this code refuses to run
(no silent downgrade).
"""

from __future__ import annotations

import sqlite3

V1_MEMORY = """
CREATE TABLE IF NOT EXISTS memory_documents (
    id TEXT PRIMARY KEY,
    vault_path TEXT NOT NULL,
    status TEXT NOT NULL,
    title TEXT NOT NULL,
    content_hash TEXT NOT NULL UNIQUE,
    revision INTEGER NOT NULL,
    sensitivity TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS memory_tombstones (
    content_hash TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    forgotten_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    target TEXT NOT NULL,
    details TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    hash TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
    id UNINDEXED, title, body, tokenize = 'trigram'
);
"""

V2_JOBS_APPROVALS = """
CREATE TABLE jobs (
    job_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    payload TEXT NOT NULL,
    state TEXT NOT NULL,
    version INTEGER NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL,
    not_before TEXT,
    lease_owner TEXT,
    lease_expires TEXT,
    approval_id TEXT,
    last_error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX jobs_state ON jobs(state, not_before);
CREATE TABLE job_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL REFERENCES jobs(job_id),
    from_state TEXT,
    to_state TEXT NOT NULL,
    actor TEXT NOT NULL,
    reason TEXT NOT NULL,
    ts TEXT NOT NULL
);
CREATE TABLE approvals (
    approval_id TEXT PRIMARY KEY,
    digest TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    nonce TEXT NOT NULL UNIQUE,
    signature TEXT NOT NULL,
    created_at TEXT NOT NULL,
    used_at TEXT,
    revoked_at TEXT
);
CREATE TABLE tool_executions (
    idempotency_key TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES jobs(job_id),
    action TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('started', 'succeeded', 'failed')),
    receipt TEXT,
    started_at TEXT NOT NULL,
    finished_at TEXT
);
"""

V3_HANDOFFS = """
CREATE TABLE handoffs (
    handoff_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    parent_id TEXT,
    source_agent TEXT NOT NULL,
    target_agent TEXT NOT NULL,
    envelope TEXT NOT NULL,
    digest TEXT NOT NULL UNIQUE,
    state TEXT NOT NULL,
    version INTEGER NOT NULL,
    expires_at TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE handoff_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    handoff_id TEXT NOT NULL REFERENCES handoffs(handoff_id),
    from_state TEXT,
    to_state TEXT NOT NULL,
    actor TEXT NOT NULL,
    reason TEXT NOT NULL,
    ts TEXT NOT NULL
);
CREATE TABLE agent_reports (
    report_id TEXT PRIMARY KEY,
    handoff_id TEXT NOT NULL REFERENCES handoffs(handoff_id),
    report TEXT NOT NULL,
    digest TEXT NOT NULL,
    verdict TEXT NOT NULL,
    reasons TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""

V4_PROVIDER_HEALTH = """
CREATE TABLE provider_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    provider TEXT NOT NULL,
    kind TEXT NOT NULL,
    detail TEXT NOT NULL,
    retry_after TEXT,
    observed_at TEXT NOT NULL
);
CREATE INDEX provider_events_provider ON provider_events(provider, seq);
CREATE TABLE provider_usage (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    provider TEXT NOT NULL,
    reference TEXT NOT NULL,
    usd REAL,
    units TEXT NOT NULL,
    observed_at TEXT NOT NULL
);
CREATE TABLE owner_notifications (
    notification_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    subject TEXT NOT NULL,
    body TEXT NOT NULL,
    reference TEXT,
    created_at TEXT NOT NULL,
    read_at TEXT
);
"""

V5_HANDOFF_REPO_HEAD = """
ALTER TABLE handoffs ADD COLUMN repo_head TEXT;
"""

V6_RECALL_FEEDBACK = """
CREATE TABLE recall_queries (
    query_id TEXT PRIMARY KEY,
    query TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('grounded', 'unknown')),
    evidence TEXT NOT NULL,
    max_sensitivity TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE recall_feedback (
    feedback_id TEXT PRIMARY KEY,
    query_id TEXT NOT NULL REFERENCES recall_queries(query_id),
    rating TEXT NOT NULL CHECK (rating IN ('helpful', 'not_helpful', 'wrong', 'missing')),
    doc_id TEXT,
    note TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX recall_feedback_doc ON recall_feedback(doc_id);
"""

MIGRATIONS: tuple[tuple[int, str, str], ...] = (
    (1, "memory index, tombstones, audit chain", V1_MEMORY),
    (2, "durable jobs, approvals, tool executions", V2_JOBS_APPROVALS),
    (3, "agent handoffs and reports", V3_HANDOFFS),
    (4, "provider health, usage and owner notifications", V4_PROVIDER_HEALTH),
    (5, "record repository commit per handoff", V5_HANDOFF_REPO_HEAD),
    (6, "memory recall queries and owner feedback", V6_RECALL_FEEDBACK),
)
LATEST = MIGRATIONS[-1][0]


class SchemaTooNew(RuntimeError):
    """The database was written by a newer JARVIS version."""


def current_version(conn: sqlite3.Connection) -> int:
    has_table = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_version'"
    ).fetchone()
    if has_table:
        row = conn.execute("SELECT MAX(version) FROM schema_version").fetchone()
        return int(row[0] or 0)
    legacy = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_documents'"
    ).fetchone()
    return 1 if legacy else 0  # M1 databases predate version tracking


def migrate(conn: sqlite3.Connection, target: int = LATEST) -> list[int]:
    """Apply pending migrations up to `target`. Returns versions applied."""
    version = current_version(conn)  # must be read before schema_version is created
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_version ("
        " version INTEGER PRIMARY KEY, description TEXT NOT NULL,"
        " applied_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')))"
    )
    if version == 1 and not conn.execute("SELECT 1 FROM schema_version").fetchone():
        conn.execute("INSERT INTO schema_version(version, description) VALUES (1, 'adopted legacy M1 schema')")
    if version > LATEST:
        raise SchemaTooNew(f"database schema v{version} is newer than supported v{LATEST}")
    applied: list[int] = []
    for number, description, sql in MIGRATIONS:
        if number <= version or number > target:
            continue
        safe_desc = description.replace("'", "''")
        script = (
            f"BEGIN IMMEDIATE;\n{sql}\n"
            f"INSERT INTO schema_version(version, description) VALUES ({number}, '{safe_desc}');\nCOMMIT;"
        )
        try:
            conn.executescript(script)
        except sqlite3.Error:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        applied.append(number)
    return applied
