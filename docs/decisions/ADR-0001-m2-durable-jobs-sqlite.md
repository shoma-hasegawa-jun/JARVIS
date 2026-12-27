# ADR-0001: M2 durable jobs and approvals on SQLite

- **Status:** Accepted for M2 (2026-11-13). Revisit at M3/M4 if the triggers below occur.
- **Context:** Spec §2.2 allows "SQLite for zero-dependency proof or PostgreSQL if available".
  Docker Engine is stopped and PostgreSQL is not installed on the owner's PC (M0 report).
  M2 needs jobs, approvals and audit to survive restarts without duplicate side effects.

## Decision

1. **SQLite (WAL) in `var/<root>/state/jarvis.db`**, shared with the M1 memory index,
   with forward-only numbered migrations (`src/jarvis/storage/migrations.py`).
   Newer-than-code schemas are refused; each migration is one transaction.
2. **Every job transition is one transaction** that writes the job row (optimistic
   `version` check), a `job_events` row and an audit-chain event.
3. **Tool-execution ledger** (`tool_executions`, one row per job attempt) is written
   *before* an adapter runs. Recovery decides from the ledger, never by blind retry:
   no row → requeue; `started` → `adapter.lookup()` or manual review; `succeeded` → verify only.
4. **Approvals persist** in `approvals`; consumption is a single conditional `UPDATE`
   (`used_at IS NULL AND revoked_at IS NULL`). Approvals stay single-use across restarts.
   After a crash that consumed an approval, the job returns to `awaiting_approval`.
5. **Approval signing key**: 32 random bytes, HMAC-SHA256, stored at
   `state/policy.key` encrypted with **Windows DPAPI (CurrentUser)** via `ctypes`.
   The key is not in the DB, vault, logs or backups. Restoring a backup on another PC
   therefore invalidates outstanding approvals — intended (fail closed).
6. Transient adapter errors retry with exponential backoff, bounded by `max_attempts`;
   approved jobs go back to the owner instead of retrying automatically.

## Consequences

- Zero new services, no open ports. Single-host only; multiple worker *threads/processes*
  on one machine are safe via `BEGIN IMMEDIATE` and leases.
- A process with write access to the DB can still cancel or corrupt jobs, but cannot mint
  a valid approval without the DPAPI-protected key (tested: forged approval rows are blocked).
- **Triggers to move to PostgreSQL:** multiple machines or a phone backend writing jobs
  concurrently, sustained lock contention, or need for row-level security.

## Verified by

`tests/integration/test_jobs_durable.py`, `tests/security/test_job_adversarial.py`,
`tests/security/test_policy_persistence.py`, `tests/unit/test_migrations.py`;
mutation checks of 12 guards (all detected).
