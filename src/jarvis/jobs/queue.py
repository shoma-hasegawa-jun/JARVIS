"""Job state machine and queue interface (spec §6.3) — in-memory mock at M1.

A durable SQLite/PostgreSQL implementation is the M2 deliverable.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol


class JobState(str, Enum):
    RECEIVED = "received"
    VALIDATED = "validated"
    PLANNED = "planned"
    AWAITING_APPROVAL = "awaiting_approval"
    QUEUED = "queued"
    EXECUTING = "executing"
    VERIFYING = "verifying"
    COMPLETED = "completed"
    BLOCKED = "blocked"
    FAILED = "failed"
    CANCELLED = "cancelled"
    NEEDS_MANUAL_REVIEW = "needs_manual_review"
    COMPENSATING = "compensating"


S = JobState
_TERMINAL = {S.COMPLETED, S.FAILED, S.CANCELLED}
TRANSITIONS: dict[JobState, set[JobState]] = {
    S.RECEIVED: {S.VALIDATED, S.FAILED, S.CANCELLED},
    S.VALIDATED: {S.PLANNED, S.FAILED, S.CANCELLED},
    S.PLANNED: {S.AWAITING_APPROVAL, S.QUEUED, S.CANCELLED},
    S.AWAITING_APPROVAL: {S.QUEUED, S.BLOCKED, S.CANCELLED},
    S.QUEUED: {S.EXECUTING, S.CANCELLED},
    # EXECUTING -> QUEUED: bounded retry, or crash recovery when no side effect started.
    # EXECUTING -> AWAITING_APPROVAL: crash recovery after the approval was consumed but
    #   before any side effect started (owner must re-approve; approvals are single-use).
    # EXECUTING -> BLOCKED: policy refused at execution time.
    S.EXECUTING: {S.VERIFYING, S.QUEUED, S.AWAITING_APPROVAL, S.BLOCKED, S.FAILED,
                  S.NEEDS_MANUAL_REVIEW, S.COMPENSATING},
    S.VERIFYING: {S.COMPLETED, S.FAILED, S.NEEDS_MANUAL_REVIEW},
    S.BLOCKED: {S.AWAITING_APPROVAL, S.CANCELLED},
    S.NEEDS_MANUAL_REVIEW: {S.QUEUED, S.FAILED, S.CANCELLED},
    S.COMPENSATING: {S.FAILED, S.NEEDS_MANUAL_REVIEW},
    S.COMPLETED: set(), S.FAILED: set(), S.CANCELLED: set(),
}


class InvalidTransition(RuntimeError):
    pass


@dataclass
class Job:
    job_id: str
    kind: str
    idempotency_key: str
    payload: dict[str, object]
    state: JobState = JobState.RECEIVED
    history: list[JobState] = field(default_factory=lambda: [JobState.RECEIVED])


class JobQueue(Protocol):
    def submit(self, kind: str, idempotency_key: str, payload: dict[str, object]) -> Job: ...
    def transition(self, job_id: str, new_state: JobState) -> Job: ...
    def get(self, job_id: str) -> Job: ...


class InMemoryJobQueue:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._by_key: dict[str, str] = {}
        self._lock = threading.Lock()

    def submit(self, kind: str, idempotency_key: str, payload: dict[str, object]) -> Job:
        with self._lock:
            if idempotency_key in self._by_key:
                return self._jobs[self._by_key[idempotency_key]]
            job = Job(str(uuid.uuid4()), kind, idempotency_key, dict(payload))
            self._jobs[job.job_id] = job
            self._by_key[idempotency_key] = job.job_id
            return job

    def transition(self, job_id: str, new_state: JobState) -> Job:
        with self._lock:
            job = self._jobs[job_id]
            if new_state not in TRANSITIONS[job.state]:
                raise InvalidTransition(f"{job.state.value} -> {new_state.value}")
            job.state = new_state
            job.history.append(new_state)
            return job

    def get(self, job_id: str) -> Job:
        return self._jobs[job_id]
