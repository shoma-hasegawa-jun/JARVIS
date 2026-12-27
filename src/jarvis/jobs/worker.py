"""Planner, worker and crash recovery for durable jobs (spec §6.3, M2).

Side effects happen only through a registered `ToolAdapter`, only after
the policy broker authorizes the exact proposal, and only after a
`started` row is written to the tool-execution ledger. That ledger row is
what makes restarts safe:

| ledger state after crash | meaning                         | recovery                                |
|--------------------------|---------------------------------|-----------------------------------------|
| no row                   | nothing was attempted           | requeue (or re-approval if consumed)    |
| started                  | outcome unknown                 | adapter.lookup(); else manual review    |
| succeeded                | effect done, not yet verified   | verify postcondition, never re-execute  |
| failed                   | adapter reported failure        | manual review                           |

Ambiguous outcomes are never blindly retried.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Protocol

from jarvis.jobs.queue import JobState
from jarvis.jobs.sqlite_queue import JobRecord, SqliteJobQueue, iso
from jarvis.policy.broker import ActionProposal, Approval, PolicyBroker, PolicyDenied

S = JobState


class TransientError(Exception):
    """Adapter guarantees the effect was NOT applied and a later retry may succeed."""


class ToolAdapter(Protocol):
    action: str

    def execute(self, target: str, params: dict[str, Any], idempotency_key: str) -> dict[str, Any]:
        """Perform the effect; must be idempotent for the same key. Returns a receipt."""
        ...

    def lookup(self, idempotency_key: str) -> dict[str, Any] | None:
        """Return the receipt if the effect for this key already happened, else None."""
        ...

    def verify(self, receipt: dict[str, Any], target: str, params: dict[str, Any]) -> bool:
        """Independently check the postcondition."""
        ...


@dataclass(frozen=True)
class WorkerConfig:
    worker_id: str
    lease: timedelta = timedelta(seconds=60)
    backoff_base: timedelta = timedelta(seconds=2)


def proposal_of(job: JobRecord) -> ActionProposal:
    p = job.payload
    return ActionProposal(str(p["action"]), str(p["target"]), dict(p.get("params", {})),
                          requested_by=str(p.get("requested_by", "owner")))


def ledger_key(job: JobRecord) -> str:
    return f"{job.job_id}:{job.attempts}"


class Orchestrator:
    def __init__(self, queue: SqliteJobQueue, policy: PolicyBroker,
                 adapters: dict[str, ToolAdapter], config: WorkerConfig) -> None:
        self.queue = queue
        self.policy = policy
        self.adapters = dict(adapters)
        self.config = config

    # -- owner/planner side -------------------------------------------------
    def submit_action(self, proposal: ActionProposal, idempotency_key: str, *, max_attempts: int = 3) -> JobRecord:
        payload = {"action": proposal.action, "target": proposal.target, "params": proposal.params,
                   "requested_by": proposal.requested_by}
        job = self.queue.submit(proposal.action, idempotency_key, payload, max_attempts=max_attempts)
        return self.plan(job) if job.state is S.RECEIVED else job

    def plan(self, job: JobRecord) -> JobRecord:
        proposal = proposal_of(job)
        try:
            self.policy.rule_for(proposal)
        except PolicyDenied as exc:
            return self.queue.transition(job, S.FAILED, actor="planner", reason=f"policy: {exc}",
                                         last_error=str(exc))
        if proposal.action not in self.adapters:
            return self.queue.transition(job, S.FAILED, actor="planner", reason="no reviewed adapter",
                                         last_error="no adapter")
        job = self.queue.transition(job, S.VALIDATED, actor="planner", reason="allowlisted, adapter present")
        job = self.queue.transition(job, S.PLANNED, actor="planner", reason="single-step action")
        if self.policy.requires_approval(proposal):
            return self.queue.transition(job, S.AWAITING_APPROVAL, actor="planner", reason="owner approval required")
        return self.queue.transition(job, S.QUEUED, actor="planner", reason="no approval required")

    def approval_proposal(self, job_id: str) -> ActionProposal:
        """The exact proposal the owner is asked to approve for this job."""
        return proposal_of(self.queue.get(job_id))

    def attach_approval(self, job_id: str, approval: Approval) -> JobRecord:
        job = self.queue.get(job_id)
        if job.state not in (S.AWAITING_APPROVAL, S.BLOCKED):
            raise PolicyDenied(f"job is {job.state.value}, not awaiting approval")
        if job.state is S.BLOCKED:
            job = self.queue.transition(job, S.AWAITING_APPROVAL, actor="owner", reason="re-approval")
        # Cheap pre-check; the binding check happens again (and consumes) at execution.
        rule = self.policy.rule_for(proposal_of(job))
        if approval.digest != proposal_of(job).digest(rule.tier):
            raise PolicyDenied("approval does not match this job's exact action")
        return self.queue.transition(job, S.QUEUED, actor="owner", reason="approved",
                                     approval_id=approval.approval_id)

    def cancel(self, job_id: str, actor: str = "owner") -> JobRecord:
        job = self.queue.get(job_id)
        return self.queue.transition(job, S.CANCELLED, actor=actor, reason="cancelled by owner")

    # -- worker side ------------------------------------------------------------
    def run_once(self) -> JobRecord | None:
        job = self.queue.claim(self.config.worker_id, self.config.lease)
        if job is None:
            return None
        return self._execute(job)

    def run_until_idle(self, limit: int = 100) -> list[JobRecord]:
        done: list[JobRecord] = []
        for _ in range(limit):
            job = self.run_once()
            if job is None:
                break
            done.append(job)
        return done

    def _execute(self, job: JobRecord) -> JobRecord:
        proposal = proposal_of(job)
        adapter = self.adapters.get(proposal.action)
        if adapter is None:
            return self.queue.transition(job, S.FAILED, actor=self.config.worker_id, reason="adapter missing")
        approval = self.policy.load_approval(job.approval_id) if job.approval_id else None
        try:
            self.policy.authorize(proposal, approval)
        except PolicyDenied as exc:
            return self.queue.transition(job, S.BLOCKED, actor=self.config.worker_id, reason=f"policy: {exc}",
                                         last_error=str(exc), approval_id=None)
        key = ledger_key(job)
        if not self.queue.record_execution_start(key, job.job_id, proposal.action):
            return self.queue.transition(job, S.NEEDS_MANUAL_REVIEW, actor=self.config.worker_id,
                                         reason="execution ledger already has this attempt")
        try:
            receipt = adapter.execute(proposal.target, proposal.params, job.idempotency_key)
        except TransientError as exc:
            self.queue.record_execution_end(key, "failed", {"error": str(exc)[:200]})
            return self._after_transient(job, proposal, str(exc))
        except Exception as exc:  # noqa: BLE001 - any adapter error is a recorded permanent failure
            self.queue.record_execution_end(key, "failed", {"error": str(exc)[:200]})
            return self.queue.transition(job, S.FAILED, actor=self.config.worker_id,
                                         reason=f"adapter error: {type(exc).__name__}", last_error=str(exc)[:500])
        self.queue.record_execution_end(key, "succeeded", receipt)
        job = self.queue.transition(job, S.VERIFYING, actor=self.config.worker_id, reason="effect recorded")
        return self._verify(job, adapter, receipt)

    def _after_transient(self, job: JobRecord, proposal: ActionProposal, error: str) -> JobRecord:
        attempts = job.attempts + 1
        if attempts >= job.max_attempts:
            return self.queue.transition(job, S.FAILED, actor=self.config.worker_id,
                                         reason=f"retries exhausted ({attempts})", attempts=attempts,
                                         last_error=error[:500])
        if job.approval_id:  # approvals are single-use: the owner decides whether to retry
            return self.queue.transition(job, S.AWAITING_APPROVAL, actor=self.config.worker_id,
                                         reason="transient failure; re-approval required", attempts=attempts,
                                         approval_id=None, last_error=error[:500])
        delay = self.config.backoff_base * (2 ** (attempts - 1))
        return self.queue.transition(job, S.QUEUED, actor=self.config.worker_id,
                                     reason=f"transient failure; retry after {delay}", attempts=attempts,
                                     not_before=iso(self.queue.clock() + delay), last_error=error[:500],
                                     lease_owner=None, lease_expires=None)

    def _verify(self, job: JobRecord, adapter: ToolAdapter, receipt: dict[str, Any]) -> JobRecord:
        proposal = proposal_of(job)
        try:
            ok = adapter.verify(receipt, proposal.target, proposal.params)
        except Exception:  # noqa: BLE001 - a failed check counts as "not verified", never success
            ok = False
        if ok:
            return self.queue.transition(job, S.COMPLETED, actor=self.config.worker_id, reason="postcondition verified",
                                         lease_owner=None, lease_expires=None)
        return self.queue.transition(job, S.NEEDS_MANUAL_REVIEW, actor=self.config.worker_id,
                                     reason="postcondition not verified")

    # -- recovery -----------------------------------------------------------------
    def recover(self) -> list[JobRecord]:
        """Reconcile jobs whose worker lease expired (worker presumed crashed)."""
        out: list[JobRecord] = []
        for job in self.queue.expired_leases():
            out.append(self._recover_one(job))
        return out

    def _recover_one(self, job: JobRecord) -> JobRecord:
        actor = f"{self.config.worker_id}/recovery"
        proposal = proposal_of(job)
        adapter = self.adapters.get(proposal.action)
        status = self.queue.execution_status(ledger_key(job))
        if job.state is S.VERIFYING and (status is None or status[0] != "succeeded"):
            return self.queue.transition(job, S.NEEDS_MANUAL_REVIEW, actor=actor, reason="verifying without receipt")
        if status is None:  # nothing was attempted
            attempts = job.attempts + 1
            if attempts >= job.max_attempts:
                return self.queue.transition(job, S.NEEDS_MANUAL_REVIEW, actor=actor,
                                             reason="repeated crashes before execution", attempts=attempts)
            if job.approval_id and self.policy.store.status(job.approval_id) != "issued":
                return self.queue.transition(job, S.AWAITING_APPROVAL, actor=actor, attempts=attempts,
                                             reason="crash after approval was consumed; re-approval required",
                                             approval_id=None, lease_owner=None, lease_expires=None)
            return self.queue.transition(job, S.QUEUED, actor=actor, reason="crash before execution; requeued",
                                         attempts=attempts, lease_owner=None, lease_expires=None)
        state, _receipt = status
        if state == "started":
            found = adapter.lookup(job.idempotency_key) if adapter else None
            if found is None:
                return self.queue.transition(job, S.NEEDS_MANUAL_REVIEW, actor=actor,
                                             reason="outcome unknown after crash; not retried")
            self.queue.record_execution_end(ledger_key(job), "succeeded", found)
            job = self.queue.transition(job, S.VERIFYING, actor=actor, reason="reconciled via adapter lookup")
            assert adapter is not None
            return self._verify(job, adapter, found)
        if state == "succeeded" and adapter is not None:
            receipt = json.loads(_receipt) if _receipt else {}
            if job.state is S.EXECUTING:
                job = self.queue.transition(job, S.VERIFYING, actor=actor, reason="effect already recorded")
            return self._verify(job, adapter, receipt)
        return self.queue.transition(job, S.NEEDS_MANUAL_REVIEW, actor=actor, reason=f"ledger state {state}")
