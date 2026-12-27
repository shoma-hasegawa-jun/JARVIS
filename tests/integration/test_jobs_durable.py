from __future__ import annotations

import threading
import unittest
from unittest import mock

from jarvis.jobs.queue import JobState as S
from jarvis.jobs.sqlite_queue import StaleJob
from jarvis.policy.broker import ActionProposal, PolicyDenied
from tests.jobs_fixtures import JobsTestCase, SimulatedCrash


def append(line: str) -> ActionProposal:
    return ActionProposal("local.append", "log", {"line": line})


def append_approved(line: str) -> ActionProposal:
    return ActionProposal("local.append_approved", "log", {"line": line})


class HappyPathTests(JobsTestCase):
    def test_no_approval_job_runs_to_completion_once(self) -> None:
        job = self.orch.submit_action(append("a"), "k-a")
        self.assertIs(job.state, S.QUEUED)
        done = self.orch.run_once()
        assert done is not None
        self.assertIs(done.state, S.COMPLETED)
        self.assertEqual(self.effects(), 1)
        states = [to for _, to, _, _ in self.queue.events(job.job_id)]
        self.assertEqual(states, ["received", "validated", "planned", "queued", "executing", "verifying", "completed"])
        self.assertTrue(self.state.verify_audit_chain())

    def test_approval_job_waits_for_owner(self) -> None:
        job = self.orch.submit_action(append_approved("b"), "k-b")
        self.assertIs(job.state, S.AWAITING_APPROVAL)
        self.assertIsNone(self.orch.run_once(), "worker must not pick up unapproved jobs")
        approval = self.owner.approve(self.orch.approval_proposal(job.job_id))
        self.orch.attach_approval(job.job_id, approval)
        done = self.orch.run_once()
        assert done is not None
        self.assertIs(done.state, S.COMPLETED)
        self.assertEqual(self.policy.store.status(approval.approval_id), "used")

    def test_duplicate_submission_executes_once(self) -> None:
        a = self.orch.submit_action(append("dup"), "same-key")
        b = self.orch.submit_action(append("dup"), "same-key")
        self.assertEqual(a.job_id, b.job_id)
        self.restart()
        c = self.orch.submit_action(append("dup"), "same-key")
        self.assertEqual(a.job_id, c.job_id)
        self.orch.run_until_idle()
        self.orch.run_until_idle()
        self.assertEqual(self.effects(), 1)

    def test_cancelled_job_never_runs(self) -> None:
        job = self.orch.submit_action(append("x"), "k-x")
        self.orch.cancel(job.job_id)
        self.assertEqual(self.orch.run_until_idle(), [])
        self.assertEqual(self.effects(), 0)

    def test_stale_writer_is_rejected(self) -> None:
        job = self.orch.submit_action(append("s"), "k-s")
        self.queue.transition(job, S.CANCELLED, actor="owner", reason="first writer")
        with self.assertRaises(StaleJob):
            self.queue.transition(job, S.CANCELLED, actor="owner", reason="stale writer")

    def test_stale_writer_rejected_after_state_returns_to_same_value(self) -> None:
        """ABA: queued -> executing -> queued (retry). Only the version catches the stale read."""
        self.adapter.transient_failures = 1
        stale = self.orch.submit_action(append("aba"), "k-aba")
        [retried] = self.orch.run_until_idle()
        self.assertIs(retried.state, S.QUEUED)
        self.assertIs(stale.state, S.QUEUED)
        with self.assertRaises(StaleJob):
            self.queue.transition(stale, S.CANCELLED, actor="owner", reason="decided on old data")


class RestartRecoveryTests(JobsTestCase):
    def test_queued_jobs_survive_restart(self) -> None:
        for i in range(3):
            self.orch.submit_action(append(f"q{i}"), f"k-q{i}")
        self.restart()
        done = self.orch.run_until_idle()
        self.assertEqual([j.state for j in done], [S.COMPLETED] * 3)
        self.assertEqual(self.effects(), 3)

    def _crash_run(self) -> str:
        with self.assertRaises(SimulatedCrash):
            self.orch.run_once()
        job = self.queue.list_jobs(S.EXECUTING)[0]
        return job.job_id

    def test_crash_after_effect_is_reconciled_without_duplicate(self) -> None:
        self.orch.submit_action(append("c1"), "k-c1")
        self.adapter.crash_after_effect = True
        job_id = self._crash_run()
        self.adapter.crash_after_effect = False
        self.restart()
        self.assertEqual(self.orch.recover(), [], "lease still valid: dead worker not presumed yet")
        self.clock.advance(seconds=31)
        [rec] = self.orch.recover()
        self.assertIs(rec.state, S.COMPLETED)
        self.assertEqual(self.effects(), 1)
        self.assertEqual(self.orch.run_until_idle(), [])
        self.assertEqual(self.queue.execution_status(f"{job_id}:0")[0], "succeeded")  # type: ignore[index]

    def test_crash_before_ledger_start_requeues_and_runs_once(self) -> None:
        self.orch.submit_action(append("c2"), "k-c2")
        with mock.patch.object(self.queue, "record_execution_start", side_effect=SimulatedCrash("boom")):
            self._crash_run()
        self.restart()
        self.clock.advance(seconds=31)
        [rec] = self.orch.recover()
        self.assertIs(rec.state, S.QUEUED)
        self.assertEqual(rec.attempts, 1)
        [done] = self.orch.run_until_idle()
        self.assertIs(done.state, S.COMPLETED)
        self.assertEqual(self.effects(), 1)

    def test_crash_after_approval_consumed_requires_reapproval(self) -> None:
        job = self.orch.submit_action(append_approved("c3"), "k-c3")
        first = self.owner.approve(self.orch.approval_proposal(job.job_id))
        self.orch.attach_approval(job.job_id, first)
        with mock.patch.object(self.queue, "record_execution_start", side_effect=SimulatedCrash("boom")):
            self._crash_run()
        self.restart()
        self.clock.advance(seconds=31)
        [rec] = self.orch.recover()
        self.assertIs(rec.state, S.AWAITING_APPROVAL)
        self.assertIsNone(rec.approval_id)
        # Re-attaching the consumed approval is useless: execution blocks.
        self.orch.attach_approval(job.job_id, first)
        [blocked] = self.orch.run_until_idle()
        self.assertIs(blocked.state, S.BLOCKED)
        self.assertEqual(self.effects(), 0)
        second = self.owner.approve(self.orch.approval_proposal(job.job_id))
        self.orch.attach_approval(job.job_id, second)
        [done] = self.orch.run_until_idle()
        self.assertIs(done.state, S.COMPLETED)
        self.assertEqual(self.effects(), 1)

    def test_unknown_outcome_goes_to_manual_review_and_is_never_retried(self) -> None:
        self.orch.submit_action(append("c4"), "k-c4")
        self.adapter.crash_before_effect = True
        job_id = self._crash_run()
        self.adapter.crash_before_effect = False
        self.restart()
        self.clock.advance(seconds=31)
        [rec] = self.orch.recover()
        self.assertIs(rec.state, S.NEEDS_MANUAL_REVIEW)
        calls = self.adapter.calls
        self.clock.advance(minutes=10)
        self.assertEqual(self.orch.recover(), [])
        self.assertEqual(self.orch.run_until_idle(), [])
        self.assertEqual(self.adapter.calls, calls)
        self.assertEqual(self.queue.get(job_id).state, S.NEEDS_MANUAL_REVIEW)

    def test_crash_during_verification_is_reverified(self) -> None:
        self.orch.submit_action(append("c5"), "k-c5")
        real = self.queue.transition

        def crash_on_complete(job, new_state, **kw):  # type: ignore[no-untyped-def]
            if new_state is S.COMPLETED:
                raise SimulatedCrash("during verify")
            return real(job, new_state, **kw)

        with mock.patch.object(self.queue, "transition", side_effect=crash_on_complete), \
                self.assertRaises(SimulatedCrash):
            self.orch.run_once()
        self.assertEqual(len(self.queue.list_jobs(S.VERIFYING)), 1)
        self.restart()
        self.clock.advance(seconds=31)
        [rec] = self.orch.recover()
        self.assertIs(rec.state, S.COMPLETED)
        self.assertEqual(self.effects(), 1)


class RetryAndVerifyTests(JobsTestCase):
    def test_transient_failures_back_off_and_are_bounded(self) -> None:
        self.adapter.transient_failures = 2
        job = self.orch.submit_action(append("t"), "k-t", max_attempts=3)
        [r1] = self.orch.run_until_idle()
        self.assertIs(r1.state, S.QUEUED)
        self.assertIsNone(self.orch.run_once(), "backoff: not runnable yet")
        self.clock.advance(seconds=2)
        [r2] = self.orch.run_until_idle()
        self.assertIs(r2.state, S.QUEUED)
        self.clock.advance(seconds=3)
        self.assertIsNone(self.orch.run_once(), "second backoff is 4s")
        self.clock.advance(seconds=1)
        [r3] = self.orch.run_until_idle()
        self.assertIs(r3.state, S.COMPLETED)
        self.assertEqual(self.queue.get(job.job_id).attempts, 2)
        self.assertEqual(self.effects(), 1)

    def test_retries_exhausted_fails(self) -> None:
        self.adapter.transient_failures = 99
        job = self.orch.submit_action(append("t2"), "k-t2", max_attempts=2)
        self.orch.run_until_idle()
        self.clock.advance(seconds=10)
        self.orch.run_until_idle()
        self.assertIs(self.queue.get(job.job_id).state, S.FAILED)
        self.assertEqual(self.effects(), 0)

    def test_transient_failure_of_approved_job_asks_owner_again(self) -> None:
        self.adapter_approved.transient_failures = 1
        job = self.orch.submit_action(append_approved("t3"), "k-t3")
        self.orch.attach_approval(job.job_id, self.owner.approve(self.orch.approval_proposal(job.job_id)))
        [r] = self.orch.run_until_idle()
        self.assertIs(r.state, S.AWAITING_APPROVAL)

    def test_failed_postcondition_needs_manual_review(self) -> None:
        self.adapter.break_verify = True
        self.orch.submit_action(append("v"), "k-v")
        [r] = self.orch.run_until_idle()
        self.assertIs(r.state, S.NEEDS_MANUAL_REVIEW)


class ConcurrentWorkerTests(JobsTestCase):
    def test_many_workers_execute_each_job_exactly_once(self) -> None:
        for i in range(20):
            self.orch.submit_action(append(f"p{i}"), f"k-p{i}")
        workers = [self.make_orchestrator(f"w{i}") for i in range(4)]
        barrier = threading.Barrier(4)

        def run(o) -> None:  # type: ignore[no-untyped-def]
            barrier.wait()
            o.run_until_idle()

        threads = [threading.Thread(target=run, args=(w,)) for w in workers]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(self.queue.list_jobs(S.COMPLETED)), 20)
        keys = [x["key"] for x in self.adapter.lines()]
        self.assertEqual(len(keys), 20)
        self.assertEqual(len(set(keys)), 20)
        self.assertTrue(self.state.verify_audit_chain())


class AttachValidationTests(JobsTestCase):
    def test_attach_rejects_job_not_awaiting(self) -> None:
        job = self.orch.submit_action(append("n"), "k-n")
        with self.assertRaises(PolicyDenied):
            self.orch.attach_approval(job.job_id, self.owner.approve(append_approved("n")))


if __name__ == "__main__":
    unittest.main()
