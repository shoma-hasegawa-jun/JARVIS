from __future__ import annotations

import sys
import threading
import unittest
from datetime import timedelta

from jarvis.policy.broker import ActionProposal, PolicyDenied
from jarvis.policy.store import DpapiKeyFile, KeyUnavailable
from tests.jobs_fixtures import JobsTestCase

P = ActionProposal("local.append_approved", "log", {"line": "hello"})


class ApprovalPersistenceTests(JobsTestCase):
    def test_approval_survives_restart_and_is_single_use(self) -> None:
        approval = self.owner.approve(P)
        self.restart()
        loaded = self.policy.load_approval(approval.approval_id)
        self.assertEqual(loaded, approval)
        self.policy.authorize(P, loaded)
        self.restart()
        with self.assertRaises(PolicyDenied):
            self.policy.authorize(P, self.policy.load_approval(approval.approval_id))

    def test_used_before_restart_cannot_be_replayed_with_old_object(self) -> None:
        approval = self.owner.approve(P)
        self.policy.authorize(P, approval)
        self.restart()
        with self.assertRaises(PolicyDenied):
            self.policy.authorize(P, approval)

    def test_revoked_and_expired_denied_after_restart(self) -> None:
        revoked = self.owner.approve(P)
        self.assertTrue(self.owner.revoke(revoked.approval_id))
        short = self.owner.approve(P, ttl=timedelta(minutes=1))
        self.restart()
        self.clock.advance(minutes=2)
        for approval in (revoked, short):
            with self.subTest(approval=approval.approval_id), self.assertRaises(PolicyDenied):
                self.policy.authorize(P, approval)

    def test_concurrent_consumption_has_exactly_one_winner(self) -> None:
        approval = self.owner.approve(P)
        barrier = threading.Barrier(8)
        wins: list[bool] = []

        def worker() -> None:
            barrier.wait()
            try:
                self.policy.authorize(P, approval)
                wins.append(True)
            except PolicyDenied:
                wins.append(False)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(wins.count(True), 1)

    def test_approval_issue_and_use_are_audited(self) -> None:
        approval = self.owner.approve(P)
        self.policy.authorize(P, approval)
        actions = [e["action"] for e in self.state.audit_events() if e["target"] == approval.approval_id]
        self.assertEqual(actions, ["approval.issue", "approval.consume"])
        self.assertTrue(self.state.verify_audit_chain())

    def test_actions_without_approval_rule_cannot_be_approved(self) -> None:
        with self.assertRaises(PolicyDenied):
            self.owner.approve(ActionProposal("local.append", "log", {}))


@unittest.skipUnless(sys.platform == "win32", "DPAPI is Windows-only")
class DpapiKeyTests(JobsTestCase):
    def test_key_is_stable_across_instances_and_not_stored_in_plaintext(self) -> None:
        k1 = DpapiKeyFile(self.key_path).get_key()
        k2 = DpapiKeyFile(self.key_path).get_key()
        self.assertEqual(k1, k2)
        self.assertEqual(len(k1), 32)
        self.assertNotIn(k1, self.key_path.read_bytes())
        self.assertNotIn(k1, self.state.db_path.read_bytes())

    def test_corrupt_key_file_fails_closed(self) -> None:
        self.owner.approve(P)  # ensure the key file exists
        self.key_path.write_bytes(b"garbage")
        with self.assertRaises(KeyUnavailable):
            DpapiKeyFile(self.key_path).get_key()

    def test_replaced_key_invalidates_outstanding_approvals(self) -> None:
        approval = self.owner.approve(P)
        self.state.close()
        self.key_path.unlink()
        self._open()
        with self.assertRaises(PolicyDenied):
            self.policy.authorize(P, self.policy.load_approval(approval.approval_id))


if __name__ == "__main__":
    unittest.main()
