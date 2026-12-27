from __future__ import annotations

import unittest
from dataclasses import replace
from datetime import UTC, datetime, timedelta

from jarvis.policy.broker import ActionProposal, OwnerApprovalChannel, PolicyBroker, PolicyDenied


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 11, 13, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now


class PolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = Clock()
        self.policy = PolicyBroker(clock=self.clock)
        self.owner = OwnerApprovalChannel(self.policy)
        self.proposal = ActionProposal("memory.forget", "doc-1", {"content_hash": "a" * 64})

    def test_valid_approval_is_single_use(self) -> None:
        approval = self.owner.approve(self.proposal)
        self.policy.authorize(self.proposal, approval)
        with self.assertRaises(PolicyDenied):
            self.policy.authorize(self.proposal, approval)

    def test_missing_approval_denied(self) -> None:
        with self.assertRaises(PolicyDenied):
            self.policy.authorize(self.proposal, None)

    def test_expired_approval_denied(self) -> None:
        approval = self.owner.approve(self.proposal, ttl=timedelta(minutes=1))
        self.clock.now += timedelta(minutes=2)
        with self.assertRaises(PolicyDenied):
            self.policy.authorize(self.proposal, approval)

    def test_edited_proposal_invalidates_approval(self) -> None:
        approval = self.owner.approve(self.proposal)
        edited = ActionProposal("memory.forget", "doc-2", self.proposal.params)
        with self.assertRaises(PolicyDenied):
            self.policy.authorize(edited, approval)
        edited_params = ActionProposal("memory.forget", "doc-1", {"content_hash": "b" * 64})
        with self.assertRaises(PolicyDenied):
            self.policy.authorize(edited_params, approval)

    def test_tampered_approval_fields_denied(self) -> None:
        approval = self.owner.approve(self.proposal)
        for field_name, value in [("digest", "0" * 64), ("owner_id", "attacker"),
                                  ("expires_at", self.clock.now + timedelta(days=9)), ("signature", "f" * 64)]:
            with self.subTest(field=field_name), self.assertRaises(PolicyDenied):
                self.policy.authorize(self.proposal, replace(approval, **{field_name: value}))

    def test_approval_from_other_broker_denied(self) -> None:
        other = PolicyBroker(clock=self.clock)
        approval = OwnerApprovalChannel(other).approve(self.proposal)
        with self.assertRaises(PolicyDenied):
            self.policy.authorize(self.proposal, approval)

    def test_unknown_and_disabled_actions_denied_even_with_approval(self) -> None:
        with self.assertRaises(PolicyDenied):
            self.policy.authorize(ActionProposal("shell.exec", "x"), None)
        for action in ["external.publish", "payment.charge", "device.actuate", "network.expose_port"]:
            with self.subTest(action=action), self.assertRaises(PolicyDenied):
                self.owner.approve(ActionProposal(action, "x"))

    def test_read_actions_need_no_approval(self) -> None:
        self.policy.authorize(ActionProposal("memory.search", "approved"), None)


if __name__ == "__main__":
    unittest.main()
