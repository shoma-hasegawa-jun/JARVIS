"""Ledger policy for verifier isolation levels (ADR-0002 option B)."""

from __future__ import annotations

import unittest

from jarvis.agents.verify import VerificationResult
from tests.handoff_fixtures import FakeVerifier, HandoffTestCase

EDIT_TOOLS = ("read_repo", "edit_repo", "run_tests")


class ContainerVerifier(FakeVerifier):
    isolation = "container"


class UnsandboxedVerifier(FakeVerifier):
    isolation = "none"


class IsolationPolicyTests(HandoffTestCase):
    def test_container_verification_runs_for_edit_handoffs(self) -> None:
        verifier = ContainerVerifier("passed")
        hid, env, digest = self.exported(allowed_tools=EDIT_TOOLS)
        outcome = self.ingest(hid, self.report(env, digest), verifier)
        self.assertEqual(verifier.commands, list(env.acceptance_tests))
        self.assertEqual(outcome.verdict, "verified", outcome.reasons)

    def test_unsandboxed_verification_still_refused_for_edit_handoffs(self) -> None:
        verifier = UnsandboxedVerifier("passed")
        hid, env, digest = self.exported(allowed_tools=EDIT_TOOLS)
        outcome = self.ingest(hid, self.report(env, digest), verifier)
        self.assertEqual(verifier.commands, [])
        self.assertNotEqual(outcome.verdict, "verified")

    def test_container_failure_is_failed_verification(self) -> None:
        hid, env, digest = self.exported(allowed_tools=EDIT_TOOLS)
        outcome = self.ingest(hid, self.report(env, digest), ContainerVerifier("failed"))
        self.assertEqual(outcome.verdict, "failed_verification")

    def test_unknown_cleanup_is_never_verified_and_is_reported(self) -> None:
        class LeakyContainer(ContainerVerifier):
            def verify(self, command: str) -> VerificationResult:
                self.commands.append(command)
                return VerificationResult(command, "passed", 0, "CLEANUP UNKNOWN: container x", "unknown")

        hid, env, digest = self.exported(allowed_tools=EDIT_TOOLS)
        outcome = self.ingest(hid, self.report(env, digest), LeakyContainer("passed"))
        self.assertNotEqual(outcome.verdict, "verified")
        self.assertTrue(any("cleanup unknown" in r for r in outcome.reasons), outcome.reasons)

    def test_container_refusal_is_not_verified(self) -> None:
        hid, env, digest = self.exported(allowed_tools=EDIT_TOOLS)
        outcome = self.ingest(hid, self.report(env, digest), ContainerVerifier("refused"))
        self.assertEqual(outcome.verdict, "claims_unverified")


if __name__ == "__main__":
    unittest.main()
