"""Regression tests for the Codex review of commit 809624c (5 findings)."""

from __future__ import annotations

import json
import shutil
import subprocess
import unittest
from pathlib import Path

from jarvis.agents.envelope import ContractError, parse_report
from jarvis.agents.ledger import HandoffLedger
from jarvis.agents.verify import UnsandboxedTestVerifier, VerificationResult
from jarvis.policy.broker import ActionProposal, PolicyDenied
from jarvis.security.paths import PathPolicyError
from tests.handoff_fixtures import FakeVerifier, HandoffTestCase

REPO_ROOT = Path(__file__).resolve().parents[2]


class P1OwnerDecisionTests(HandoffTestCase):
    """[P1-1] owner_decide() must not be callable without an owner approval."""

    def _returned(self) -> str:
        hid, env, digest = self.exported()
        self.ledger.ingest_report(hid, self.report(env, digest), FakeVerifier(), input_checker=lambda e: [])
        return hid

    def test_decision_without_approval_is_denied_and_state_unchanged(self) -> None:
        hid = self._returned()
        with self.assertRaises(PolicyDenied):
            self.ledger.owner_decide(hid, accept=True, approval=None)
        self.assertEqual(self.ledger.load(hid)[2], "returned")
        self.assertFalse({"accepted", "rejected"} & {to for _, to, _, _ in self.ledger.events(hid)})

    def test_approval_is_bound_to_handoff_decision_and_report(self) -> None:
        hid = self._returned()
        other = self._returned()
        accept_other = self.owner.approve(self.ledger.decision_proposal(other, accept=True))
        with self.assertRaises(PolicyDenied):
            self.ledger.owner_decide(hid, accept=True, approval=accept_other)
        reject_hid = self.owner.approve(self.ledger.decision_proposal(hid, accept=False))
        with self.assertRaises(PolicyDenied):
            self.ledger.owner_decide(hid, accept=True, approval=reject_hid)
        good = self.owner.approve(self.ledger.decision_proposal(hid, accept=True))
        self.ledger.owner_decide(hid, accept=True, approval=good)
        self.assertEqual(self.ledger.load(hid)[2], "accepted")

    def test_ledger_without_policy_fails_closed(self) -> None:
        hid = self._returned()
        bare = HandoffLedger(self.broker.state, self.registry, self.broker, clock=self.clock)
        with self.assertRaises(PolicyDenied):
            bare.owner_decide(hid, accept=True, approval=None)

    def test_decision_rule_requires_approval(self) -> None:
        self.assertTrue(self.policy.requires_approval(ActionProposal("handoff.decide", "x", {})))


class P1VerifierIsolationTests(HandoffTestCase):
    """[P1-2] tests must not run agent-modified code outside a sandbox."""

    def test_unsandboxed_verifier_requires_explicit_owner_acknowledgement(self) -> None:
        with self.assertRaises(PermissionError):
            UnsandboxedTestVerifier(REPO_ROOT, expected_head="0" * 40, owner_acknowledged_unsandboxed=False)

    def test_edit_handoffs_are_never_verified_unsandboxed(self) -> None:
        class Unsandboxed(FakeVerifier):
            isolation = "none"

        verifier = Unsandboxed("passed")
        hid, env, digest = self.exported(allowed_tools=("read_repo", "edit_repo", "run_tests"))
        outcome = self.ledger.ingest_report(hid, self.report(env, digest), verifier, input_checker=lambda e: [])
        self.assertEqual(verifier.commands, [], "nothing executed")
        self.assertNotEqual(outcome.verdict, "verified")
        self.assertTrue(any("sandbox" in r for r in outcome.reasons))

    @unittest.skipUnless(shutil.which("git") and (REPO_ROOT / ".git").exists(),
                         "needs a git checkout (the verifier container snapshot has no git)")
    def test_repo_changed_since_handoff_refuses_to_run(self) -> None:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
        v = UnsandboxedTestVerifier(REPO_ROOT, expected_head="f" * 40, owner_acknowledged_unsandboxed=True)
        result = v.verify("pytest tests/unit/test_mocks.py -q")
        self.assertEqual(result.outcome, "refused")
        self.assertNotEqual(head, "f" * 40)


class P1CaseInsensitiveDenylistTests(HandoffTestCase):
    """[P1-3] Windows paths are case-insensitive; the denylist must be too."""

    def test_uppercase_variants_of_denied_paths_are_refused(self) -> None:
        for rel in ["VAR/private.md", "Var/private.md", ".GIT/config", ".Venv/x.py", "STATE/policy.key",
                    "Backups/b.md", "EXPORTS/e.md", ".ENV", "x.KEY", "data.DB"]:
            p = self.repo / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("private", encoding="utf-8")
        for rel in ["VAR/private.md", "Var/private.md", ".GIT/config", ".Venv/x.py", "STATE/policy.key",
                    "Backups/b.md", "EXPORTS/e.md", ".ENV", "x.KEY", "data.DB", "var/PRIVATE.md"]:
            with self.subTest(rel=rel), self.assertRaises((PathPolicyError, FileNotFoundError)):
                self.context.repo_input(rel)


class P2StaleInputTests(HandoffTestCase):
    """[P2-4] changed inputs must prevent a 'verified' verdict."""

    def test_stale_inputs_block_verified(self) -> None:
        ref = self.context.repo_input("src/module.py")
        hid, env, digest = self.exported(inputs=(ref,))
        (self.repo / "src" / "module.py").write_text("VALUE = 2\n", encoding="utf-8")
        outcome = self.ledger.ingest_report(hid, self.report(env, digest), FakeVerifier("passed"),
                                            input_checker=self.context.stale_inputs)
        self.assertEqual(outcome.verdict, "stale_inputs")
        self.assertTrue(any("repo://src/module.py" in r for r in outcome.reasons))

    def test_input_checker_is_mandatory(self) -> None:
        hid, env, digest = self.exported()
        with self.assertRaises(TypeError):
            self.ledger.ingest_report(hid, self.report(env, digest), FakeVerifier())  # type: ignore[call-arg]


class P2NonFiniteCostTests(HandoffTestCase):
    """[P2-5] NaN / Infinity must not pass the budget check."""

    def test_non_finite_numbers_rejected(self) -> None:
        _hid, env, digest = self.exported()
        base = json.loads(self.report(env, digest))
        for token in ["NaN", "Infinity", "-Infinity", "1e999"]:
            text = json.dumps(base).replace('"usd": null', f'"usd": {token}')
            with self.subTest(token=token), self.assertRaises(ContractError):
                parse_report(text)

    def test_nan_report_is_rejected_end_to_end(self) -> None:
        hid, env, digest = self.exported()
        text = self.report(env, digest).replace('"usd": null', '"usd": NaN')
        outcome = self.ledger.ingest_report(hid, text, FakeVerifier("passed"), input_checker=lambda e: [])
        self.assertEqual(outcome.verdict, "rejected")


class VerifierProtocolTests(unittest.TestCase):
    def test_result_type_unchanged(self) -> None:
        self.assertEqual(VerificationResult("c", "refused", None).outcome, "refused")


if __name__ == "__main__":
    unittest.main()
