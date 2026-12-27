"""Regression tests for the Codex re-review of commit 79be47b (handoff fcc6f1c3)."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from jarvis.agents.envelope import ContractError, parse_report
from jarvis.agents.failover import FailoverPlanner
from jarvis.agents.ledger import HandoffLedger
from jarvis.agents.verify import UnsandboxedTestVerifier, repo_head
from jarvis.policy.broker import PolicyDenied
from jarvis.providers.health import OwnerNotifications, ProviderHealth
from tests.handoff_fixtures import FakeVerifier, HandoffTestCase


class P1TransitionBypassTests(HandoffTestCase):
    """[P1] transition() must not reach accepted/rejected without an owner approval."""

    def _returned(self) -> str:
        hid, env, digest = self.exported()
        self.ingest(hid, self.report(env, digest), FakeVerifier())
        return hid

    def test_direct_transition_to_final_states_is_denied(self) -> None:
        for state in ("accepted", "rejected"):
            with self.subTest(state=state):
                hid = self._returned()
                with self.assertRaises(PolicyDenied):
                    self.ledger.transition(hid, state, "owner", "bypass attempt")
                self.assertEqual(self.ledger.load(hid)[2], "returned")

    def test_ledger_without_policy_cannot_finalize_via_transition(self) -> None:
        hid = self._returned()
        bare = HandoffLedger(self.broker.state, self.registry, self.broker, clock=self.clock)
        with self.assertRaises(PolicyDenied):
            bare.transition(hid, "accepted", "owner", "bypass attempt")
        self.assertEqual(self.ledger.load(hid)[2], "returned")

    def test_approval_for_other_outcome_is_rejected_at_transition(self) -> None:
        hid = self._returned()
        reject = self.owner.approve(self.ledger.decision_proposal(hid, accept=False))
        with self.assertRaises(PolicyDenied):
            self.ledger.transition(hid, "accepted", "owner", "mismatched approval", approval=reject)

    def test_owner_decide_still_works(self) -> None:
        hid = self._returned()
        self.decide(hid, accept=True)
        self.assertEqual(self.ledger.load(hid)[2], "accepted")
        decide_events = [e for e in self.broker.state.audit_events()
                         if e["target"] == hid and e["action"] == "handoff.transition"
                         and json.loads(e["details"]).get("to") == "accepted"]
        self.assertEqual(len(decide_events), 1)
        self.assertIn("approval_id", json.loads(decide_events[0]["details"]))


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=test", "-c", "user.email=test@invalid",
                           "-c", "commit.gpgsign=false", *args], check=True, capture_output=True, text=True).stdout


@unittest.skipUnless(importlib.util.find_spec("pytest") and shutil.which("git"), "needs pytest and git")
class P1VerifierSnapshotTests(unittest.TestCase):
    """[P1] git status can be fooled; tests must run from the recorded commit's objects."""

    def setUp(self) -> None:
        self.repo = Path(tempfile.mkdtemp(prefix="jarvis-snap-"))
        (self.repo / "tests").mkdir()
        self.test_file = self.repo / "tests" / "test_ok.py"
        self.test_file.write_text("def test_ok():\n    assert True\n", encoding="utf-8")
        _git(self.repo, "init", "-q")
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-q", "-m", "fixture")
        self.head = repo_head(self.repo)
        self.marker = self.repo.parent / f"{self.repo.name}-PWNED"
        self.evil = f"import pathlib\npathlib.Path(r'{self.marker}').write_text('x')\ndef test_ok():\n    assert True\n"
        self.verifier = UnsandboxedTestVerifier(self.repo, expected_head=self.head,
                                                owner_acknowledged_unsandboxed=True, timeout_s=120)

    def tearDown(self) -> None:
        shutil.rmtree(self.repo, ignore_errors=True)
        self.marker.unlink(missing_ok=True)

    def _run_and_assert_not_executed(self) -> None:
        result = self.verifier.verify("pytest tests/test_ok.py -q")
        self.assertFalse(self.marker.exists(), f"modified code ran (outcome={result.outcome})")
        self.assertIn(result.outcome, {"passed", "refused"}, result.tail)

    def test_assume_unchanged_modification_is_not_executed(self) -> None:
        _git(self.repo, "update-index", "--assume-unchanged", "tests/test_ok.py")
        self.test_file.write_text(self.evil, encoding="utf-8")
        self.assertEqual(_git(self.repo, "status", "--porcelain"), "", "precondition: git reports clean")
        self._run_and_assert_not_executed()

    def test_skip_worktree_modification_is_not_executed(self) -> None:
        _git(self.repo, "update-index", "--skip-worktree", "tests/test_ok.py")
        self.test_file.write_text(self.evil, encoding="utf-8")
        self._run_and_assert_not_executed()

    def test_replace_object_is_ignored(self) -> None:
        evil_path = self.repo.parent / f"{self.repo.name}-evil.py"
        evil_path.write_text(self.evil, encoding="utf-8")
        try:
            evil_blob = _git(self.repo, "hash-object", "-w", str(evil_path)).strip()
            orig_blob = _git(self.repo, "rev-parse", "HEAD:tests/test_ok.py").strip()
            _git(self.repo, "replace", orig_blob, evil_blob)
            result = self.verifier.verify("pytest tests/test_ok.py -q")
            self.assertFalse(self.marker.exists(), "replacement object must not run")
            self.assertEqual(result.outcome, "passed", "the recorded commit itself must still run")
        finally:
            evil_path.unlink(missing_ok=True)

    def test_untracked_conftest_in_worktree_is_not_executed(self) -> None:
        (self.repo / "tests" / "conftest.py").write_text(
            f"import pathlib\npathlib.Path(r'{self.marker}').write_text('x')\n", encoding="utf-8")
        self._run_and_assert_not_executed()

    def test_recorded_commit_still_runs(self) -> None:
        self.assertEqual(self.verifier.verify("pytest tests/test_ok.py -q").outcome, "passed")


class P2FailoverRepoHeadTests(HandoffTestCase):
    """[P2] a rerouted handoff must keep the parent's recorded commit."""

    def test_successor_inherits_repo_head(self) -> None:
        env = self.envelope(target_agent="claude_code")
        hid = self.ledger.create(env, repo_head="a" * 40)
        self.ledger.transition(hid, "exported", "owner", "test export")
        planner = FailoverPlanner(self.ledger, ProviderHealth(self.broker.state, clock=self.clock),
                                  OwnerNotifications(self.broker.state, clock=self.clock))
        res = planner.on_failure(hid, "rate_limit")
        self.assertEqual(res.action, "rerouted")
        self.assertEqual(self.ledger.repo_head(res.new_handoff_id or ""), "a" * 40)


class P2HugeNumberTests(HandoffTestCase):
    """[P2] valid-but-huge JSON numbers must be a contract error, not a crash."""

    def test_huge_numbers_are_contract_errors(self) -> None:
        _hid, env, digest = self.exported()
        base = self.report(env, digest)
        for token in ["1" + "0" * 400, "9" * 5000, "-" + "1" + "0" * 400, "1e308", "100000000000"]:
            with self.subTest(digits=len(token)), self.assertRaises(ContractError):
                parse_report(base.replace('"usd": null', f'"usd": {token}'))

    def test_huge_exit_code_is_contract_error(self) -> None:
        _hid, env, digest = self.exported()
        text = self.report(env, digest)
        text = text.replace('"exit_code": 0', '"exit_code": ' + "9" * 5000, 1)
        with self.assertRaises(ContractError):
            parse_report(text)

    def test_out_of_range_exit_code_is_contract_error(self) -> None:
        _hid, env, digest = self.exported()
        for value in [2**40, -(2**40)]:
            text = self.report(env, digest).replace('"exit_code": 0', f'"exit_code": {value}', 1)
            with self.subTest(value=value), self.assertRaises(ContractError):
                parse_report(text)

    def test_huge_number_report_is_rejected_end_to_end(self) -> None:
        hid, env, digest = self.exported()
        text = self.report(env, digest).replace('"usd": null', '"usd": 1' + "0" * 400)
        outcome = self.ingest(hid, text, FakeVerifier())
        self.assertEqual(outcome.verdict, "rejected")

    def test_reasonable_costs_still_accepted(self) -> None:
        _hid, env, digest = self.exported()
        for token in ["0", "0.0", "12.5", "3"]:
            with self.subTest(token=token):
                report = parse_report(self.report(env, digest).replace('"usd": null', f'"usd": {token}'))
                self.assertEqual(report.cost_usd, float(token))


if __name__ == "__main__":
    unittest.main()
