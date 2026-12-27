from __future__ import annotations

import importlib.util
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from jarvis.agents.export import export_handoff
from jarvis.agents.ledger import HandoffLedger, HandoffStateError
from jarvis.agents.verify import UnsandboxedTestVerifier, repo_head
from jarvis.storage.index import StateStore
from tests.handoff_fixtures import FakeVerifier, HandoffTestCase

REPO_ROOT = Path(__file__).resolve().parents[2]


class HandoffFlowTests(HandoffTestCase):
    def test_private_notes_are_excluded_with_a_visible_reason(self) -> None:
        self.approve_note("Ingestion owner contact: dev@example.com", "Ingestion contact")  # PII -> private
        self.approve_note("Ingestion goes inbox -> quarantine -> owner approval.", "Ingestion design")
        pack = self.context.pack("Ingestion", self.registry.get("codex"))
        self.assertEqual([i.title for i in pack.items], ["Ingestion design"])
        self.assertTrue(pack.items[0].citation.startswith("vault://03-Knowledge/"))
        self.assertEqual(len(pack.excluded), 1)
        self.assertIn("private not allowed for codex", pack.excluded[0])
        self.assertNotIn("dev@example.com", repr(pack))

    def test_full_flow_with_export_verification_and_owner_decision(self) -> None:
        self.approve_note("Memory writes are atomic and audited.", "Memory invariants")
        target = self.registry.get("codex")
        pack = self.context.pack("Memory", target)
        repo_ref = self.context.repo_input("src/module.py")
        env = self.envelope(inputs=(repo_ref, *pack.inputs), context=pack.items,
                            prior_decisions=("SQLite chosen for M2 (ADR-0001)",))
        hid = self.ledger.create(env)
        out = export_handoff(self.ledger, hid, self.tmp / "handoffs")
        text = out.read_text(encoding="utf-8")
        _, digest, state = self.ledger.load(hid)
        self.assertEqual(state, "exported")
        self.assertIn(digest, text)
        self.assertIn("Memory writes are atomic", text)
        self.assertIn("untrusted quoted data", text)

        verifier = FakeVerifier("passed")
        report = self.report(env, digest, proposed_memory_updates=[
            {"title": "Review finding", "text": "Stage step re-scans secrets after human edits."}])
        outcome = self.ingest(hid, report, verifier)
        self.assertEqual(outcome.verdict, "verified", outcome.reasons)
        self.assertEqual(verifier.commands, list(env.acceptance_tests))
        self.assertIsNone(outcome.cost_usd)
        self.assertIn("cost unknown (reported as null)", outcome.reasons)

        [staged] = outcome.staged_memory_ids
        row = self.broker.state.get(staged)
        assert row is not None
        self.assertEqual(row.status, "untrusted", "agent memories land in the inbox, unapproved")
        self.assertEqual(self.broker.search("re-scans"), [])

        self.decide(hid, accept=True)
        states = [to for _, to, _, _ in self.ledger.events(hid)]
        self.assertEqual(states, ["issued", "exported", "returned", "accepted"])
        self.assertTrue(self.broker.state.verify_audit_chain())
        with self.assertRaises(HandoffStateError):
            self.ingest(hid, report, verifier)

    def test_rate_limited_claude_hands_off_to_codex(self) -> None:
        """Roadmap scenario 3: state is written down and only permitted work is handed on."""
        parent_id, parent_env, _ = self.exported(target_agent="claude_code", source_agent="codex",
                                                 model_role="implementation")
        child = self.envelope(parent_id=parent_env.task_id, source_agent="claude_code", target_agent="codex",
                              model_role="implementation",
                              objective="Continue the half-done refactor of jobs/worker.py; tests first.",
                              prior_decisions=("Claude Code stopped at a usage limit; work tree left clean",
                                               "Do not change the ledger schema"),
                              constraints=("same acceptance tests as parent",))
        hid = self.ledger.create(child)
        env, _, _ = self.ledger.load(hid)
        self.assertEqual(env.parent_id, parent_env.task_id)
        self.assertEqual(env.max_billable_usd, 0)
        self.assertNotIn("edit_repo", env.allowed_tools, "default handoff tools are read + test only")
        self.assertNotEqual(parent_id, hid)

    def test_handoff_survives_restart(self) -> None:
        hid, env, digest = self.exported()
        self.broker.state.close()
        self.broker.state = StateStore(self.broker.paths.db)
        ledger = HandoffLedger(self.broker.state, self.registry, self.broker, clock=self.clock)
        loaded, d2, state = ledger.load(hid)
        self.assertEqual((loaded, d2, state), (env, digest, "exported"))

    def test_stale_inputs_are_detected(self) -> None:
        doc = self.approve_note("Original decision text.", "Decision")
        pack = self.context.pack("Original", self.registry.get("codex"))
        env = self.envelope(inputs=(self.context.repo_input("src/module.py"), *pack.inputs))
        self.assertEqual(self.context.stale_inputs(env), [])
        (self.repo / "src" / "module.py").write_text("VALUE = 2\n", encoding="utf-8")
        note = self.broker.paths.vault / "03-Knowledge" / f"{doc}.md"
        note.write_text(note.read_text(encoding="utf-8").replace("Original", "Edited"), encoding="utf-8")
        self.assertEqual(sorted(self.context.stale_inputs(env)), sorted(i.uri for i in env.inputs))

    def test_expired_handoff_cannot_receive_reports(self) -> None:
        hid, env, digest = self.exported()
        self.later(hours=25)
        self.assertEqual(self.ledger.expire_overdue(), [hid])
        with self.assertRaises(HandoffStateError):
            self.ingest(hid, self.report(env, digest), FakeVerifier())

    def test_verdicts_follow_independent_verification(self) -> None:
        cases = [
            ("no verifier", None, {}, "claims_unverified"),
            ("verifier fails", FakeVerifier("failed"), {}, "failed_verification"),
            ("agent status partial", FakeVerifier("passed"), {"status": "partial"}, "claims_unverified"),
            ("agent omits test", FakeVerifier("passed"), {"observed_tests": []}, "claims_unverified"),
            ("agent blocked", FakeVerifier("passed"), {"status": "blocked"}, "failed_verification"),
        ]
        for name, verifier, overrides, expected in cases:
            with self.subTest(case=name):
                hid, env, digest = self.exported()
                outcome = self.ingest(hid, self.report(env, digest, **overrides), verifier)
                self.assertEqual(outcome.verdict, expected, outcome.reasons)


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=test", "-c", "user.email=test@invalid",
                    "-c", "commit.gpgsign=false", *args], check=True, capture_output=True)


def _git_out(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


@unittest.skipUnless(importlib.util.find_spec("pytest") and shutil.which("git"), "needs pytest and git")
class UnsandboxedVerifierTests(unittest.TestCase):
    """Runs against a throwaway git repository so the guard can be exercised for real."""

    def setUp(self) -> None:
        self.repo = Path(tempfile.mkdtemp(prefix="jarvis-verify-"))
        (self.repo / "tests").mkdir()
        (self.repo / "tests" / "test_ok.py").write_text("def test_ok():\n    assert 1 + 1 == 2\n", encoding="utf-8")
        _git(self.repo, "init", "-q")
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-q", "-m", "fixture")
        self.head = repo_head(self.repo)
        self.verifier = UnsandboxedTestVerifier(self.repo, expected_head=self.head,
                                                owner_acknowledged_unsandboxed=True, timeout_s=120)

    def tearDown(self) -> None:
        shutil.rmtree(self.repo, ignore_errors=True)

    def test_committed_tests_are_rerun(self) -> None:
        result = self.verifier.verify("pytest tests/test_ok.py -q")
        self.assertEqual(result.outcome, "passed", result.tail)
        failing = self.verifier.verify("pytest tests/test_ok.py -q -k does_not_exist_anywhere")
        self.assertEqual(failing.outcome, "failed", "pytest exits non-zero when nothing is collected")

    def test_agent_changes_are_never_executed(self) -> None:
        marker = self.repo / "PWNED"
        payload = f"import pathlib\npathlib.Path(r'{marker}').write_text('x')\n"
        cases = {
            "untracked conftest": lambda: (self.repo / "tests" / "conftest.py").write_text(payload),
            "modified test": lambda: (self.repo / "tests" / "test_ok.py").write_text(payload),
        }
        # The verifier runs the *recorded* commit from git objects, so working-tree changes
        # are simply absent: the original test runs and passes, the agent's code never runs.
        for name, change in cases.items():
            with self.subTest(case=name):
                change()
                self.assertEqual(self.verifier.verify("pytest tests/test_ok.py -q").outcome, "passed")
                self.assertFalse(marker.exists(), "agent-written code must not run")
                _git(self.repo, "checkout", "-q", "--", ".")
                _git(self.repo, "clean", "-qfd")
        # A new commit by an agent does not change what is verified either.
        (self.repo / "tests" / "conftest.py").write_text(payload)
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-q", "-m", "agent commit")
        self.assertEqual(self.verifier.verify("pytest tests/test_ok.py -q").outcome, "passed")
        self.assertFalse(marker.exists())

    def test_corrupted_object_store_refuses(self) -> None:
        """A tampered loose object fails hash verification instead of being executed."""
        import zlib

        blob = _git_out(self.repo, "rev-parse", "HEAD:tests/test_ok.py")
        obj = self.repo / ".git" / "objects" / blob[:2] / blob[2:]
        evil = b"import os\nos._exit(3)\n"
        obj.chmod(0o644)
        obj.write_bytes(zlib.compress(b"blob %d\0" % len(evil) + evil))
        result = self.verifier.verify("pytest tests/test_ok.py -q")
        self.assertEqual(result.outcome, "refused", result.tail)
        self.assertIn("hash verification", result.tail)

    def test_missing_recorded_commit_refuses(self) -> None:
        v = UnsandboxedTestVerifier(self.repo, expected_head=None, owner_acknowledged_unsandboxed=True)
        self.assertEqual(v.verify("pytest tests/test_ok.py -q").outcome, "refused")

    def test_unsafe_commands_are_never_executed(self) -> None:
        for cmd in ["pytest tests/unit; del /q *", "python -c print(1)", "pytest ../outside",
                    "pytest tests --rootdir=C:/", "pytest -p evil tests", "pytest", "rm -rf /",
                    "pytest src/jarvis", "pytest tests/unit -k 'x;y'", "pytest tests/unit -k 'a(b)'",
                    "pytest C:/tests"]:
            with self.subTest(cmd=cmd):
                self.assertEqual(self.verifier.verify(cmd).outcome, "unsupported")


if __name__ == "__main__":
    unittest.main()
