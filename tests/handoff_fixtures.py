"""Fixtures for M3 handoff tests."""

from __future__ import annotations

import copy
import json
import shutil
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from jarvis.agents.context import ContextBuilder
from jarvis.agents.envelope import HandoffEnvelope, build_envelope
from jarvis.agents.export import report_template
from jarvis.agents.ledger import HandoffLedger
from jarvis.agents.registry import AgentRegistry
from jarvis.agents.verify import VerificationResult
from jarvis.memory.broker import JarvisPaths, MemoryBroker
from jarvis.policy.broker import OwnerApprovalChannel, PolicyBroker


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 11, 13, 9, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now


class FakeVerifier:
    """Records commands; returns a configured outcome without running anything."""

    def __init__(self, outcome: str = "passed") -> None:
        self.outcome = outcome
        self.commands: list[str] = []

    def verify(self, command: str) -> VerificationResult:
        self.commands.append(command)
        return VerificationResult(command, self.outcome, 0 if self.outcome == "passed" else 1)


class HandoffTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis-handoff-"))
        self.repo = self.tmp / "repo"
        (self.repo / "src").mkdir(parents=True)
        (self.repo / "src" / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
        self.clock = Clock()
        self.policy = PolicyBroker()
        self.owner = OwnerApprovalChannel(self.policy)
        self.broker = MemoryBroker(JarvisPaths(self.tmp / "jarvis"), self.policy)
        self.registry = AgentRegistry()
        self.ledger = HandoffLedger(self.broker.state, self.registry, self.broker, clock=self.clock,
                                    policy=self.policy)
        self.context = ContextBuilder(self.broker, self.repo)

    def tearDown(self) -> None:
        self.broker.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def approve_note(self, text: str, title: str, sensitivity: str = "internal") -> str:
        doc = self.broker.capture(text, title, sensitivity=sensitivity)
        packet = self.broker.stage(doc)
        self.broker.promote(packet, self.owner.approve(packet.proposal()))
        return doc

    def envelope(self, **kw: Any) -> HandoffEnvelope:
        defaults: dict[str, Any] = {
            "source_agent": "claude_code", "target_agent": "codex", "model_role": "code_review",
            "objective": "Review the ingestion path and run its tests.", "now": self.clock(),
            "acceptance_tests": ("pytest tests/unit -q",),
        }
        defaults.update(kw)
        return build_envelope(**defaults)

    def exported(self, **kw: Any) -> tuple[str, HandoffEnvelope, str]:
        env = self.envelope(**kw)
        hid = self.ledger.create(env)
        self.ledger.transition(hid, "exported", "owner", "test export")
        _, digest, _ = self.ledger.load(hid)
        return hid, env, digest

    def report(self, env: HandoffEnvelope, digest: str, **overrides: Any) -> str:
        r: dict[str, Any] = copy.deepcopy(report_template(env, digest))
        r.update({"provider": "openai", "status": "completed", "summary_ja": "完了しました。",
                  "observed_tests": [{"command": t, "exit_code": 0, "summary": "ok"} for t in env.acceptance_tests],
                  "cost_or_quota": {"usd": None, "quota": "unknown"}})
        r.update(overrides)
        return json.dumps(r, ensure_ascii=False)

    def ingest(self, handoff_id: str, report_text: str, verifier: Any = None) -> Any:
        """ingest_report with the real stale-input check wired in (as the CLI does)."""
        return self.ledger.ingest_report(handoff_id, report_text, verifier, input_checker=self.context.stale_inputs)

    def decide(self, handoff_id: str, accept: bool) -> None:
        approval = self.owner.approve(self.ledger.decision_proposal(handoff_id, accept))
        self.ledger.owner_decide(handoff_id, accept, approval)

    def later(self, **kw: float) -> None:
        self.clock.now += timedelta(**kw)
