"""Fixtures for M2 job tests: a controllable clock, fake adapters, restartable env."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import threading
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from jarvis.jobs.sqlite_queue import SqliteJobQueue
from jarvis.jobs.worker import Orchestrator, TransientError, WorkerConfig
from jarvis.policy.broker import DEFAULT_RULES, ActionRule, OwnerApprovalChannel, PolicyBroker, RiskTier
from jarvis.policy.store import DpapiKeyFile, EphemeralKey, KeyProvider, SqliteApprovalStore
from jarvis.storage.index import StateStore

TEST_RULES: dict[str, ActionRule] = {
    **DEFAULT_RULES,
    "local.append": ActionRule(RiskTier.R1_LOCAL_REVERSIBLE, requires_approval=False),
    "local.append_approved": ActionRule(RiskTier.R1_LOCAL_REVERSIBLE, requires_approval=True),
}


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 11, 13, 9, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kw: float) -> None:
        self.now += timedelta(**kw)


class SimulatedCrash(BaseException):
    """Escapes every `except Exception`, like a killed process."""


class AppendAdapter:
    """Appends one JSON line per effect to a file; the file is the 'external system'."""

    def __init__(self, path: Path, action: str = "local.append") -> None:
        self.path = path
        self.action = action
        self.crash_after_effect = False
        self.crash_before_effect = False
        self.transient_failures = 0
        self.break_verify = False
        self.calls = 0
        # The fake "external system" is one file shared by threads; serialize access to it.
        self._io = threading.RLock()

    def lines(self) -> list[dict[str, Any]]:
        with self._io:
            if not self.path.exists():
                return []
            return [json.loads(ln) for ln in self.path.read_text(encoding="utf-8").splitlines() if ln]

    def execute(self, target: str, params: dict[str, Any], idempotency_key: str) -> dict[str, Any]:
        self.calls += 1
        if self.crash_before_effect:
            raise SimulatedCrash("before effect")
        if self.transient_failures > 0:
            self.transient_failures -= 1
            raise TransientError("simulated timeout before effect")
        with self._io:
            existing = self.lookup(idempotency_key)
            if existing:  # idempotent for the same key
                return existing
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"key": idempotency_key, "target": target, "params": params}) + "\n")
        if self.crash_after_effect:
            raise SimulatedCrash("after effect, before ledger update")
        return {"key": idempotency_key}

    def lookup(self, idempotency_key: str) -> dict[str, Any] | None:
        return {"key": idempotency_key} if any(x["key"] == idempotency_key for x in self.lines()) else None

    def verify(self, receipt: dict[str, Any], target: str, params: dict[str, Any]) -> bool:
        if self.break_verify:
            return False
        return any(x["key"] == receipt.get("key") and x["target"] == target for x in self.lines())


class JobsTestCase(unittest.TestCase):
    """Builds state + policy + queue + orchestrator; `restart()` simulates a process restart."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis-jobs-"))
        self.clock = Clock()
        self.adapter = AppendAdapter(self.tmp / "effects.jsonl")
        self.adapter_approved = AppendAdapter(self.tmp / "effects.jsonl", "local.append_approved")
        self.key_path = self.tmp / "state" / "policy.key"
        self._ephemeral = EphemeralKey()
        self._open()

    def _key(self) -> KeyProvider:
        return DpapiKeyFile(self.key_path) if sys.platform == "win32" else self._ephemeral

    def _open(self, worker_id: str = "w1") -> None:
        self.state = StateStore(self.tmp / "state" / "jarvis.db")
        self.policy = PolicyBroker(rules=TEST_RULES, clock=self.clock,
                                   store=SqliteApprovalStore(self.state), key=self._key())
        self.owner = OwnerApprovalChannel(self.policy)
        self.queue = SqliteJobQueue(self.state, clock=self.clock)
        self.orch = self.make_orchestrator(worker_id)

    def make_orchestrator(self, worker_id: str) -> Orchestrator:
        return Orchestrator(self.queue, self.policy,
                            {"local.append": self.adapter, "local.append_approved": self.adapter_approved},
                            WorkerConfig(worker_id, lease=timedelta(seconds=30), backoff_base=timedelta(seconds=2)))

    def restart(self, worker_id: str = "w2") -> None:
        self.state.close()
        self._open(worker_id)

    def tearDown(self) -> None:
        self.state.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def effects(self) -> int:
        return len(self.adapter.lines())
