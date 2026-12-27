from __future__ import annotations

import threading
import unittest
from concurrent.futures import ThreadPoolExecutor

from jarvis.memory.broker import DuplicateContent, EditConflict, InvalidState, JarvisPaths, MemoryBroker
from jarvis.memory.frontmatter import parse_note
from tests.helpers import BrokerTestCase


class ConcurrencyTests(BrokerTestCase):
    def test_parallel_identical_captures_yield_one_document(self) -> None:
        barrier = threading.Barrier(8)

        def worker(_: int) -> str:
            barrier.wait()
            try:
                return self.broker.capture("race content", "race")
            except DuplicateContent:
                return "dup"

        with ThreadPoolExecutor(8) as ex:
            results = list(ex.map(worker, range(8)))
        self.assertEqual(sum(r != "dup" for r in results), 1)
        self.assertEqual(len(list((self.broker.paths.vault / "00-Inbox").glob("*.md"))), 1)

    def test_parallel_distinct_captures_all_succeed_and_parse(self) -> None:
        with ThreadPoolExecutor(8) as ex:
            ids = list(ex.map(lambda i: self.broker.capture(f"distinct {i}", f"n{i}"), range(40)))
        self.assertEqual(len(set(ids)), 40)
        for p in (self.broker.paths.vault / "00-Inbox").glob("*.md"):
            parse_note(p.read_text(encoding="utf-8"))
        self.assertEqual(list((self.broker.paths.vault / "00-Inbox").glob(".*tmp")), [])
        self.assertTrue(self.broker.state.verify_audit_chain())

    def test_edit_after_review_blocks_promotion(self) -> None:
        doc = self.broker.capture("original wording", "w")
        packet = self.broker.stage(doc)
        approval = self.owner.approve(packet.proposal())
        q = self.broker.paths.vault / "90-Quarantine" / f"{doc}.md"
        q.write_text(q.read_text(encoding="utf-8").replace("original wording", "changed in Obsidian"),
                     encoding="utf-8")
        with self.assertRaises(EditConflict):
            self.broker.promote(packet, approval)
        self.assertTrue(q.exists())
        self.assertFalse((self.broker.paths.vault / "03-Knowledge" / f"{doc}.md").exists())

    def test_two_reviewers_promote_same_note(self) -> None:
        doc = self.broker.capture("contended", "c")
        packet = self.broker.stage(doc)
        approvals = [self.owner.approve(packet.proposal()) for _ in range(2)]
        # The two approvals have identical digests but distinct nonces: both are valid once.
        barrier = threading.Barrier(2)
        outcomes: list[str] = []

        def worker(i: int) -> None:
            barrier.wait()
            try:
                self.broker.promote(packet, approvals[i])
                outcomes.append("ok")
            except (InvalidState, EditConflict) as exc:
                outcomes.append(type(exc).__name__)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(outcomes), 2)
        self.assertEqual(outcomes.count("ok"), 1, outcomes)

    def test_second_broker_instance_sees_conflict(self) -> None:
        """Two broker processes (simulated) sharing the same vault and DB."""
        other = MemoryBroker(JarvisPaths(self.root), self.policy)
        try:
            doc = self.broker.capture("shared", "s")
            with self.assertRaises(DuplicateContent):
                other.capture("shared", "s2")
            packet = other.stage(doc)
            with self.assertRaises(InvalidState):
                self.broker.stage(doc)
            self.broker.promote(packet, self.owner.approve(packet.proposal()))
            self.assertEqual(len(other.search("shared")), 1)
        finally:
            other.close()


if __name__ == "__main__":
    unittest.main()
