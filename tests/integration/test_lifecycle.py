from __future__ import annotations

import json
import unittest

from jarvis.memory.broker import EditConflict, InvalidState
from jarvis.memory.frontmatter import parse_note
from jarvis.policy.broker import ActionProposal, PolicyDenied
from tests.helpers import BrokerTestCase


class LifecycleTests(BrokerTestCase):
    def test_inbox_to_memory_end_to_end(self) -> None:
        doc = self.broker.capture("JARVIS は M1 で SQLite を使う。依存ゼロのため。", "SQLite の選定理由",
                                  source_kind="owner", project="jarvis")
        inbox = self.broker.paths.vault / "00-Inbox" / f"{doc}.md"
        meta, _ = parse_note(inbox.read_text(encoding="utf-8"))
        self.assertEqual(meta["status"], "untrusted")
        self.assertEqual(self.broker.search("SQLite"), [], "untrusted notes are not retrievable")

        packet = self.broker.stage(doc)
        self.assertFalse(inbox.exists())
        self.assertEqual(self.broker.search("SQLite"), [], "quarantined notes are not retrievable")
        with self.assertRaises(PolicyDenied):
            self.broker.promote(packet, None)

        rel = self.broker.promote(packet, self.owner.approve(packet.proposal()))
        self.assertEqual(rel, f"03-Knowledge/{doc}.md")
        meta, _body = parse_note((self.broker.paths.vault / rel).read_text(encoding="utf-8"))
        self.assertEqual(meta["status"], "approved")
        self.assertEqual(meta["reviewer"], "local-owner")
        self.assertIsNotNone(meta["review_at"])
        self.assertEqual(meta["source_kind"], "owner")
        self.assertEqual(meta["content_hash"], packet.content_hash)

        hits = self.broker.search("SQLite 依存")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].doc_id, doc)
        self.assertFalse(hits[0].stale)
        self.assertTrue(hits[0].citation().startswith(f"vault://03-Knowledge/{doc}.md#sha256="))
        self.assertEqual(self.broker.search("PostgreSQL"), [])

        out = self.broker.export(doc)
        bundle = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(bundle["frontmatter"]["id"], doc)
        self.assertIn("依存ゼロ", bundle["body"])
        self.assertTrue(any(e["action"] == "memory.promote" for e in bundle["audit"]))
        self.assertFalse(str(out.resolve()).startswith(str(self.broker.paths.vault.resolve())))

        proposal = self.broker.forget_proposal(doc)
        with self.assertRaises(PolicyDenied):
            self.broker.forget(proposal, None)
        report = self.broker.forget(proposal, self.owner.approve(proposal))
        self.assertFalse((self.broker.paths.vault / rel).exists())
        self.assertEqual(self.broker.search("SQLite"), [])
        self.assertIsNone(self.broker.state.get(doc))
        self.assertIn(str(out), report.residual_copies, "export copy is disclosed, not silently kept")
        self.assertTrue(self.broker.state.verify_audit_chain())

    def test_cannot_promote_twice_or_skip_stage(self) -> None:
        doc = self.broker.capture("x fact", "x")
        with self.assertRaises(InvalidState):
            self.broker.review_packet(doc)
        packet = self.broker.stage(doc)
        self.broker.promote(packet, self.owner.approve(packet.proposal()))
        with self.assertRaises(InvalidState):
            self.broker.promote(packet, self.owner.approve(packet.proposal()))
        with self.assertRaises(InvalidState):
            self.broker.stage(doc)

    def test_forget_approval_bound_to_exact_document(self) -> None:
        a = self.capture_and_approve("alpha fact")
        b = self.capture_and_approve("beta fact")
        approval_a = self.owner.approve(self.broker.forget_proposal(a))
        with self.assertRaises(PolicyDenied):
            self.broker.forget(self.broker.forget_proposal(b), approval_a)
        self.assertIsNotNone(self.broker.state.get(b))

    def test_forget_stale_proposal_conflicts(self) -> None:
        doc = self.broker.capture("will change", "c")
        stale = self.broker.forget_proposal(doc)  # path in inbox
        self.broker.stage(doc)                    # now moved to quarantine
        with self.assertRaises(EditConflict):
            self.broker.forget(stale, self.owner.approve(stale))

    def test_forget_wrong_action_type(self) -> None:
        doc = self.capture_and_approve("keep me")
        with self.assertRaises(InvalidState):
            self.broker.forget(ActionProposal("memory.promote", doc), None)

    def test_out_of_band_edit_marks_hit_stale(self) -> None:
        doc = self.capture_and_approve("stable knowledge")
        p = self.broker.paths.vault / "03-Knowledge" / f"{doc}.md"
        p.write_text(p.read_text(encoding="utf-8").replace("stable knowledge", "stable knowledge EDITED"),
                     encoding="utf-8")
        hits = self.broker.search("stable")
        self.assertTrue(hits[0].stale)


if __name__ == "__main__":
    unittest.main()
