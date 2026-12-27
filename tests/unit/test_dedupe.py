from __future__ import annotations

import unittest

from jarvis.memory.broker import DuplicateContent, ForgottenContent
from tests.helpers import BrokerTestCase


class DedupeTests(BrokerTestCase):
    def test_exact_duplicate_rejected(self) -> None:
        doc = self.broker.capture("same fact", "a")
        with self.assertRaises(DuplicateContent) as cm:
            self.broker.capture("same fact", "b")
        self.assertEqual(cm.exception.existing_id, doc)

    def test_whitespace_and_newline_variants_are_duplicates(self) -> None:
        self.broker.capture("line one\nline two\n", "a")
        for variant in ["line one\r\nline two", "\n\nline one   \nline two\n\n", "line one\rline two"]:
            with self.subTest(variant=repr(variant)), self.assertRaises(DuplicateContent):
                self.broker.capture(variant, "b")

    def test_unicode_nfc_normalization(self) -> None:
        self.broker.capture("ガ", "a")  # decomposed ガ
        with self.assertRaises(DuplicateContent):
            self.broker.capture("ガ", "b")

    def test_duplicate_of_approved_note_rejected(self) -> None:
        self.capture_and_approve("approved fact")
        with self.assertRaises(DuplicateContent):
            self.broker.capture("approved fact", "again")

    def test_hand_edit_into_existing_content_rejected_at_stage(self) -> None:
        self.broker.capture("first", "a")
        doc2 = self.broker.capture("second", "b")
        path = self.broker.paths.vault / "00-Inbox" / f"{doc2}.md"
        text = path.read_text(encoding="utf-8")
        path.write_text(text[: text.rindex("second")] + "first\n", encoding="utf-8")
        with self.assertRaises(DuplicateContent):
            self.broker.stage(doc2)

    def test_forgotten_content_cannot_be_reimported(self) -> None:
        doc = self.capture_and_approve("to be forgotten")
        proposal = self.broker.forget_proposal(doc)
        self.broker.forget(proposal, self.owner.approve(proposal))
        with self.assertRaises(ForgottenContent):
            self.broker.capture("to be forgotten", "old sync copy")
        tomb_rows = self.broker.state.audit_events()
        self.assertIn("memory.reimport_blocked", [e["action"] for e in tomb_rows])
        self.assertNotIn(b"to be forgotten", self.db_bytes())


if __name__ == "__main__":
    unittest.main()
