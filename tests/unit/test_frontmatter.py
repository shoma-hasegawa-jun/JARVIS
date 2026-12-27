from __future__ import annotations

import unittest
import uuid

from jarvis.memory.frontmatter import MalformedNote, content_hash, parse_note, render_note
from tests.helpers import BrokerTestCase


def good_meta() -> dict[str, object]:
    return {
        "id": str(uuid.uuid4()), "title": "t", "type": "knowledge", "status": "proposed",
        "source_kind": "owner", "captured_at": "2026-11-13T00:00:00Z", "confidence": "unverified",
        "sensitivity": "internal", "share_scope": ["local-owner"], "content_hash": content_hash("body\n"),
        "revision": 1,
    }


class FrontmatterTests(unittest.TestCase):
    def test_roundtrip(self) -> None:
        meta = good_meta()
        text = render_note(meta, "body\n")
        parsed, body = parse_note(text)
        self.assertEqual(parsed["id"], meta["id"])
        self.assertEqual(body, "body\n")

    def test_crlf_and_bom_accepted(self) -> None:
        text = "﻿" + render_note(good_meta(), "body\n").replace("\n", "\r\n")
        parse_note(text)

    def test_malformed_variants(self) -> None:
        good = render_note(good_meta(), "body\n")
        cases = {
            "no_block": "just text",
            "unterminated": "---\nid: x\nbody",
            "bad_yaml": "---\nid: [unclosed\n---\nbody",
            "tab_yaml": "---\nid:\t- a\n\t- b\n---\n",
            "list_not_mapping": "---\n- a\n- b\n---\nbody",
            "missing_keys": "---\nid: x\n---\nbody",
            "bad_uuid": good.replace("id: ", "id: not-a-uuid #", 1),
            "bad_status": good.replace("status: proposed", "status: superuser"),
            "secret_sensitivity": good.replace("sensitivity: internal", "sensitivity: secret"),
            "bad_revision": good.replace("revision: 1", "revision: -3"),
            "bool_revision": good.replace("revision: 1", "revision: true"),
            "scope_not_list": good.replace("share_scope:\n- local-owner", "share_scope: everyone"),
            "bad_hash": good.replace("content_hash: ", "content_hash: zz", 1),
            "python_tag": "---\n!!python/object/apply:os.system ['echo hi']\n---\n",
            "huge": "---\n" + "k: " + "x" * 9000 + "\n---\n",
        }
        for name, text in cases.items():
            with self.subTest(case=name), self.assertRaises(MalformedNote):
                parse_note(text)


class MalformedInVaultTests(BrokerTestCase):
    def test_stage_rejects_corrupted_inbox_note_and_audits(self) -> None:
        doc = self.broker.capture("will be corrupted", "c")
        path = self.broker.paths.vault / "00-Inbox" / f"{doc}.md"
        path.write_text("---\nid: [broken\n---\nwill be corrupted\n", encoding="utf-8")
        with self.assertRaises(MalformedNote):
            self.broker.stage(doc)
        self.assertTrue(path.exists(), "corrupted note is left for the owner, not deleted")
        self.assertIn("memory.malformed", [e["action"] for e in self.broker.state.audit_events()])

    def test_id_mismatch_rejected(self) -> None:
        doc = self.broker.capture("id swap", "c")
        path = self.broker.paths.vault / "00-Inbox" / f"{doc}.md"
        path.write_text(path.read_text(encoding="utf-8").replace(doc, str(uuid.uuid4())), encoding="utf-8")
        with self.assertRaises(MalformedNote):
            self.broker.stage(doc)


if __name__ == "__main__":
    unittest.main()
