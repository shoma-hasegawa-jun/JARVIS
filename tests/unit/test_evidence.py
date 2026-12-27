"""Slice C evidence spans: exact quotes in body offsets, structural checks, support states (shadow mode)."""

from __future__ import annotations

import dataclasses
import shutil
import tempfile
import unittest
from pathlib import Path

from jarvis.memory import recall as R
from jarvis.memory.broker import JarvisPaths, MemoryBroker
from jarvis.memory.evidence import (
    NOT_ASSESSED,
    Support,
    assess_from_mapping,
    collapsed,
    make_span,
    paragraph_spans,
    validate_span,
)
from jarvis.policy.broker import OwnerApprovalChannel, PolicyBroker

BODY = "# 鍵の方針\n\n鍵は  scrypt\nで導出する。\n\n---\n\n塩は16バイト。\n\n\n古い方針: bcrypt。"


class SpanMathTests(unittest.TestCase):
    def test_paragraph_spans_match_the_excerpt_split(self) -> None:
        spans = paragraph_spans(BODY)
        self.assertEqual([collapsed(BODY[s:e]) for s, e in spans],
                         ["# 鍵の方針", "鍵は scrypt で導出する。", "---", "塩は16バイト。", "古い方針: bcrypt。"])
        for s, e in spans:
            self.assertEqual(BODY[s:e], BODY[s:e].strip())

    def test_excerpt_text_is_unchanged_and_every_span_is_an_exact_body_slice(self) -> None:
        bodies = [BODY, "x " * 1000, "", "   ", "一段落だけ。", "見出し\n\n" + "長い文。" * 200]
        for body in bodies:
            for anchor in (None, "塩は16バイト。"):
                with self.subTest(body=body[:10], anchor=anchor):
                    text, offsets = R._excerpt_parts(body, "鍵の導出", anchor)
                    self.assertEqual(text, R._excerpt(body, "鍵の導出", anchor))
                    shown = collapsed(" ".join(body[s:e] for s, e in offsets))
                    self.assertEqual(shown, text.removesuffix("…"))  # spans cover exactly what is shown
                    for s, e in offsets:
                        self.assertTrue(0 <= s < e <= len(body))

    def test_separator_lines_are_not_spans(self) -> None:
        _text, offsets = R._excerpt_parts(BODY, "鍵の導出")
        self.assertNotIn("---", [BODY[s:e] for s, e in offsets])
        self.assertGreater(len(offsets), 1)  # several paragraphs stay several spans

    def test_make_span_rejects_bad_offsets(self) -> None:
        with self.assertRaises(ValueError):
            make_span("d", "h", "internal", "abc", 2, 9)
        with self.assertRaises(ValueError):
            make_span("d", "h", "internal", "abc", 2, 2)


class SupportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.spans = [make_span("d", "h", "internal", BODY, *paragraph_spans(BODY)[1])]

    def test_states(self) -> None:
        req = ["導出方式", "塩の長さ"]
        full = assess_from_mapping(req, self.spans, {"導出方式": [0], "塩の長さ": [0]}, "hand mapping")
        part = assess_from_mapping(req, self.spans, {"導出方式": [0]}, "hand mapping")
        none = assess_from_mapping(req, self.spans, {}, "hand mapping")
        self.assertEqual((full.state, part.state, none.state), (Support.FULL, Support.PARTIAL, Support.NONE))
        self.assertEqual(part.missing, ("塩の長さ",))
        self.assertEqual(assess_from_mapping([], self.spans, {}, "x"), NOT_ASSESSED)

    def test_a_quote_without_a_mapping_is_never_full(self) -> None:
        self.assertEqual(assess_from_mapping(["導出方式"], self.spans, {"導出方式": [5]}, "x").state, Support.NONE)


class DisclosureTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="jarvis-ev-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        self.policy = PolicyBroker()
        self.owner = OwnerApprovalChannel(self.policy)
        self.broker = MemoryBroker(JarvisPaths(tmp / "j"), self.policy)
        self.addCleanup(self.broker.close)

    def approved(self, title: str, text: str, sensitivity: str = "internal") -> str:
        doc = self.broker.capture(text, title, sensitivity=sensitivity)
        packet = self.broker.stage(doc)
        self.broker.promote(packet, self.owner.approve(packet.proposal()))
        return doc

    def test_recall_attaches_valid_spans_and_changes_nothing_else(self) -> None:
        self.approved("バックアップ方針", "バックアップはAES-256-GCMで暗号化する。\n\n鍵はscryptで導出する。")
        r = R.Recall(self.broker, k=1).ask("バックアップの暗号化方式は？")
        self.assertEqual(r.status, "grounded")
        ev = r.evidence[0]
        self.assertTrue(ev.spans)
        self.assertEqual(ev.support, NOT_ASSESSED)  # runtime never claims sufficiency
        for sp in ev.spans:
            self.assertEqual(validate_span(sp, self.broker, "internal"), [])
            self.assertEqual(sp.content_hash, ev.content_hash)
        self.assertNotIn("not_assessed", r.render())  # rendering is unchanged by shadow metadata

    def test_tampering_scope_and_drift_are_rejected(self) -> None:
        doc = self.approved("バックアップ方針", "バックアップはAES-256-GCMで暗号化する。")
        priv = self.approved("猫", "猫の名前はミケ。", sensitivity="private")
        ev = R.Recall(self.broker, k=1).ask("バックアップの暗号化方式は？").evidence[0]
        sp = ev.spans[0]
        self.assertIn("quote does not equal the body slice",
                      validate_span(dataclasses.replace(sp, quote="バックアップはDESで暗号化する。"), self.broker, "internal"))
        self.assertIn("offsets out of range", validate_span(dataclasses.replace(sp, end=10_000), self.broker, "internal"))
        self.assertIn("content hash changed since the span was made",
                      validate_span(dataclasses.replace(sp, content_hash="0" * 64), self.broker, "internal"))
        self.assertIn("sensitivity differs from the note's",
                      validate_span(dataclasses.replace(sp, sensitivity="public"), self.broker, "internal"))
        _row, _m, pbody = self.broker.read_approved(priv)
        psp = make_span(priv, _row.content_hash, "private", pbody, 0, len(pbody))
        self.assertIn("source is outside the allowed scope", validate_span(psp, self.broker, "internal"))
        self.assertTrue(validate_span(dataclasses.replace(sp, doc_id=doc[:-1] + ("1" if doc[-1] == "0" else "0")), self.broker, "internal"))


if __name__ == "__main__":
    unittest.main()
