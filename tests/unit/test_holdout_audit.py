"""Slice A audit packets: blind pass packet, miss packet, review checks (synthetic data only)."""

from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path

from jarvis.memory import holdout_audit as A


def result() -> dict[str, object]:
    rec = [
        {"id": "h01", "q": "鍵の導出方式は？", "kind": "answerable", "passed": True, "status": "grounded",
         "cited": [{"key": "n01", "score": 9.1, "excerpt": "鍵はscryptで導出する。"}], "related": [],
         "expect": ["n01"]},
        {"id": "h02", "q": "ジムは何曜日？", "kind": "answerable", "passed": False, "status": "unknown",
         "cited": [], "related": ["n02"], "expect": ["n02"], "related_hit": True},
        {"id": "h03", "q": "猫の名前は？", "kind": "private", "passed": True, "status": "unknown",
         "cited": [], "related": [], "expect": ["n03"]},
    ]
    return {"result_sha256": "abc", "records": rec}


class AuditPacketTests(unittest.TestCase):
    def test_pass_packet_is_blind(self) -> None:
        packet, key = A.pass_packet(result(), "salt")
        self.assertEqual(len(packet["items"]), 1)
        item = packet["items"][0]
        self.assertEqual(item["excerpt"], "鍵はscryptで導出する。")
        text = json.dumps(packet, ensure_ascii=False)
        for hidden in ("h01", "n01", "9.1", "passed", "grounded"):
            self.assertNotIn(hidden, text)  # no item id, note key, score or machine label
        self.assertEqual(key["ids"], {item["id"]: "h01"})
        self.assertNotEqual(A.opaque_id("salt", "h01"), A.opaque_id("other", "h01"))

    def test_miss_packet_lists_only_failed_answerable_items(self) -> None:
        m = A.miss_packet(result(), {"h02": "関連しそうなノート…"})
        self.assertEqual([i["item_id"] for i in m["items"]], ["h02"])
        self.assertEqual(m["items"][0]["displayed"], "関連しそうなノート…")
        self.assertIn("excerpt_truncation", m["causes_allowed"])

    def test_reproduction_check(self) -> None:
        rec = result()["records"]
        assert isinstance(rec, list)
        self.assertTrue(A.reproduces(rec[1], "unknown", [], ["n02"]))
        self.assertFalse(A.reproduces(rec[1], "unknown", [], ["n09"]))

    def filled(self, verdict: str, sup: list[str], mis: list[str], why: str = "") -> dict[str, object]:
        packet, _ = A.pass_packet(result(), "salt")
        packet["review"] = {"reviewer": "owner", "review_method": "excerpt only", "ai_assistance": "none",
                            "tuning_exposure": "none", "reviewed_at": "2026-11-20"}
        packet["items"][0].update(verdict=verdict, supported_elements=sup, missing_elements=mis, rationale=why)
        return packet

    def test_review_rules(self) -> None:
        self.assertEqual(A.check_pass_review(self.filled("full", ["scrypt"], [])), [])
        self.assertTrue(A.check_pass_review(self.filled("full", [], [])))
        self.assertTrue(A.check_pass_review(self.filled("partial", ["scrypt"], [])))  # missing must be named
        self.assertEqual(A.check_pass_review(self.filled("partial", ["scrypt"], ["salt length"])), [])
        self.assertTrue(A.check_pass_review(self.filled("none", [], [])))  # needs a rationale
        self.assertTrue(A.check_pass_review(self.filled("yes", ["x"], [])))
        unsigned = self.filled("full", ["scrypt"], [])
        unsigned["review"] = dict(unsigned["review"], reviewer=None)  # type: ignore[arg-type]
        self.assertIn("review.reviewer is empty", A.check_pass_review(unsigned))

    def test_summary_counts_partial_separately_and_is_never_official(self) -> None:
        s = A.summarize(self.filled("partial", ["scrypt"], ["salt length"]), answerable_total=2)
        self.assertEqual(s["counts"]["partial"], 1)
        self.assertEqual(s["diagnostic_sufficiency"], 0.0)  # partial is not a full answer
        self.assertFalse(s["official"])
        with self.assertRaises(ValueError):
            A.summarize(self.filled("none", [], []), answerable_total=2)

    def test_source_is_not_modified_and_packets_stay_under_var(self) -> None:
        original = result()
        snapshot = copy.deepcopy(original)
        A.pass_packet(original, "s"); A.miss_packet(original, {})
        self.assertEqual(original, snapshot)
        with tempfile.TemporaryDirectory() as d:
            cwd = os.getcwd()
            os.chdir(d)
            try:
                with self.assertRaises(ValueError):
                    A._require_var(Path("out"))
                A._require_var(Path("var/m4"))
            finally:
                os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
