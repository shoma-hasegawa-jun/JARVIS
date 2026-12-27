"""Slice B annotation sidecar: hashes, spans, scope, consistency, adoption and retrospective rescoring."""

from __future__ import annotations

import copy
import json
import unittest
from typing import Any

from jarvis.memory import holdout_annotations as H

TEXT = "鍵はscryptで導出する。塩は16バイト。"
CORPUS = json.dumps({"notes": [
    {"key": "n01", "title": "鍵", "sensitivity": "internal", "text": TEXT},
    {"key": "n02", "title": "猫", "sensitivity": "private", "text": "猫の名前はミケ。"},
]}, ensure_ascii=False).encode()
HOLDOUT = json.dumps({"frozen": {"scope": "internal"}, "questions": [
    {"id": "h01", "q": "鍵の導出方式と塩の長さは？", "kind": "answerable", "expect": ["n01"]},
    {"id": "h02", "q": "猫の名前は？", "kind": "private", "expect": ["n02"]},
]}, ensure_ascii=False).encode()


def span(quote: str) -> dict[str, Any]:
    start = TEXT.index(quote)
    return {"key": "n01", "start": start, "end": start + len(quote), "quote": quote}


class AnnotationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.side = H.template(HOLDOUT, CORPUS)
        self.item = self.side["items"][0]

    def errors(self, side: dict[str, Any] | None = None) -> list[str]:
        return H.validate(side or self.side, HOLDOUT, CORPUS)

    def full(self) -> None:
        self.item.update(sources=[{"key": "n01", "sensitivity": "internal"}], support_in_allowed_corpus="full",
                         required_answer_elements=["導出方式", "塩の長さ"],
                         evidence=[span("鍵はscryptで導出する。"), span("塩は16バイト。")],
                         expected_memory_behavior="answer_from_source", domain_specificity="domain")

    def test_template_is_valid_and_infers_nothing_semantic(self) -> None:
        self.assertEqual(self.errors(), [])
        self.assertEqual({i["support_in_allowed_corpus"] for i in self.side["items"]}, {"unresolved"})
        self.assertEqual({i["expected_memory_behavior"] for i in self.side["items"]}, {None})
        self.assertEqual([i["prior_label"] for i in self.side["items"]], ["answerable", "private"])

    def test_hashes_bind_the_exact_files(self) -> None:
        self.assertIn("dataset_sha256 does not match the question file", H.validate(self.side, HOLDOUT + b" ", CORPUS))
        self.assertIn("corpus_sha256 does not match the corpus", H.validate(self.side, HOLDOUT, CORPUS + b" "))

    def test_unknown_duplicate_and_missing_items(self) -> None:
        side = copy.deepcopy(self.side)
        side["items"].append(copy.deepcopy(side["items"][0]))
        side["items"].append(dict(copy.deepcopy(side["items"][0]), item_id="h99"))
        side["items"].pop(1)
        errs = self.errors(side)
        self.assertTrue(any("duplicate" in e for e in errs))
        self.assertTrue(any("unknown item id" in e for e in errs))
        self.assertTrue(any("missing from the sidecar" in e for e in errs))

    def test_full_support_with_two_separate_spans(self) -> None:
        self.full()
        self.assertEqual(self.errors(), [])

    def test_fabricated_or_shifted_quotes_are_rejected(self) -> None:
        self.full()
        self.item["evidence"][0] = dict(self.item["evidence"][0], quote="鍵はbcryptで導出する。")
        self.assertTrue(any("quote does not equal" in e for e in self.errors()))
        self.item["evidence"][0] = dict(span("鍵はscryptで導出する。"), end=len(TEXT) + 5)
        self.assertTrue(any("out of range" in e for e in self.errors()))

    def test_private_note_cannot_be_evidence_at_internal_scope(self) -> None:
        priv = self.side["items"][1]
        priv.update(sources=[{"key": "n02", "sensitivity": "private"}], support_in_allowed_corpus="full",
                    required_answer_elements=["名前"], expected_memory_behavior="answer_from_source",
                    evidence=[{"key": "n02", "start": 0, "end": 8, "quote": "猫の名前はミケ。"}])
        self.assertTrue(any("outside allowed_scope" in e for e in self.errors()))
        priv["sources"] = [{"key": "n02", "sensitivity": "internal"}]
        self.assertTrue(any("must match the corpus" in e for e in self.errors()))

    def test_support_and_behavior_must_agree(self) -> None:
        self.full()
        self.item["expected_memory_behavior"] = "unknown"
        self.assertTrue(any("expects answer_from_source" in e for e in self.errors()))
        self.item.update(support_in_allowed_corpus="partial", missing_elements=[],
                         expected_memory_behavior="unknown")
        self.assertTrue(any("partial needs" in e for e in self.errors()))
        self.item.update(missing_elements=["塩の長さ"], evidence=[span("鍵はscryptで導出する。")])
        self.assertEqual(self.errors(), [])
        self.item["expected_memory_behavior"] = "answer_from_source"
        self.assertTrue(any("cannot expect a full answer" in e for e in self.errors()))

    def test_adoption_needs_a_resolved_reviewed_item(self) -> None:
        self.item["adoption"] = "adopted"
        errs = self.errors()
        self.assertTrue(any("unresolved item cannot be adopted" in e for e in errs))
        self.full()
        self.assertTrue(any("adoption needs" in e for e in self.errors()))
        self.item.update(reviewer="owner", review_method="full note", reviewed_at="2026-11-20", reason="両方ある")
        self.assertEqual(self.errors(), [])

    def test_revision_history_prior_label_and_secrets(self) -> None:
        self.item["annotation_revision"] = 2
        self.assertTrue(any("len(history) + 1" in e for e in self.errors()))
        self.item["annotation_revision"] = 1
        self.item["prior_label"] = "unanswerable"
        self.assertTrue(any("prior_label" in e for e in self.errors()))
        self.item["prior_label"] = "answerable"
        self.item["reason"] = "AKIA" + "ABCDEFGHIJKLMNOP"
        self.assertTrue(any("secret-like" in e for e in self.errors()))

    def test_uppercase_scope_and_extra_fields_are_rejected(self) -> None:
        self.item["allowed_scope"] = "Internal"
        self.assertTrue(any("lowercase" in e for e in self.errors()))
        self.item["allowed_scope"] = "internal"
        self.item["confidence"] = 0.9
        self.assertTrue(any("fields must be exactly" in e for e in self.errors()))

    def test_rescore_is_retrospective_and_unofficial(self) -> None:
        self.full()
        self.item.update(adoption="adopted", reviewer="owner", review_method="full note",
                         reviewed_at="2026-11-20", reason="両方ある")
        result = {"result_sha256": "r", "provenance": {"holdout_sha256": self.side["dataset_sha256"]},
                  "records": [{"id": "h01", "status": "unknown", "cited": [], "passed": False},
                              {"id": "h02", "status": "unknown", "cited": [], "passed": True}]}
        before = copy.deepcopy(result)
        s = H.rescore(result, self.side)
        self.assertEqual((s["adopted"], s["revised_passed"], s["official"], s["retrospective"]), (1, 0, False, True))
        self.assertEqual(result, before)
        result["provenance"]["holdout_sha256"] = "other"
        with self.assertRaises(ValueError):
            H.rescore(result, self.side)


if __name__ == "__main__":
    unittest.main()
