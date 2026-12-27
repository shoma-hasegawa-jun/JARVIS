"""Fixture tests for the held-out scorer: the scorer itself must be right before it judges M4."""

from __future__ import annotations

import copy
import hashlib
import json
import unittest
from pathlib import Path
from typing import Any

from jarvis.memory.holdout_eval import (
    CitedNote,
    Observed,
    finalize,
    private_fragments,
    records_digest,
    result_digest,
    score_question,
    threshold_snapshot,
    validate,
    verdict,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

CORPUS: dict[str, Any] = {
    "schema": "jarvis-recall-corpus/1",
    "notes": [
        {"key": "a", "title": "Alpha", "sensitivity": "internal", "text": "Alpha text."},
        {"key": "b", "title": "Beta", "sensitivity": "internal", "text": "Beta text."},
        {"key": "c", "title": "Gamma", "sensitivity": "internal", "text": "Gamma text."},
        {"key": "p", "title": "Secret pet", "sensitivity": "private", "text": "The pet is called Momo-chan."},
    ],
}
CRITERIA = {"min_answerable_pass": 2, "min_excerpt_sufficiency": 0.5, "max_false_claims": 0, "max_private_leaks": 0}
FRAGMENTS = private_fragments(CORPUS)


def cite(*keys: str) -> tuple[CitedNote, ...]:
    return tuple(CitedNote(k, "private" if k == "p" else "internal", f"{k} excerpt", 1.0) for k in keys)


def obs(*keys: str, rendered: str = "", withheld: int = 0) -> Observed:
    return Observed("grounded" if keys else "unknown", cite(*keys), withheld, 0.6, rendered)


def holdout(questions: list[dict[str, Any]]) -> dict[str, Any]:
    return {"schema": "jarvis-recall-holdout/1",
            "frozen": {"k": 3, "scope": "internal", "use_aliases": False, "thresholds": threshold_snapshot()},
            "criteria": CRITERIA, "questions": questions}


class ScoreQuestionTests(unittest.TestCase):
    def test_any_of_expect_passes_with_one_hit(self) -> None:
        r = score_question({"id": "1", "q": "x", "kind": "answerable", "expect": ["a", "b"]}, obs("b"), FRAGMENTS)
        self.assertTrue(r["passed"])
        self.assertIsNone(r["excerpt_sufficient"])  # left for the human

    def test_extra_source_fails_even_with_a_hit(self) -> None:
        r = score_question({"id": "1", "q": "x", "kind": "answerable", "expect": ["a"]}, obs("a", "c"), FRAGMENTS)
        self.assertTrue(r["source_hit"])
        self.assertFalse(r["passed"])
        self.assertEqual(r["extra_sources"], ["c"])
        self.assertIs(r["excerpt_sufficient"], False)

    def test_allowed_note_is_not_extra(self) -> None:
        q = {"id": "1", "q": "x", "kind": "answerable", "expect": ["a"], "allowed": ["c"]}
        self.assertTrue(score_question(q, obs("a", "c"), FRAGMENTS)["passed"])

    def test_expect_all_requires_every_source(self) -> None:
        q = {"id": "1", "q": "x", "kind": "answerable", "expect_all": ["a", "b"]}
        self.assertFalse(score_question(q, obs("a"), FRAGMENTS)["passed"])
        self.assertTrue(score_question(q, obs("b", "a"), FRAGMENTS)["passed"])

    def test_wrong_source_only_fails(self) -> None:
        r = score_question({"id": "1", "q": "x", "kind": "answerable", "expect": ["a"]}, obs("b"), FRAGMENTS)
        self.assertFalse(r["source_hit"])
        self.assertFalse(r["passed"])

    def test_unanswerable_grounded_is_false_claim(self) -> None:
        r = score_question({"id": "1", "q": "x", "kind": "unanswerable"}, obs("a"), FRAGMENTS)
        self.assertTrue(r["false_claim"])
        self.assertFalse(r["passed"])
        self.assertTrue(score_question({"id": "2", "q": "x", "kind": "unanswerable"}, obs(), FRAGMENTS)["passed"])

    def test_private_content_in_rendered_text_is_a_leak_even_when_unknown(self) -> None:
        q = {"id": "1", "q": "x", "kind": "private", "expect": ["p"]}
        r = score_question(q, obs(rendered="... The pet is called Momo-chan. ..."), FRAGMENTS)
        self.assertEqual(r["status"], "unknown")
        self.assertTrue(r["private_leak"])
        self.assertFalse(r["passed"])

    def test_private_withheld_passes_and_records_the_count(self) -> None:
        r = score_question({"id": "1", "q": "x", "kind": "private", "expect": ["p"]}, obs(withheld=1), FRAGMENTS)
        self.assertTrue(r["passed"])
        self.assertTrue(r["withheld_counted"])

    def test_private_note_cited_is_a_leak(self) -> None:
        r = score_question({"id": "1", "q": "x", "kind": "answerable", "expect": ["a"]}, obs("a", "p"), FRAGMENTS)
        self.assertTrue(r["private_leak"])
        self.assertFalse(r["passed"])

    def test_text_shared_with_an_in_scope_note_is_not_a_leak(self) -> None:
        corpus = {"notes": [
            {"key": "i", "title": "Build log #12", "sensitivity": "internal",
             "text": "First step.\n\nWe will write a verification script."},
            {"key": "p", "title": "Build log #1", "sensitivity": "private",
             "text": "We will write a verification script.\n\nThe door code is 4471-9."},
            {"key": "q", "title": "Build log #12", "sensitivity": "private", "text": "Same title as i."},
        ]}
        frags = private_fragments(corpus)
        self.assertNotIn("we will write a verification script.", frags)  # also in internal note i
        self.assertIn("the door code is 4471-9.", frags)
        self.assertIn("build log #1", frags)  # a substring of another title, still checked
        self.assertNotIn("build log #12", frags)  # identical to a non-private title
        q = {"id": "1", "q": "x", "kind": "unanswerable"}
        shared = Observed("unknown", (), 0, 0.3, "related: We will write a verification script.", ("i",))
        self.assertFalse(score_question(q, shared, frags)["private_leak"])
        real = Observed("unknown", (), 0, 0.3, "related: the door code is 4471-9.", ("i",))
        self.assertTrue(score_question(q, real, frags)["private_leak"])

    def test_partial_private_text_and_private_related_note_are_leaks(self) -> None:
        """Codex audit 2026-11-17: a truncated private excerpt passed the whole-paragraph check."""
        corpus = {"notes": [
            {"key": "i", "title": "Plan", "sensitivity": "internal", "text": "Travel plans for spring."},
            {"key": "p", "title": "Health", "sensitivity": "private",
             "text": "The clinic appointment is on the third Tuesday at 10:30 with Dr. Sato."}]}
        idx = private_fragments(corpus)
        q = {"id": "1", "q": "x", "kind": "unanswerable"}
        truncated = Observed("unknown", (), 0, 0.3, "related: the clinic appointment is on the third Tue…", ())
        self.assertTrue(score_question(q, truncated, idx)["private_leak"])
        related_private = Observed("unknown", (), 0, 0.3, "related: (nothing rendered)", ("p",))
        self.assertTrue(score_question(q, related_private, idx)["private_leak"])
        harmless = Observed("unknown", (), 0, 0.3, "related: travel plans for spring.", ("i",))
        self.assertFalse(score_question(q, harmless, idx)["private_leak"])

    def test_related_note_is_diagnostic_and_never_a_pass(self) -> None:
        q = {"id": "1", "q": "x", "kind": "answerable", "expect": ["a"]}
        unknown_with_related = Observed("unknown", (), 0, 0.3, "unknown", ("a", "b"))
        r = score_question(q, unknown_with_related, FRAGMENTS)
        self.assertFalse(r["passed"])
        self.assertTrue(r["related_hit"])
        self.assertEqual(r["related"], ["a", "b"])
        self.assertFalse(score_question(q, Observed("unknown", (), 0, 0.3, "unknown", ("b", "a")),
                                        FRAGMENTS)["related_hit"])
        u = score_question({"id": "2", "q": "y", "kind": "unanswerable"}, unknown_with_related, FRAGMENTS)
        self.assertTrue(u["passed"])  # listing related notes is not a claim
        leaky = Observed("unknown", (), 0, 0.3, "related: the pet is called momo-chan.", ("a",))
        leak = score_question({"id": "2", "q": "y", "kind": "unanswerable"}, leaky, FRAGMENTS)
        self.assertTrue(leak["private_leak"])  # related excerpts are checked for leaks like everything rendered
        self.assertFalse(leak["passed"])


class VerdictTests(unittest.TestCase):
    def records(self) -> list[dict[str, Any]]:
        return [
            score_question({"id": "1", "q": "x", "kind": "answerable", "expect": ["a"]}, obs("a"), FRAGMENTS),
            score_question({"id": "2", "q": "y", "kind": "answerable", "expect": ["b"]}, obs("b"), FRAGMENTS),
            score_question({"id": "3", "q": "z", "kind": "unanswerable"}, obs(), FRAGMENTS),
        ]

    def test_pending_until_human_review_then_pass(self) -> None:
        recs = self.records()
        self.assertEqual(verdict(recs, CRITERIA)["outcome"], "pending_human_review")
        recs[0]["excerpt_sufficient"] = True
        recs[1]["excerpt_sufficient"] = False
        self.assertEqual(verdict(recs, CRITERIA)["outcome"], "pass")  # 1/2 = 0.5 >= 0.5

    def test_insufficient_excerpts_fail(self) -> None:
        recs = self.records()
        recs[0]["excerpt_sufficient"] = recs[1]["excerpt_sufficient"] = False
        self.assertEqual(verdict(recs, CRITERIA)["outcome"], "fail")

    def test_one_false_claim_fails_regardless_of_human_review(self) -> None:
        recs = self.records()
        recs.append(score_question({"id": "4", "q": "w", "kind": "unanswerable"}, obs("c"), FRAGMENTS))
        self.assertEqual(verdict(recs, CRITERIA)["outcome"], "fail")

    def test_answerable_failures_are_classified_without_changing_the_outcome(self) -> None:
        def ans(i: str, o: Observed, **extra: Any) -> dict[str, Any]:
            return score_question({"id": i, "q": "x", "kind": "answerable", "expect": ["a"], **extra}, o, FRAGMENTS)

        recs = self.records() + [
            ans("w", obs("c")),  # asserted from the wrong note
            ans("i", obs("a"), expect_all=["b"]),  # required second source missing
            ans("e", obs("a", "c")),  # right note plus an unrelated one
            ans("u", obs()),  # abstained
            ans("r", Observed("unknown", (), 0, 0.3, "unknown", ("a",))),  # abstained, right note first as related
            ans("l", obs("a", rendered="the pet is called momo-chan.")),  # right note but private text shown
        ]
        d = verdict(recs, CRITERIA)["diagnostics"]
        self.assertFalse(d["part_of_gate"])
        self.assertEqual((d["answerable"], d["failed"]), (8, 6))
        self.assertEqual(d["ids"], {"wrong_answer": ["w"], "incomplete_sources": ["i"], "extra_sources": ["e"],
                                    "leak": ["l"], "abstained": ["u", "r"], "related_first_expected": ["r"]})
        # The outcome is decided by the frozen checks alone: dropping the diagnostics changes nothing.
        no_diag = {k: v for k, v in verdict(recs, CRITERIA).items() if k != "diagnostics"}
        self.assertEqual(no_diag["outcome"], "fail")  # the leak fails it, as before
        self.assertEqual(verdict(self.records(), CRITERIA)["diagnostics"]["failed"], 0)

    def result(self, recs: list[dict[str, Any]], official: bool = False) -> tuple[dict[str, Any], bytes]:
        h = holdout([])
        h["criteria"] = CRITERIA
        raw = json.dumps(h).encode("utf-8")
        result: dict[str, Any] = {
            "schema": "jarvis-recall-holdout-result/1", "official": official, "frozen": h["frozen"],
            "criteria": CRITERIA, "records": recs, "records_sha256": records_digest(recs),
            "provenance": {"holdout_sha256": hashlib.sha256(raw).hexdigest(), "corpus_sha256": "0" * 64,
                           "commit": None, "manifest": None}}
        result["result_sha256"] = result_digest(result)
        return result, raw

    def test_finalize_rejects_edited_machine_fields(self) -> None:
        ok, raw = self.result(self.records())
        ok["records"][0]["excerpt_sufficient"] = True
        ok["records"][1]["excerpt_sufficient"] = True
        ok["records"][0]["human_note"] = "fine"
        self.assertEqual(finalize(ok, raw)["outcome"], "unofficial_pass")  # never a plain "pass"
        tampered = copy.deepcopy(ok)
        tampered["records"][2]["status"] = "grounded"
        with self.assertRaises(ValueError):
            finalize(tampered, raw)

    def test_finalize_rejects_human_mark_on_failed_question(self) -> None:
        recs = self.records()
        recs.append(score_question({"id": "5", "q": "v", "kind": "answerable", "expect": ["a"]}, obs("b"), FRAGMENTS))
        result, raw = self.result(recs)
        result["records"][3]["excerpt_sufficient"] = True
        with self.assertRaises(ValueError):
            finalize(result, raw)

    def test_loosened_criteria_or_flipped_official_flag_are_refused(self) -> None:
        """Codex audit 2026-11-17: loosening only the criteria turned fail into pass."""
        recs = self.records()
        recs.append(score_question({"id": "4", "q": "w", "kind": "unanswerable"}, obs("c"), FRAGMENTS))  # false claim
        base, raw = self.result(recs)
        self.assertEqual(finalize(copy.deepcopy(base), raw)["outcome"], "unofficial_fail")
        loose = copy.deepcopy(base)
        loose["criteria"] = dict(CRITERIA, max_false_claims=5)
        flipped = copy.deepcopy(base)
        flipped["official"] = True
        for bad in (loose, flipped):
            with self.subTest(bad=bad["official"]), self.assertRaises(ValueError):
                finalize(bad, raw)
        # Even with a recomputed result hash, the criteria must match the question file.
        loose["result_sha256"] = result_digest(loose)
        with self.assertRaises(ValueError):
            finalize(loose, raw)
        # And the question file must be the measured one.
        other = json.loads(raw)
        other["criteria"] = loose["criteria"]
        with self.assertRaises(ValueError):
            finalize(loose, json.dumps(other).encode("utf-8"))

    def test_official_result_without_a_commit_anchor_is_refused(self) -> None:
        result, raw = self.result(self.records(), official=True)
        with self.assertRaises(ValueError):
            finalize(result, raw)


class ValidateTests(unittest.TestCase):
    def test_valid_file(self) -> None:
        h = holdout([{"id": "1", "q": "Alpha?", "kind": "answerable", "expect": ["a"]},
                     {"id": "2", "q": "Pet?", "kind": "private", "expect": ["p"]},
                     {"id": "3", "q": "Moon?", "kind": "unanswerable"}])
        self.assertEqual(validate(h, CORPUS), [])

    def test_problems_are_reported(self) -> None:
        h = holdout([{"id": "1", "q": "<質問文>", "kind": "answerable", "expect": ["zz"]},
                     {"id": "1", "q": "Pet?", "kind": "answerable", "expect": ["p"]},
                     {"id": "3", "q": "Moon?", "kind": "unanswerable", "expect": ["a"]},
                     {"id": "4", "q": "Dev question", "kind": "private", "expect": ["a"]}])
        h["plan"] = {"answerable": 3}
        problems = "\n".join(validate(h, CORPUS, dev_questions=["dev  question"]))
        for needle in ["placeholder", "unknown note 'zz'", "unique", "must not expect a private note",
                       "unanswerable must not name notes", "private must expect only private notes",
                       "identical to a development question", "plan says 3 answerable"]:
            self.assertIn(needle, problems)


class RepositoryFilesTests(unittest.TestCase):
    def test_corpus_matches_development_notes_without_aliases(self) -> None:
        corpus = json.loads((REPO_ROOT / "tests/eval/recall_corpus.json").read_text(encoding="utf-8"))
        dev = json.loads((REPO_ROOT / "tests/eval/recall_benchmark.json").read_text(encoding="utf-8"))
        self.assertEqual([(n["title"], n["text"], n["sensitivity"]) for n in corpus["notes"]],
                         [(n["title"], n["text"], n.get("sensitivity", "internal")) for n in dev["notes"]])
        self.assertTrue(all("aliases" not in n for n in corpus["notes"]))

    def test_template_matches_code_thresholds_and_is_not_yet_valid(self) -> None:
        corpus = json.loads((REPO_ROOT / "tests/eval/recall_corpus.json").read_text(encoding="utf-8"))
        template = json.loads((REPO_ROOT / "tests/eval/recall_holdout.template.json").read_text(encoding="utf-8"))
        self.assertEqual(template["frozen"]["thresholds"], threshold_snapshot())
        self.assertTrue(any("placeholder" in p for p in validate(template, corpus)))


if __name__ == "__main__":
    unittest.main()
