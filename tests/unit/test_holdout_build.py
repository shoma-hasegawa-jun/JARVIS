"""The builder follows fixed rules: verbatim notes, neutral titles, seeded unanswerable split."""

from __future__ import annotations

import math
import unittest

from jarvis.memory.holdout_build import build, relabel

TURNS = [{"id": f"t{i}", "cwd": "C:\\work\\proj", "ts": "2026-11-01T00:00:00Z",
          "q": f"What did we decide about topic {i}?", "a": f"Decision {i}: use option {i}.\n\nReason {i}."}
         for i in range(12)]


def review(decisions: list[object]) -> list[dict[str, object]]:
    return [{"no": i + 1, "turn_id": f"t{i}", "project": "proj", "q": TURNS[i]["q"], "decision": d}
            for i, d in enumerate(decisions)]


class BuildTests(unittest.TestCase):
    def test_rules(self) -> None:
        decisions: list[object] = ["use"] * 8 + ["private", {"rewrite": "Owner wording about 9?"}, "drop", None]
        corpus, holdout, _ = build(TURNS, review(decisions))
        kinds = [q["kind"] for q in holdout["questions"]]
        self.assertEqual(len(kinds), 10)  # drop and undecided are left out
        self.assertEqual(kinds.count("private"), 1)
        self.assertEqual(kinds.count("unanswerable"), round(9 * 0.25))
        keys = {n["key"] for n in corpus["notes"]}
        for q in holdout["questions"]:
            if q["kind"] == "unanswerable":
                self.assertNotIn(f"r{q['source_no']:02d}", keys)  # its note is held out
            else:
                self.assertEqual(q["expect"], [f"r{q['source_no']:02d}"])
        self.assertIn("Owner wording about 9?", [q["q"] for q in holdout["questions"]])
        for n in corpus["notes"]:
            self.assertNotIn("decide", n["title"])  # neutral title, not the question
            self.assertTrue(n["text"].startswith("Decision"))  # verbatim reply
        self.assertEqual(holdout["criteria"]["min_answerable_pass"], math.ceil(0.85 * kinds.count("answerable")))

    def test_split_is_reproducible(self) -> None:
        r = review(["use"] * 12)
        self.assertEqual(build(TURNS, r)[1]["questions"], build(TURNS, r)[1]["questions"])

    def test_small_sets_are_flagged(self) -> None:
        _, _, warnings = build(TURNS, review(["use"] * 12))
        self.assertTrue(any("30-50" in w for w in warnings))
        self.assertTrue(any("no private" in w for w in warnings))

    def test_owner_relabel_moves_unanswerable_to_answerable(self) -> None:
        corpus, holdout, _ = build(TURNS, review(["use"] * 12))
        held = [q for q in holdout["questions"] if q["kind"] == "unanswerable"]
        target = next(q for q in holdout["questions"] if q["kind"] == "answerable")
        labels = {str(held[0]["source_no"]): {"expect": [target["source_no"]], "q": "Owner wording?"},
                  str(held[1]["source_no"]): {"drop": True}}
        out, _ = relabel(corpus, holdout, labels)
        moved = next(q for q in out["questions"] if q["source_no"] == held[0]["source_no"])
        self.assertEqual((moved["kind"], moved["expect"], moved["q"]),
                         ("answerable", [f"r{target['source_no']:02d}"], "Owner wording?"))
        self.assertNotIn(held[1]["source_no"], [q["source_no"] for q in out["questions"]])
        answerable = sum(q["kind"] == "answerable" for q in out["questions"])
        self.assertEqual(out["criteria"]["min_answerable_pass"], math.ceil(0.85 * answerable))
        with self.assertRaises(ValueError):  # a held-out note cannot be the expected answer
            relabel(corpus, holdout, {str(held[2]["source_no"]): {"expect": [held[0]["source_no"]]}})

    def test_owner_relabel_to_private_when_the_answer_is_in_a_private_note(self) -> None:
        corpus, holdout, _ = build(TURNS, review(["use"] * 10 + ["private", "private"]))
        held = next(q for q in holdout["questions"] if q["kind"] == "unanswerable")
        priv = next(q for q in holdout["questions"] if q["kind"] == "private")
        out, warnings = relabel(corpus, holdout, {str(held["source_no"]): {"expect": [priv["source_no"]],
                                                                            "kind": "private"}})
        moved = next(q for q in out["questions"] if q["source_no"] == held["source_no"])
        self.assertEqual((moved["kind"], moved["expect"]), ("private", [f"r{priv['source_no']:02d}"]))
        self.assertFalse([w for w in warnings if "private must expect" in w])
        _bad, warnings = relabel(corpus, holdout, {str(held["source_no"]): {
            "expect": [next(q for q in holdout["questions"] if q["kind"] == "answerable")["source_no"]],
            "kind": "private"}})
        self.assertTrue([w for w in warnings if "private must expect only private notes" in w])

    def test_bad_decision_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build(TURNS, review(["maybe"]))


if __name__ == "__main__":
    unittest.main()
