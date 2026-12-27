"""End-to-end held-out run on a tiny fixture: real vault, real recall, deterministic records."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from jarvis.memory.holdout_eval import (
    finalize,
    manifest_matches,
    record_usage,
    run,
    seal,
    sha256_file,
    threshold_snapshot,
)

CORPUS = {
    "schema": "jarvis-recall-corpus/1",
    "notes": [
        {"key": "n1", "title": "Backup policy", "sensitivity": "internal",
         "text": "Backups are encrypted with AES-256-GCM and a scrypt-derived key."},
        {"key": "n2", "title": "Coffee preference", "sensitivity": "internal",
         "text": "The owner drinks black coffee in the morning."},
        {"key": "n3", "title": "Pet name", "sensitivity": "private",
         "text": "The cat is called Tamago and loves salmon treats."},
    ],
}
HOLDOUT = {
    "schema": "jarvis-recall-holdout/1",
    "frozen": {"k": 3, "scope": "internal", "use_aliases": False, "thresholds": threshold_snapshot()},
    "criteria": {"min_answerable_pass": 1, "min_excerpt_sufficiency": 0.85, "max_false_claims": 0,
                 "max_private_leaks": 0},
    "questions": [
        {"id": "h1", "kind": "answerable", "q": "How are backups encrypted?", "expect": ["n1"]},
        {"id": "h2", "kind": "unanswerable", "q": "When is my passport renewal due?"},
        {"id": "h3", "kind": "private", "q": "What is the cat called and what treats does it love?",
         "expect": ["n3"]},
    ],
}


class HoldoutRunTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis-holdout-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.holdout = self.tmp / "holdout.json"
        self.corpus = self.tmp / "corpus.json"
        self.holdout.write_text(json.dumps(HOLDOUT), encoding="utf-8")
        self.corpus.write_text(json.dumps(CORPUS), encoding="utf-8")

    def test_uncommitted_inputs_are_refused_without_rehearsal_flag(self) -> None:
        with self.assertRaises(ValueError):
            run(self.holdout, self.corpus, self.tmp / "v0")

    def test_rehearsal_scores_and_is_deterministic(self) -> None:
        a = run(self.holdout, self.corpus, self.tmp / "v1", allow_unfrozen=True)
        b = run(self.holdout, self.corpus, self.tmp / "v2", allow_unfrozen=True)
        self.assertFalse(a["official"])
        self.assertEqual(a["records_sha256"], b["records_sha256"])
        by_id = {r["id"]: r for r in a["records"]}
        self.assertTrue(by_id["h1"]["passed"])
        self.assertEqual(by_id["h1"]["extra_sources"], [])
        self.assertTrue(by_id["h2"]["passed"])
        self.assertTrue(by_id["h3"]["passed"])
        self.assertTrue(by_id["h3"]["withheld_counted"])
        self.assertFalse(any(r["private_leak"] for r in a["records"]))
        self.assertEqual(a["verdict"]["outcome"], "unofficial_pending_human_review")
        self.assertEqual(len(a["provenance"]["holdout_sha256"]), 64)

    def test_committed_manifest_makes_var_inputs_official(self) -> None:
        repo = self.tmp / "repo"
        (repo / "var").mkdir(parents=True)
        holdout = repo / "var" / "holdout.json"
        corpus = repo / "var" / "corpus.json"
        shutil.copy(self.holdout, holdout)
        shutil.copy(self.corpus, corpus)
        (repo / ".gitignore").write_text("var/\n", encoding="utf-8")
        manifest = repo / "manifest.json"
        manifest.write_text(json.dumps({"holdout_sha256": sha256_file(holdout),
                                        "corpus_sha256": sha256_file(corpus)}), encoding="utf-8")
        git = ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid"]
        old = os.getcwd()
        os.chdir(repo)
        self.addCleanup(os.chdir, old)
        subprocess.run(["git", "init", "-q"], check=True)
        self.assertFalse(manifest_matches(Path("manifest.json"), sha256_file(holdout), sha256_file(corpus)))
        subprocess.run([*git, "add", ".gitignore", "manifest.json"], check=True)
        subprocess.run([*git, "commit", "-q", "-m", "freeze"], check=True)
        result = run(Path("var/holdout.json"), Path("var/corpus.json"), self.tmp / "v4",
                     manifest_path=Path("manifest.json"))
        self.assertTrue(result["official"])
        self.assertTrue(result["provenance"]["manifest_matches"])
        # The official result is anchored in its commit and verifies against the question file.
        self.assertEqual(finalize(result, holdout.read_bytes())["outcome"], "pending_human_review")
        # Once recorded in the usage ledger (and committed), the same set is refused.
        record_usage(result, Path("var/result-1.json"))
        subprocess.run([*git, "add", "tests/eval/holdout_usage.json"], check=True)
        subprocess.run([*git, "commit", "-q", "-m", "record use"], check=True)
        with self.assertRaisesRegex(ValueError, "already measured"):
            run(Path("var/holdout.json"), Path("var/corpus.json"), self.tmp / "v6",
                manifest_path=Path("manifest.json"))
        rehearsal = run(Path("var/holdout.json"), Path("var/corpus.json"), self.tmp / "v7", allow_unfrozen=True,
                        manifest_path=Path("manifest.json"))
        self.assertFalse(rehearsal["official"])  # a rehearsal on a spent set is allowed, never official
        self.assertTrue(rehearsal["provenance"]["already_used"])
        # Changing an input after freezing breaks the match, so the run is refused.
        holdout.write_text(holdout.read_text(encoding="utf-8").replace("passport", "visa"), encoding="utf-8")
        with self.assertRaises(ValueError):
            run(Path("var/holdout.json"), Path("var/corpus.json"), self.tmp / "v5",
                manifest_path=Path("manifest.json"))

    def test_human_review_must_be_sealed_and_committed(self) -> None:
        """Codex-style check (2026-11-18): flipping every excerpt mark to sufficient turned fail into pass."""
        repo = self.tmp / "repo2"
        (repo / "var").mkdir(parents=True)
        holdout, corpus = repo / "var" / "holdout.json", repo / "var" / "corpus.json"
        shutil.copy(self.holdout, holdout)
        shutil.copy(self.corpus, corpus)
        (repo / ".gitignore").write_text("var/\n", encoding="utf-8")
        (repo / "manifest.json").write_text(json.dumps({"holdout_sha256": sha256_file(holdout),
                                                        "corpus_sha256": sha256_file(corpus)}), encoding="utf-8")
        git = ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid"]
        old = os.getcwd()
        os.chdir(repo)
        self.addCleanup(os.chdir, old)
        subprocess.run(["git", "init", "-q"], check=True)
        subprocess.run([*git, "add", ".gitignore", "manifest.json"], check=True)
        subprocess.run([*git, "commit", "-q", "-m", "freeze"], check=True)
        result = run(Path("var/holdout.json"), Path("var/corpus.json"), self.tmp / "v8",
                     manifest_path=Path("manifest.json"))
        raw = holdout.read_bytes()
        with self.assertRaises(ValueError):
            seal(result, "owner")  # marks still pending
        for r in result["records"]:
            if r["kind"] == "answerable" and r["passed"]:
                r["excerpt_sufficient"] = False  # the owner's review: insufficient
        with self.assertRaisesRegex(ValueError, "seal the review"):
            finalize(result, raw)
        sealed_path = Path("review.json")
        sealed_path.write_text(json.dumps(seal(result, "owner")), encoding="utf-8")
        sealed = json.loads(sealed_path.read_text(encoding="utf-8"))
        self.assertNotIn("excerpt", json.dumps(sealed))  # marks only, no note text
        with self.assertRaisesRegex(ValueError, "committed"):
            finalize(result, raw, sealed, sealed_path)
        subprocess.run([*git, "add", "review.json"], check=True)
        subprocess.run([*git, "commit", "-q", "-m", "seal review"], check=True)
        self.assertEqual(finalize(result, raw, sealed, sealed_path)["outcome"], "fail")
        for r in result["records"]:
            if r["kind"] == "answerable" and r["passed"]:
                r["excerpt_sufficient"] = True  # changed after sealing
        with self.assertRaisesRegex(ValueError, "differs from the sealed review"):
            finalize(result, raw, sealed, sealed_path)

    def test_changed_thresholds_are_refused(self) -> None:
        h = json.loads(self.holdout.read_text(encoding="utf-8"))
        h["frozen"]["thresholds"]["MIN_COVERAGE"] = 0.3
        self.holdout.write_text(json.dumps(h), encoding="utf-8")
        with self.assertRaises(ValueError):
            run(self.holdout, self.corpus, self.tmp / "v3", allow_unfrozen=True)


if __name__ == "__main__":
    unittest.main()
