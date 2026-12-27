"""Semantic grounding with the local Ruri v3 model. Skipped when the [embed] extra or the model is absent."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from jarvis.memory.broker import JarvisPaths, MemoryBroker
from jarvis.memory.embed import (
    DEFAULT_LOCK,
    DEFAULT_MODEL_DIR,
    EmbeddingCache,
    EmbeddingUnavailable,
    RuriEmbedder,
    verify_model_dir,
)
from jarvis.memory.recall import Recall
from jarvis.policy.broker import OwnerApprovalChannel, PolicyBroker

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO_ROOT / DEFAULT_MODEL_DIR
LOCK = REPO_ROOT / DEFAULT_LOCK

try:
    EMBEDDER: RuriEmbedder | None = RuriEmbedder(MODEL_DIR, LOCK)
except EmbeddingUnavailable:
    EMBEDDER = None


class LockTests(unittest.TestCase):
    def test_tampered_model_file_is_refused(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="jarvis-embed-lock-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        (tmp / "config.json").write_text("{}", encoding="utf-8")
        lock = tmp / "lock.json"
        lock.write_text(json.dumps({"repo": "x", "revision": "y", "files": {
            "config.json": {"size": 2, "sha256": "0" * 64}}}), encoding="utf-8")
        with self.assertRaises(EmbeddingUnavailable):
            verify_model_dir(tmp, lock)
        with self.assertRaises(EmbeddingUnavailable):
            verify_model_dir(tmp / "missing", lock)


@unittest.skipIf(EMBEDDER is None, "local embedding model not installed")
class SemanticRecallTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis-recall-embed-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.policy = PolicyBroker()
        self.owner = OwnerApprovalChannel(self.policy)
        self.broker = MemoryBroker(JarvisPaths(self.tmp), self.policy)
        self.addCleanup(self.broker.close)
        notes = [("Backup policy", "JARVISのバックアップはAES-256-GCMで暗号化し、鍵はscryptでパスフレーズから導出する。"),
                 ("Gym", "ジムは火曜と木曜の夜8時。混む月曜は避ける。"),
                 ("Coffee", "コーヒーは浅煎りのエチオピアが好き。砂糖もミルクも入れない。")]
        self.ids = {}
        for title, text in notes:
            d = self.broker.capture(text, title)
            p = self.broker.stage(d)
            self.broker.promote(p, self.owner.approve(p.proposal()))
            self.ids[title] = d

    def test_unrelated_question_stays_unknown(self) -> None:
        for q in ["妻の誕生日はいつ？", "What is my passport number?"]:
            with self.subTest(q=q):
                self.assertEqual(Recall(self.broker, embedder=EMBEDDER).ask(q).status, "unknown")

    def test_semantic_results_are_still_approved_and_hash_checked(self) -> None:
        result = Recall(self.broker, embedder=EMBEDDER).ask("バックアップの暗号化方式は？")
        self.assertEqual(result.status, "grounded")
        self.assertEqual(result.evidence[0].doc_id, self.ids["Backup policy"])
        row = self.broker.state.get(self.ids["Backup policy"])
        assert row is not None
        self.assertEqual(result.evidence[0].content_hash, row.content_hash)

    def test_semantic_related_notes_stay_in_scope_and_are_not_evidence(self) -> None:
        secret = self.broker.capture("ジムの会員番号は4471。祝日は休館。", "Gym membership", sensitivity="private")
        packet = self.broker.stage(secret)
        self.broker.promote(packet, self.owner.approve(packet.proposal()))
        result = Recall(self.broker, embedder=EMBEDDER).ask("ジムは祝日も開いてる？")
        self.assertEqual(result.status, "unknown")
        self.assertNotIn(secret, [r.doc_id for r in result.related])
        self.assertEqual(result.related[0].doc_id, self.ids["Gym"])
        self.assertNotIn("4471", result.render())
        self.assertLessEqual(len(result.related), 3)

    def test_vectors_survive_a_restart_and_follow_forgetting(self) -> None:
        cache = EmbeddingCache(self.tmp / "state" / "embeddings.sqlite")
        self.addCleanup(cache.close)
        first = RuriEmbedder(MODEL_DIR, LOCK, cache=cache)
        q = "バックアップの暗号化方式は？"
        a = Recall(self.broker, embedder=first).ask(q)
        self.assertEqual(cache.count(), 3)
        second = RuriEmbedder(MODEL_DIR, LOCK, cache=cache)  # a new process would start like this
        calls: list[int] = []
        encode = second._encode
        second._encode = lambda texts: (calls.append(len(texts)), encode(texts))[1]  # type: ignore[method-assign]
        b = Recall(self.broker, embedder=second).ask(q)
        self.assertEqual(calls, [1])  # only the question was encoded; every note came from the cache
        self.assertEqual([e.doc_id for e in a.evidence], [e.doc_id for e in b.evidence])
        proposal = self.broker.forget_proposal(self.ids["Gym"])
        self.broker.forget(proposal, self.owner.approve(proposal))
        Recall(self.broker, embedder=second).ask(q)
        self.assertEqual(cache.count(), 2)  # the forgotten note's vectors are gone

    def test_without_embedder_behaviour_is_unchanged(self) -> None:
        a = Recall(self.broker).ask("バックアップの暗号化方式は？")
        self.assertEqual([e.doc_id for e in a.evidence], [self.ids["Backup policy"]])


if __name__ == "__main__":
    unittest.main()
