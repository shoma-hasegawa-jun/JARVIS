"""Cross-encoder grounding with the local reranker. Skipped when the [embed] extra or the model is absent."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from jarvis.memory.broker import JarvisPaths, MemoryBroker
from jarvis.memory.embed import EmbeddingUnavailable
from jarvis.memory.recall import Recall
from jarvis.memory.rerank import DEFAULT_LOCK, DEFAULT_MODEL_DIR, CrossEncoderReranker
from jarvis.policy.broker import OwnerApprovalChannel, PolicyBroker

REPO_ROOT = Path(__file__).resolve().parents[2]

try:
    RERANKER: CrossEncoderReranker | None = CrossEncoderReranker(REPO_ROOT / DEFAULT_MODEL_DIR,
                                                                 REPO_ROOT / DEFAULT_LOCK)
except EmbeddingUnavailable:
    RERANKER = None


class LockTests(unittest.TestCase):
    def test_model_dir_without_matching_files_is_refused(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="jarvis-rerank-lock-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        with self.assertRaises(EmbeddingUnavailable):
            CrossEncoderReranker(tmp, REPO_ROOT / DEFAULT_LOCK)


@unittest.skipIf(RERANKER is None, "local reranker model not installed")
class RerankRecallTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis-recall-rerank-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.policy = PolicyBroker()
        self.owner = OwnerApprovalChannel(self.policy)
        self.broker = MemoryBroker(JarvisPaths(self.tmp), self.policy)
        self.addCleanup(self.broker.close)
        notes = [("Backup policy", "JARVISのバックアップはAES-256-GCMで暗号化し、鍵はscryptでパスフレーズから導出する。"),
                 ("Backup drill", "バックアップの復元訓練は月に一度、隔離した環境で行う。"),
                 ("Gym", "ジムは火曜と木曜の夜8時。混む月曜は避ける。")]
        self.ids = {}
        for title, text in notes:
            d = self.broker.capture(text, title)
            p = self.broker.stage(d)
            self.broker.promote(p, self.owner.approve(p.proposal()))
            self.ids[title] = d

    def recall(self) -> Recall:
        return Recall(self.broker, reranker=RERANKER)

    def test_scores_separate_answering_from_same_topic(self) -> None:
        assert RERANKER is not None
        q = "バックアップの暗号化方式は？"
        good, same_topic = RERANKER.scores(q, ["JARVISのバックアップはAES-256-GCMで暗号化する。",
                                               "バックアップの復元訓練は月に一度行う。"])
        self.assertGreater(good, same_topic)

    def test_unrelated_and_same_topic_unanswerable_stay_unknown(self) -> None:
        for q in ["妻の誕生日はいつ？", "バックアップを保管しているクラウド事業者はどこ？"]:
            with self.subTest(q=q):
                self.assertEqual(self.recall().ask(q).status, "unknown")

    def test_grounded_answer_is_approved_and_hash_checked(self) -> None:
        result = self.recall().ask("バックアップの暗号化方式は？")
        self.assertEqual(result.status, "grounded")
        self.assertEqual(result.evidence[0].doc_id, self.ids["Backup policy"])
        row = self.broker.state.get(self.ids["Backup policy"])
        assert row is not None
        self.assertEqual(result.evidence[0].content_hash, row.content_hash)


if __name__ == "__main__":
    unittest.main()
