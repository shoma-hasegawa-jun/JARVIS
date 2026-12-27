"""Persistent embedding cache: vectors only, keyed by model and content hash, pruned to approved notes."""

from __future__ import annotations

import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path

from jarvis.memory.embed import EmbeddingCache


class EmbeddingCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis-embcache-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.cache = EmbeddingCache(self.tmp / "state" / "embeddings.sqlite")
        self.addCleanup(self.cache.close)

    def test_round_trip_and_shape_checks(self) -> None:
        rows = [[0.5, -0.25, 1.0], [0.0, 0.125, -1.0]]
        self.cache.put("m@1", "h1", rows)
        self.assertEqual(self.cache.get("m@1", "h1", 2, 3), rows)
        self.assertIsNone(self.cache.get("m@1", "h1", 3, 3))  # the note now has a different paragraph count
        self.assertIsNone(self.cache.get("m@1", "h1", 2, 4))  # different model width
        self.assertIsNone(self.cache.get("m@2", "h1", 2, 3))  # other model version
        self.assertIsNone(self.cache.get("m@1", "missing", 2, 3))

    def test_retain_deletes_vectors_of_notes_no_longer_approved(self) -> None:
        for h in ("keep", "forgotten", "edited-old"):
            self.cache.put("m@1", h, [[1.0, 0.0]])
        self.cache.put("m@2", "forgotten", [[1.0, 0.0]])
        self.assertEqual(self.cache.retain("m@1", {"keep"}), 2)
        self.assertIsNone(self.cache.get("m@1", "forgotten", 1, 2))
        self.assertEqual(self.cache.get("m@1", "keep", 1, 2), [[1.0, 0.0]])
        self.assertEqual(self.cache.count(), 2)  # other model's rows are left to that model's retain

    def test_no_note_text_is_stored(self) -> None:
        self.cache.put("m@1", "h1", [[0.1, 0.2]])
        cols = [r[1] for r in sqlite3.connect(str(self.cache.path)).execute("PRAGMA table_info(vectors)")]
        self.assertEqual(cols, ["model", "content_hash", "n", "dim", "data"])

    def test_corrupt_blob_is_ignored(self) -> None:
        self.cache.put("m@1", "h1", [[0.1, 0.2]])
        db = sqlite3.connect(str(self.cache.path))
        db.execute("UPDATE vectors SET data = ?", (b"\x00\x01",))
        db.commit()
        db.close()
        self.assertIsNone(self.cache.get("m@1", "h1", 1, 2))


if __name__ == "__main__":
    unittest.main()
