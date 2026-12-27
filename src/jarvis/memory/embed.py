"""Local sentence embeddings for recall (ADR-0003 option B, optional `[embed]` extra).

`RuriEmbedder` loads cl-nagoya/ruri-v3-30m from a local directory only after every file matches
`config/embed-model.lock.json`, with the Hugging Face libraries forced offline. Nothing is
downloaded here and nothing leaves the machine. Embeddings are mean-pooled, L2-normalised and use
Ruri v3's retrieval prefixes ("検索クエリ: " for questions, "検索文書: " for note paragraphs).

The module imports torch/transformers lazily, so JARVIS works without the extra installed.

Optional persistent cache (`EmbeddingCache`, a SQLite file under the JARVIS state directory): only the
vectors are stored, keyed by model id and note content hash; no note text is copied into it (paragraphs
are re-split from the note). `RuriEmbedder.retain()` deletes the vectors of every note that is no longer
approved, so forgetting or editing a note also removes its embedding at the next recall.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from array import array
from collections.abc import Sequence
from pathlib import Path
from typing import Any

DEFAULT_MODEL_DIR = Path("var/models/ruri-v3-30m")
DEFAULT_LOCK = Path("config/embed-model.lock.json")
QUERY_PREFIX = "検索クエリ: "
DOC_PREFIX = "検索文書: "
MAX_TOKENS = 512
MIN_PARAGRAPH_CHARS = 10
MAX_PARAGRAPHS_PER_NOTE = 64
BATCH = 16


class EmbeddingUnavailable(RuntimeError):
    """The extra is not installed, the model is missing, or a file does not match the lock."""


def paragraphs(body: str) -> list[str]:
    """Paragraphs used as embedding units (same split as recall excerpts)."""
    out = [" ".join(p.split()) for p in re.split(r"\n\s*\n", body)]
    out = [p for p in out if len(p) >= MIN_PARAGRAPH_CHARS] or [" ".join(body.split())]
    return out[:MAX_PARAGRAPHS_PER_NOTE]


def verify_model_dir(model_dir: Path, lock_path: Path) -> dict[str, Any]:
    if not lock_path.exists():
        raise EmbeddingUnavailable(f"model lock {lock_path} not found")
    lock: dict[str, Any] = json.loads(lock_path.read_text(encoding="utf-8"))
    for rel, meta in lock["files"].items():
        f = model_dir / rel
        if not f.is_file():
            raise EmbeddingUnavailable(f"model file missing: {rel}")
        h = hashlib.sha256()
        with f.open("rb") as fh:
            while chunk := fh.read(1 << 20):
                h.update(chunk)
        if h.hexdigest() != meta["sha256"] or f.stat().st_size != meta["size"]:
            raise EmbeddingUnavailable(f"model file does not match the lock: {rel}")
    return lock


class EmbeddingCache:
    """Vectors only, keyed by (model id, content hash). Atomic per write (SQLite transactions)."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._db = sqlite3.connect(str(path))
        self._db.execute("CREATE TABLE IF NOT EXISTS vectors (model TEXT NOT NULL, content_hash TEXT NOT NULL, "
                         "n INTEGER NOT NULL, dim INTEGER NOT NULL, data BLOB NOT NULL, "
                         "PRIMARY KEY (model, content_hash))")
        self._db.commit()

    def get(self, model: str, content_hash: str, n: int, dim: int) -> list[list[float]] | None:
        row = self._db.execute("SELECT n, dim, data FROM vectors WHERE model=? AND content_hash=?",
                               (model, content_hash)).fetchone()
        if row is None or row[0] != n or row[1] != dim or len(row[2]) != n * dim * 4:
            return None  # absent, or does not fit this note/model: recompute rather than trust it
        flat = array("f")
        flat.frombytes(row[2])
        return [list(flat[i * dim:(i + 1) * dim]) for i in range(n)]

    def put(self, model: str, content_hash: str, rows: list[list[float]]) -> None:
        dim = len(rows[0]) if rows else 0
        flat = array("f", [x for r in rows for x in r])
        with self._db:
            self._db.execute("INSERT OR REPLACE INTO vectors VALUES (?,?,?,?,?)",
                             (model, content_hash, len(rows), dim, flat.tobytes()))

    def retain(self, model: str, keep: set[str]) -> int:
        """Delete every vector of this model whose note is not in `keep`; returns how many."""
        stored = {h for (h,) in self._db.execute("SELECT content_hash FROM vectors WHERE model=?", (model,))}
        gone = sorted(stored - keep)
        with self._db:
            self._db.executemany("DELETE FROM vectors WHERE model=? AND content_hash=?", [(model, h) for h in gone])
        return len(gone)

    def count(self) -> int:
        return int(self._db.execute("SELECT COUNT(*) FROM vectors").fetchone()[0])

    def close(self) -> None:
        self._db.close()


class RuriEmbedder:
    def __init__(self, model_dir: Path = DEFAULT_MODEL_DIR, lock_path: Path = DEFAULT_LOCK,
                 cache: EmbeddingCache | None = None) -> None:
        self.lock = verify_model_dir(model_dir, lock_path)
        self.model_id = f"{self.lock['repo']}@{self.lock['revision'][:12]}"
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - depends on the optional extra
            raise EmbeddingUnavailable("the [embed] extra (torch, transformers) is not installed") from exc
        self._torch = torch
        self._tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        self._model = AutoModel.from_pretrained(str(model_dir), local_files_only=True).eval()
        self._cache: dict[str, Any] = {}
        self.store = cache
        self._dim = int(self._model.config.hidden_size)

    def _encode(self, texts: Sequence[str]) -> Any:
        torch = self._torch
        chunks = []
        with torch.inference_mode():
            for i in range(0, len(texts), BATCH):
                b = self._tok(list(texts[i:i + BATCH]), padding=True, truncation=True, max_length=MAX_TOKENS,
                              return_tensors="pt")
                h = self._model(**b).last_hidden_state
                m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
                chunks.append(torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1))
        return torch.cat(chunks) if chunks else torch.zeros((0, 1))

    def query(self, text: str) -> Any:
        return self._encode([QUERY_PREFIX + text])[0]

    def note(self, content_hash: str, body: str) -> tuple[list[str], Any]:
        """(paragraphs, matrix) for a note, cached by content hash (in memory, and on disk if a store is set)."""
        if content_hash not in self._cache:
            paras = paragraphs(body)
            rows = self.store.get(self.model_id, content_hash, len(paras), self._dim) if self.store else None
            if rows is not None:
                mat = self._torch.tensor(rows, dtype=self._torch.float32)
            else:
                mat = self._encode([DOC_PREFIX + p for p in paras])
                if self.store is not None:
                    self.store.put(self.model_id, content_hash, mat.tolist())
            self._cache[content_hash] = (paras, mat)
        cached: tuple[list[str], Any] = self._cache[content_hash]
        return cached

    def retain(self, content_hashes: set[str]) -> None:
        """Forget the vectors of notes that are no longer approved (memory and disk)."""
        for h in set(self._cache) - content_hashes:
            del self._cache[h]
        if self.store is not None:
            self.store.retain(self.model_id, content_hashes)

    def best_paragraph(self, query_vec: Any, content_hash: str, body: str) -> tuple[float, str]:
        paras, mat = self.note(content_hash, body)
        sims = mat @ query_vec
        i = int(sims.argmax())
        return float(sims[i]), paras[i]
