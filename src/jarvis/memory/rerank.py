"""Local cross-encoder check: does a paragraph answer the question? (ADR-0003, option C).

Loads hotchpotch/japanese-reranker-xsmall-v2 (MIT) from `var/models` only after every file matches
`config/rerank-model.lock.json`, with Hugging Face forced offline. Nothing leaves the machine.
The score is the model's sigmoid output for (question, paragraph); higher means more relevant.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

from jarvis.memory.embed import EmbeddingUnavailable, paragraphs, verify_model_dir

DEFAULT_MODEL_DIR = Path("var/models/japanese-reranker-xsmall-v2")
DEFAULT_LOCK = Path("config/rerank-model.lock.json")
MAX_TOKENS = 512
BATCH = 16


class CrossEncoderReranker:
    def __init__(self, model_dir: Path = DEFAULT_MODEL_DIR, lock_path: Path = DEFAULT_LOCK) -> None:
        self.lock = verify_model_dir(model_dir, lock_path)
        self.model_id = f"{self.lock['repo']}@{self.lock['revision'][:12]}"
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - depends on the optional extra
            raise EmbeddingUnavailable("the [embed] extra (torch, transformers) is not installed") from exc
        self._torch = torch
        self._tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir), local_files_only=True).eval()
        self._cache: dict[tuple[str, str], float] = {}

    def scores(self, query: str, texts: Sequence[str]) -> list[float]:
        todo = [t for t in dict.fromkeys(texts) if (query, t) not in self._cache]
        # Batches of similar length waste far less compute on padding (scores are unchanged: the
        # attention mask already ignores padding).
        todo.sort(key=len)
        for i in range(0, len(todo), BATCH):
            chunk = todo[i:i + BATCH]
            enc = self._tok([query] * len(chunk), list(chunk), padding=True, truncation=True,
                            max_length=MAX_TOKENS, return_tensors="pt")
            with self._torch.inference_mode():
                logits = self._model(**enc).logits.squeeze(-1)
            for t, s in zip(chunk, self._torch.sigmoid(logits).tolist(), strict=True):
                self._cache[(query, t)] = float(s)
        return [self._cache[(query, t)] for t in texts]

    def best_paragraphs(self, query: str, bodies: Sequence[str]) -> list[tuple[float, str]]:
        """best_paragraph for several notes in one pass, so batches span notes (much less padding)."""
        split = [paragraphs(b) for b in bodies]
        self.scores(query, [p for ps in split for p in ps])
        out = []
        for ps in split:
            if not ps:
                out.append((0.0, ""))
                continue
            sc = [self._cache[(query, p)] for p in ps]
            best = max(range(len(ps)), key=lambda i: (sc[i], -i))
            out.append((sc[best], ps[best]))
        return out

    def best_paragraph(self, query: str, body: str) -> tuple[float, str]:
        paras = paragraphs(body)
        if not paras:
            return 0.0, ""
        scored = self.scores(query, paras)
        best = max(range(len(paras)), key=lambda i: (scored[i], -i))
        return scored[best], paras[best]

    def __repr__(self) -> str:  # pragma: no cover
        return f"CrossEncoderReranker({self.model_id})"

