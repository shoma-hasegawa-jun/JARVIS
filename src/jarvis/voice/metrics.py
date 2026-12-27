"""Speech measurements for M5 (spec §5.2): Japanese character error rate and latency percentiles.

CER is the character-level edit distance between a reference transcript and the recognizer's output,
divided by the reference length, after NFKC normalisation, case folding and removal of whitespace and
punctuation (so "了解。" and "了解" count as the same). Latencies are summarised as nearest-rank p50/p95.
Nothing here records audio; `evaluate_asr` runs an adapter over files the owner has listed.
"""

from __future__ import annotations

import math
import time
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any


def normalize_for_cer(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(ch for ch in text if not unicodedata.category(ch).startswith(("P", "Z", "C")))


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(reference: str, hypothesis: str) -> float:
    """Character error rate; 0.0 is perfect. An empty reference gives 0.0 for an empty output, else 1.0."""
    ref, hyp = normalize_for_cer(reference), normalize_for_cer(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def percentile(values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile (p in 0..100); NaN for no values."""
    if not values:
        return math.nan
    ordered = sorted(values)
    rank = max(1, math.ceil(p / 100 * len(ordered)))
    return ordered[rank - 1]


@dataclass(frozen=True)
class ASRReport:
    items: int
    cer_mean: float
    cer_per_item: tuple[float, ...]
    latency_p50_ms: float
    latency_p95_ms: float
    provider: str


def evaluate_asr(adapter: Any, items: Sequence[tuple[str, str]], *, language: str = "ja",
                 clock: Callable[[], float] = time.perf_counter) -> ASRReport:
    """Run `adapter.transcribe` over (audio_ref, reference_text) pairs listed by the owner."""
    cers, lat = [], []
    for audio_ref, reference in items:
        t0 = clock()
        out = adapter.transcribe(audio_ref, language=language)
        lat.append((clock() - t0) * 1000)
        cers.append(cer(reference, out.text))
    return ASRReport(len(items), sum(cers) / len(cers) if cers else math.nan, tuple(cers),
                     percentile(lat, 50), percentile(lat, 95), getattr(adapter, "name", "?"))
