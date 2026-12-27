"""CER and latency summaries for M5 measurements."""

from __future__ import annotations

import itertools
import math
import unittest

from jarvis.voice.adapters import MockASR
from jarvis.voice.metrics import cer, evaluate_asr, normalize_for_cer, percentile


class CERTests(unittest.TestCase):
    def test_punctuation_spaces_and_width_are_ignored(self) -> None:
        self.assertEqual(normalize_for_cer("ＡＢＣ、 了解。"), "abc了解")
        self.assertEqual(cer("了解しました。", "了解しました"), 0.0)

    def test_substitution_insertion_deletion(self) -> None:
        self.assertAlmostEqual(cer("あいうえお", "あいけえお"), 1 / 5)  # one substitution
        self.assertAlmostEqual(cer("あいうえお", "あいうえおか"), 1 / 5)  # one insertion
        self.assertAlmostEqual(cer("あいうえお", "あいえお"), 1 / 5)  # one deletion
        self.assertEqual(cer("", ""), 0.0)
        self.assertEqual(cer("", "x"), 1.0)

    def test_percentiles_are_nearest_rank(self) -> None:
        values = [100.0, 300.0, 200.0, 400.0]
        self.assertEqual(percentile(values, 50), 200.0)
        self.assertEqual(percentile(values, 95), 400.0)
        self.assertTrue(math.isnan(percentile([], 50)))

    def test_evaluate_asr_over_listed_files(self) -> None:
        asr = MockASR({"a.wav": "今日は晴れです", "b.wav": "明日は雨"})
        ticks = itertools.count(step=0.25)  # each transcription takes 250 ms on this fake clock
        report = evaluate_asr(asr, [("a.wav", "今日は晴れです。"), ("b.wav", "明日は雪")], clock=lambda: next(ticks))
        self.assertEqual(report.items, 2)
        self.assertEqual(report.cer_per_item, (0.0, 0.25))
        self.assertAlmostEqual(report.cer_mean, 0.125)
        self.assertEqual((report.latency_p50_ms, report.latency_p95_ms), (250.0, 250.0))
        self.assertEqual(report.provider, "mock_asr")


if __name__ == "__main__":
    unittest.main()
