"""PhraseCacheTTS: only fixed phrases are cached, per voice, in memory."""

from __future__ import annotations

import unittest

from jarvis.voice.adapters import MockTTS
from jarvis.voice.phrase_cache import PhraseCacheTTS


class Recording(MockTTS):
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.voice = "a"

    def synthesize(self, text: str, voice_id: str, style: str = "normal", output_format: str = "wav") -> list[bytes]:
        self.calls.append((self.voice, text))
        return [f"{self.voice}:{text}".encode()]


class PhraseCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.inner = Recording()
        self.tts = PhraseCacheTTS(self.inner, ["はい。"], voice_key=lambda: self.inner.voice)

    def test_fixed_phrase_is_synthesized_once(self) -> None:
        first = self.tts.synthesize("はい。", "v")
        self.assertEqual(self.tts.synthesize("はい。", "v"), first)
        self.assertEqual(self.inner.calls, [("a", "はい。")])
        self.assertEqual(self.tts.hits, 1)

    def test_other_text_is_never_cached(self) -> None:
        self.tts.synthesize("ノートの本文です。", "v")
        self.tts.synthesize("ノートの本文です。", "v")
        self.assertEqual(len(self.inner.calls), 2)
        self.assertEqual(len(self.tts._cache), 0)

    def test_switching_voice_does_not_replay_the_old_voice(self) -> None:
        self.tts.prewarm("v")
        self.inner.voice = "b"
        self.assertEqual(self.tts.synthesize("はい。", "v"), [b"b:\xe3\x81\xaf\xe3\x81\x84\xe3\x80\x82"])
        self.assertEqual(self.inner.calls, [("a", "はい。"), ("b", "はい。")])

    def test_returned_list_cannot_corrupt_the_cache(self) -> None:
        self.tts.synthesize("はい。", "v").clear()
        self.assertEqual(len(self.tts.synthesize("はい。", "v")), 1)

    def test_name_and_credit_pass_through(self) -> None:
        self.assertEqual(self.tts.name, "mock_tts")
        self.assertEqual(self.tts.credit, "")


if __name__ == "__main__":
    unittest.main()
