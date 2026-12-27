"""Pre-synthesized audio for the fixed reply openers (M5: first audio within 3 s).

Every spoken reply starts with a fixed sentence (`loop.FIXED_PHRASES`). Synthesizing it takes about 2 s on
this CPU, which used to sit between the end of recall and the first audio. `PhraseCacheTTS` keeps the WAV of
those fixed sentences in memory, per voice, so the first sentence plays immediately.

- Only the allowlisted fixed phrases are cached. They contain no note text, transcript or personal data;
  every other sentence is synthesized fresh and never stored.
- The cache key includes the active voice, so switching voices (`SwitchingTTS`) never plays the old voice.
- Memory only: nothing is written to disk, and the cache is gone when the process ends.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

from jarvis.voice.adapters import TTSAdapter


class PhraseCacheTTS:
    def __init__(self, inner: TTSAdapter, phrases: Iterable[str],
                 voice_key: Callable[[], str] = lambda: "") -> None:
        self.inner = inner
        self.name = inner.name
        self.phrases = frozenset(phrases)
        self.voice_key = voice_key
        self._cache: dict[tuple[str, str, str, str, str], list[bytes]] = {}
        self.hits = 0

    def synthesize(self, text: str, voice_id: str = "", style: str = "normal",
                   output_format: str = "wav") -> list[bytes]:
        if text not in self.phrases:
            return self.inner.synthesize(text, voice_id, style, output_format)
        key = (self.voice_key(), voice_id, style, output_format, text)
        if key in self._cache:
            self.hits += 1
        else:
            self._cache[key] = list(self.inner.synthesize(text, voice_id, style, output_format))
        return list(self._cache[key])

    def prewarm(self, voice_id: str = "", style: str = "normal", output_format: str = "wav") -> int:
        """Synthesize every fixed phrase for the current voice now (also warms the engine). Returns the count."""
        for p in sorted(self.phrases):
            self.synthesize(p, voice_id, style, output_format)
        return len(self.phrases)

    @property
    def credit(self) -> str:
        return str(getattr(self.inner, "credit", ""))
