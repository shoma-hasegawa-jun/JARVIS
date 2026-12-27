"""Owner-chosen VOICEVOX voices and instant switching (owner, 2026-11-18: 猫使ビィ and Voidoll).

- The catalog (`config/voices.json`, committed) lists only voices whose terms were checked, with the
  credit each one requires. A voice outside the catalog cannot be selected.
- The active voice is a small state file (`var/voice/active_voice.json`), written atomically.
  `SwitchingTTS` reads it before every sentence, so `use()` (or the CLI) changes the voice of a turn
  that is already speaking from the next sentence on, without restarting anything.
- On first use against a running engine, every catalog entry is checked against the engine's own
  `/speakers` list (same speaker UUID, character name and style id); a mismatch refuses to speak.
"""

from __future__ import annotations

import json
import os
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jarvis.voice.voicevox import DEFAULT_URL, TTSUnavailable, VoicevoxTTS

DEFAULT_CATALOG = Path("config/voices.json")
DEFAULT_STATE = Path("var/voice/active_voice.json")


@dataclass(frozen=True)
class Voice:
    key: str
    character: str
    style: str
    speaker_uuid: str
    style_id: int
    credit: str


class VoiceSelection:
    def __init__(self, catalog: Path = DEFAULT_CATALOG, state: Path = DEFAULT_STATE) -> None:
        data = json.loads(catalog.read_text(encoding="utf-8"))
        self.voices = {k: Voice(k, v["character"], v["style"], v["speaker_uuid"], int(v["style_id"]), v["credit"])
                       for k, v in data["voices"].items()}
        if data["default"] not in self.voices:
            raise ValueError("default voice is not in the catalog")
        self.default = data["default"]
        self.state = state

    def active(self) -> Voice:
        try:
            key = json.loads(self.state.read_text(encoding="utf-8")).get("voice", self.default)
        except (OSError, ValueError):
            key = self.default
        return self.voices.get(key, self.voices[self.default])

    def use(self, key: str) -> Voice:
        if key not in self.voices:
            raise ValueError(f"unknown voice {key!r}; choose one of {sorted(self.voices)}")
        self.state.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".voice-", dir=self.state.parent)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump({"voice": key}, fh)
        os.replace(tmp, self.state)  # atomic: a reader sees the old or the new voice, never a partial file
        return self.voices[key]

    def credits(self) -> list[str]:
        return [v.credit for v in self.voices.values()]


class SwitchingTTS:
    """TTS adapter whose voice follows `VoiceSelection` sentence by sentence."""

    name = "voicevox"

    def __init__(self, selection: VoiceSelection, *, base_url: str = DEFAULT_URL, timeout_s: float = 30.0) -> None:
        self.selection = selection
        self.base_url = base_url
        self.timeout_s = timeout_s
        self._verified = False
        self.last_voice: Voice | None = None

    def verify_with_engine(self) -> None:
        """Check every catalog voice against the running engine's /speakers list."""
        VoicevoxTTS(0, "check", base_url=self.base_url)  # refuses non-local addresses
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(f"{self.base_url.rstrip('/')}/speakers", timeout=self.timeout_s) as r:
                speakers: list[dict[str, Any]] = json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            raise TTSUnavailable(f"VOICEVOX engine not reachable: {exc}") from exc
        by_uuid = {s["speaker_uuid"]: s for s in speakers}
        for v in self.selection.voices.values():
            s = by_uuid.get(v.speaker_uuid)
            styles = {st["id"]: st["name"] for st in (s or {}).get("styles", [])}
            if s is None or s["name"] != v.character or styles.get(v.style_id) != v.style:
                raise TTSUnavailable(f"voice {v.key} does not match the engine's speaker list")
        self._verified = True

    def synthesize(self, text: str, voice_id: str = "", style: str = "normal",
                   output_format: str = "wav") -> list[bytes]:
        if not self._verified:
            self.verify_with_engine()
        voice = self.selection.active()
        self.last_voice = voice
        tts = VoicevoxTTS(voice.style_id, voice.character, base_url=self.base_url, timeout_s=self.timeout_s)
        return tts.synthesize(text, output_format=output_format)

    @property
    def credit(self) -> str:
        return self.selection.active().credit
