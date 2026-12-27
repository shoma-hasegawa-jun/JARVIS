"""Local Japanese TTS through the VOICEVOX engine (M5 step 4, docs/M5_VOICE_INSTALL_REQUEST_JP.md).

`VoicevoxTTS` talks only to an engine on this computer (`127.0.0.1`); any other host is refused, so no
text ever leaves the machine. One sentence → `POST /audio_query` → `POST /synthesis` → WAV bytes.

Terms (checked 2026-11-18): the VOICEVOX software requires a credit showing that VOICEVOX is used, and
each voice library requires its own credit, e.g. "VOICEVOX:ずんだもん". `credit` gives that text; the UI
and README must show it. Redistribution of the engine is not allowed.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from jarvis.voice.adapters import VoiceDisabled

LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")
DEFAULT_URL = "http://127.0.0.1:50021"
DEFAULT_TIMEOUT_S = 30.0


class TTSUnavailable(VoiceDisabled):
    """The local engine is not running, refused the request, or the address is not local."""


class VoicevoxTTS:
    name = "voicevox"

    def __init__(self, speaker_id: int, character: str, *, base_url: str = DEFAULT_URL,
                 timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        parsed = urllib.parse.urlparse(base_url)
        if parsed.scheme != "http" or parsed.hostname not in LOCAL_HOSTS:
            raise TTSUnavailable("VOICEVOX must run on this computer (http://127.0.0.1)")
        self.base = base_url.rstrip("/")
        self.speaker_id = int(speaker_id)
        self.character = character
        self.timeout_s = timeout_s
        # No proxy, even if one is configured for the user: requests must stay on this computer.
        self._open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open

    @property
    def credit(self) -> str:
        return f"VOICEVOX:{self.character}"

    def _post(self, path: str, params: dict[str, Any], body: bytes | None = None) -> bytes:
        url = f"{self.base}{path}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, data=body if body is not None else b"", method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with self._open(req, timeout=self.timeout_s) as r:
                data: bytes = r.read()
                return data
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise TTSUnavailable(f"VOICEVOX engine not reachable or failed: {exc}") from exc

    def version(self) -> str:
        req = urllib.request.Request(f"{self.base}/version")
        try:
            with self._open(req, timeout=self.timeout_s) as r:
                return str(json.loads(r.read().decode("utf-8")))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            raise TTSUnavailable(f"VOICEVOX engine not reachable: {exc}") from exc

    def synthesize(self, text: str, voice_id: str = "", style: str = "normal",
                   output_format: str = "wav") -> list[bytes]:
        if output_format != "wav":
            raise ValueError("VOICEVOX returns WAV")
        query = self._post("/audio_query", {"text": text, "speaker": self.speaker_id})
        wav = self._post("/synthesis", {"speaker": self.speaker_id}, query)
        if not wav.startswith(b"RIFF"):
            raise TTSUnavailable("VOICEVOX returned something that is not WAV audio")
        return [wav]
