"""Speech adapter interfaces (spec §5.1) — mocks only at M1.

No microphone access, audio upload or synthesis engine is used. Real
adapters (local Whisper-family ASR, VOICEVOX) arrive at M5 after owner
approval. Cloud adapters (Groq-hosted Whisper, Fish Audio, ElevenLabs)
require explicit consent, license review and a non-zero budget.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class VoiceDisabled(PermissionError):
    pass


@dataclass(frozen=True)
class VoiceSettings:
    microphone_enabled: bool = False
    cloud_audio_upload_consent: bool = False


@dataclass(frozen=True)
class Transcript:
    text: str
    provider: str
    latency_ms: float
    confidence: float | None = None


class ASRAdapter(Protocol):
    name: str

    def transcribe(self, audio_ref: str, language: str = "ja", privacy_tier: str = "private") -> Transcript: ...


class TTSAdapter(Protocol):
    name: str

    def synthesize(self, text: str, voice_id: str, style: str = "normal", output_format: str = "wav") -> list[bytes]: ...


class MockASR:
    name = "mock_asr"

    def __init__(self, canned: dict[str, str] | None = None) -> None:
        self.canned = canned or {}

    def transcribe(self, audio_ref: str, language: str = "ja", privacy_tier: str = "private") -> Transcript:
        return Transcript(self.canned.get(audio_ref, ""), self.name, 0.0, None)


class MockTTS:
    name = "mock_tts"

    def synthesize(self, text: str, voice_id: str, style: str = "normal", output_format: str = "wav") -> list[bytes]:
        return [f"MOCKAUDIO:{voice_id}:{len(text)}".encode()]


class CloudASRPlaceholder:
    """Stands in for e.g. Groq-hosted Whisper. Always refuses at M1."""

    name = "cloud_asr_placeholder"

    def __init__(self, settings: VoiceSettings = VoiceSettings()) -> None:
        self.settings = settings

    def transcribe(self, audio_ref: str, language: str = "ja", privacy_tier: str = "private") -> Transcript:
        raise VoiceDisabled("cloud ASR is not implemented or authorized at M1")


def open_microphone(settings: VoiceSettings) -> None:
    """Guard for future microphone capture. Always refuses unless enabled."""
    if not settings.microphone_enabled:
        raise VoiceDisabled("microphone is disabled (opt-in required)")
    raise VoiceDisabled("microphone capture is not implemented at M1")
