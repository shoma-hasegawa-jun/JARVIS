"""One push-to-talk voice turn (M5 preparation, spec §5.1 V1): audio → ASR → recall → reply → TTS.

Safety properties, each covered by tests:
- Input: an audio file the owner chose (`voice.file_input`, R0). The microphone (`voice.microphone`) and
  cloud ASR (`voice.cloud_asr`) are policy actions that are *disabled* at this stage, so they are refused
  even with an approval; enabling them is a separate owner decision.
- Voice is never approval (spec §6.1): a turn only runs approved-memory recall (R0). A transcript that
  sounds like a command ("delete the note") is searched for, never executed.
- Transcripts are not kept unless the owner opts in: the recall log stores a placeholder instead of the
  text, and the audit event holds timings and counts only.
- Stop: a `CancelToken` is checked before every stage and between spoken sentences.
- State is reported through `on_state` ("transcribing", "thinking", "speaking", "idle", "stopped") so a UI
  can show what is happening (the microphone indicator arrives with microphone capture).
- Speech goes out sentence by sentence; `first_audio_ms` is measured at the first chunk handed to the sink
  (normally the fixed opener) and `first_content_ms` at the first chunk of a sentence taken from the note
  body (absent when the reply has none; the source-title introduction and a related-note mention do not count). The two are reported separately so a fast acknowledgement is
  not mistaken for a fast answer.
- Private notes are not read aloud (recall runs at `internal` scope by default) and withheld matches are
  not mentioned, because spoken output can be overheard.
"""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jarvis.memory.recall import Recall, RecallResult
from jarvis.policy.broker import ActionProposal, Approval
from jarvis.voice.adapters import ASRAdapter, TTSAdapter, VoiceDisabled

MAX_SPOKEN_EXCERPT_CHARS = 200
# Every reply opens with one of these fixed sentences. They carry no note content, so their audio can be
# synthesized ahead of time (`PhraseCacheTTS.prewarm`) and the first audio no longer waits for synthesis.
OPENER_FOUND = "記憶にありました。"
OPENER_NOT_FOUND = "承認済みの記憶には、答えが見つかりませんでした。"
FLAGGED_NOTICE = "このノートには注意の印が付いています。画面で確認してください。"
FIXED_PHRASES = (OPENER_FOUND, OPENER_NOT_FOUND, FLAGGED_NOTICE)
_SENTENCE_END = re.compile(r"(?<=[。！？!?])\s*|\n+")


class CancelToken:
    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    def cancelled(self) -> bool:
        return self._event.is_set()


@dataclass(frozen=True)
class VoiceConfig:
    transcript_opt_in: bool = False  # keep the recognised text in the recall log
    max_sensitivity: str = "internal"
    language: str = "ja"
    voice_id: str = "default"


@dataclass(frozen=True)
class TurnResult:
    status: str  # answered | unknown | no_speech | cancelled
    transcript: str  # returned to the caller for display; persisted only with transcript_opt_in
    sentences: tuple[str, ...]
    timings_ms: dict[str, float] = field(default_factory=dict)
    query_id: str | None = None


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text) if s and s.strip()]


def compose_reply_parts(result: RecallResult) -> list[tuple[str, bool]]:
    """Deterministic spoken reply from recall evidence, each sentence marked `True` when it carries note
    content. Openers, the source-title introduction, the flag notice and the related-note mention are framing:
    they must not count as answer content when measuring latency (bounded autonomy spec §8)."""
    if result.status == "grounded":
        ev = result.evidence[0]
        excerpt = ev.excerpt if len(ev.excerpt) <= MAX_SPOKEN_EXCERPT_CHARS else ev.excerpt[:MAX_SPOKEN_EXCERPT_CHARS] + "…"
        out = [(OPENER_FOUND, False), (f"「{ev.title}」に、次のように書かれています。", False)]
        out += [(s, True) for s in split_sentences(excerpt)]
        if ev.flags:
            out.append((FLAGGED_NOTICE, False))
        return out
    parts = [(OPENER_NOT_FOUND, False)]
    if result.related:
        parts.append((f"関連しそうなノートに「{result.related[0].title}」がありますが、答えかどうかは確認できていません。",
                      False))
    return parts


def compose_reply(result: RecallResult) -> list[str]:
    """Deterministic spoken reply from recall evidence: sources only, never invented content."""
    return [sentence for sentence, _content in compose_reply_parts(result)]


class VoiceLoop:
    def __init__(self, recall: Recall, asr: ASRAdapter, tts: TTSAdapter, sink: Callable[[bytes], None], *,
                 config: VoiceConfig = VoiceConfig(), on_state: Callable[[str], None] | None = None,
                 clock: Callable[[], float] = time.perf_counter) -> None:
        if recall.max_sensitivity != config.max_sensitivity:
            raise ValueError("recall scope must match the voice config (spoken output can be overheard)")
        self.recall = recall
        self.asr, self.tts, self.sink = asr, tts, sink
        self.config = config
        self.on_state = on_state or (lambda _state: None)
        self.clock = clock
        self.policy = recall.broker.policy

    def prewarm(self) -> int:
        """Synthesize the fixed openers ahead of time when the TTS adapter can cache them (PhraseCacheTTS).

        Uses this loop's own voice id, so the cached audio is exactly what a turn will ask for."""
        warm = getattr(self.tts, "prewarm", None)
        return int(warm(self.config.voice_id)) if callable(warm) else 0

    def run_file(self, audio_path: Path, cancel: CancelToken | None = None) -> TurnResult:
        """One turn from an audio file the owner chose. The file is read, never moved or deleted."""
        self.policy.authorize(ActionProposal("voice.file_input", str(audio_path)), None)
        return self._turn(str(audio_path), cancel or CancelToken())

    def run_microphone(self, approval: Approval | None) -> TurnResult:
        """Push-to-talk capture. Disabled by policy at this stage; refused even with an approval."""
        self.policy.authorize(ActionProposal("voice.microphone", "push_to_talk"), approval)
        raise VoiceDisabled("microphone capture is not implemented yet")  # pragma: no cover

    def _turn(self, audio_ref: str, cancel: CancelToken) -> TurnResult:
        t0 = self.clock()
        timings: dict[str, float] = {}

        def stop(transcript: str = "", sentences: tuple[str, ...] = (), query_id: str | None = None) -> TurnResult:
            timings["total_ms"] = (self.clock() - t0) * 1000
            self.on_state("stopped")
            self._audit("cancelled", timings, len(sentences))
            return TurnResult("cancelled", transcript, sentences, timings, query_id)

        if cancel.cancelled():
            return stop()
        self.on_state("transcribing")
        transcript = self.asr.transcribe(audio_ref, language=self.config.language).text.strip()
        timings["asr_ms"] = (self.clock() - t0) * 1000
        if not transcript:
            timings["total_ms"] = timings["asr_ms"]
            self.on_state("idle")
            self._audit("no_speech", timings, 0)
            return TurnResult("no_speech", "", (), timings)
        if cancel.cancelled():
            return stop(transcript)
        self.on_state("thinking")
        t1 = self.clock()
        result = self.recall.ask(transcript, log_text=self.config.transcript_opt_in)
        timings["recall_ms"] = (self.clock() - t1) * 1000
        parts = compose_reply_parts(result)
        spoken: list[str] = []
        self.on_state("speaking")
        for sentence, carries_content in parts:
            if cancel.cancelled():
                return stop(transcript, tuple(spoken), result.query_id)
            for chunk in self.tts.synthesize(sentence, self.config.voice_id):
                now_ms = (self.clock() - t0) * 1000
                timings.setdefault("first_audio_ms", now_ms)  # usually the prewarmed fixed opener
                if carries_content:
                    timings.setdefault("first_content_ms", now_ms)  # first audio from the note body itself
                self.sink(chunk)
            spoken.append(sentence)
        timings["total_ms"] = (self.clock() - t0) * 1000
        self.on_state("idle")
        status = "answered" if result.status == "grounded" else "unknown"
        self._audit(status, timings, len(spoken))
        return TurnResult(status, transcript, tuple(spoken), timings, result.query_id)

    def _audit(self, status: str, timings: dict[str, float], sentences: int) -> None:
        details: dict[str, Any] = {"status": status, "sentences": sentences,
                                   "asr": self.asr.name, "tts": self.tts.name,
                                   "transcript_kept": self.config.transcript_opt_in,
                                   "timings_ms": {k: round(v, 1) for k, v in timings.items()}}

        def op(c: Any) -> None:
            self.recall.state.append_audit(c, self.recall.broker.actor, "voice.turn", details, target="voice")

        self.recall.state.transaction(op)
