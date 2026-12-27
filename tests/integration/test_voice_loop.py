"""One voice turn end to end with mock ASR/TTS: recall, spoken reply, privacy, stop and policy."""

from __future__ import annotations

import itertools
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from jarvis.memory.broker import JarvisPaths, MemoryBroker
from jarvis.memory.recall import Evidence, Recall, RecallResult, Related
from jarvis.policy.broker import ActionProposal, OwnerApprovalChannel, PolicyBroker, PolicyDenied
from jarvis.voice.adapters import MockASR, MockTTS
from jarvis.voice.loop import (
    FIXED_PHRASES,
    OPENER_FOUND,
    OPENER_NOT_FOUND,
    CancelToken,
    VoiceConfig,
    VoiceLoop,
    compose_reply,
    compose_reply_parts,
)
from jarvis.voice.phrase_cache import PhraseCacheTTS


class VoiceLoopTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis-voice-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.policy = PolicyBroker()
        self.owner = OwnerApprovalChannel(self.policy)
        self.broker = MemoryBroker(JarvisPaths(self.tmp / "j"), self.policy)
        self.addCleanup(self.broker.close)
        self.backup = self.approved("バックアップ方針", "バックアップはAES-256-GCMで暗号化する。鍵はscryptで導出する。")
        self.gym = self.approved("ジム", "ジムは火曜と木曜の夜8時。")
        self.approved("猫の名前", "デモオーナーの猫の名前はミケ。", sensitivity="private")
        self.audio = self.tmp / "turn.wav"
        self.audio.write_bytes(b"RIFF....fake")
        self.chunks: list[bytes] = []
        self.states: list[str] = []

    def approved(self, title: str, text: str, sensitivity: str = "internal") -> str:
        doc = self.broker.capture(text, title, sensitivity=sensitivity)
        packet = self.broker.stage(doc)
        self.broker.promote(packet, self.owner.approve(packet.proposal()))
        return doc

    def loop(self, transcript: str, config: VoiceConfig | None = None) -> VoiceLoop:
        config = config or VoiceConfig()
        ticks = itertools.count(step=0.1)
        return VoiceLoop(Recall(self.broker, max_sensitivity=config.max_sensitivity),
                         MockASR({str(self.audio): transcript}), MockTTS(), self.chunks.append,
                         config=config, on_state=self.states.append, clock=lambda: next(ticks))

    def logged_query(self, query_id: str | None) -> str:
        rows = self.broker.state.query("SELECT query FROM recall_queries WHERE query_id=?", (query_id,))
        text: str = rows[0][0]
        return text

    def voice_audits(self) -> list[dict[str, object]]:
        return [json.loads(a["details"]) for a in self.broker.state.audit_events() if a["action"] == "voice.turn"]

    def test_answer_is_spoken_sentence_by_sentence_with_timings(self) -> None:
        r = self.loop("バックアップの暗号化方式は？").run_file(self.audio)
        self.assertEqual(r.status, "answered")
        self.assertEqual(r.sentences[0], OPENER_FOUND)  # fixed, so its audio can be ready in advance
        self.assertEqual(r.sentences[1], "「バックアップ方針」に、次のように書かれています。")
        self.assertIn("バックアップはAES-256-GCMで暗号化する。", r.sentences)
        self.assertEqual(len(self.chunks), len(r.sentences))
        t = r.timings_ms
        self.assertLess(t["asr_ms"], t["first_audio_ms"])
        self.assertLess(t["first_audio_ms"], t["first_content_ms"])  # opener first, then the note content
        # One clock tick (100 ms) per chunk: the opener and the title introduction come before the content.
        self.assertAlmostEqual(t["first_content_ms"] - t["first_audio_ms"], 200.0, places=3)
        self.assertLess(t["first_content_ms"], t["total_ms"])
        self.assertEqual(self.states, ["transcribing", "thinking", "speaking", "idle"])
        self.assertTrue(self.audio.exists())  # the chosen file is never moved or deleted
        nothing = self.loop("火星の天気は？").run_file(self.audio)
        self.assertEqual(nothing.status, "unknown")
        self.assertNotIn("first_content_ms", nothing.timings_ms)  # no note content was spoken

    def test_only_note_body_sentences_count_as_content(self) -> None:
        related = Related("d1", "旅行メモ", "c", "h", "抜粋")
        unknown = RecallResult("q", "unknown", (), 0, (), 0.0, (related,))
        self.assertEqual([c for _s, c in compose_reply_parts(unknown)], [False, False])  # related title is not content
        ev = Evidence("d2", "バックアップ方針", "c", "h", "一文目。二文目。", 1.0, ("flagged",))
        grounded = RecallResult("q", "grounded", (ev,), 0, (), 1.0)
        self.assertEqual([c for _s, c in compose_reply_parts(grounded)], [False, False, True, True, False])
        self.assertEqual(compose_reply(grounded), [s for s, _c in compose_reply_parts(grounded)])

    def test_transcript_is_not_kept_unless_opted_in(self) -> None:
        r = self.loop("ジムは何曜日？").run_file(self.audio)
        self.assertEqual(r.transcript, "ジムは何曜日？")  # shown to the owner, not stored
        self.assertNotIn("ジム", self.logged_query(r.query_id))
        self.assertNotIn("ジム", json.dumps(self.voice_audits(), ensure_ascii=False))
        kept = self.loop("ジムは何曜日？", VoiceConfig(transcript_opt_in=True)).run_file(self.audio)
        self.assertEqual(self.logged_query(kept.query_id), "ジムは何曜日？")

    def test_a_spoken_command_is_only_searched_never_executed(self) -> None:
        r = self.loop("ジムのノートを削除して").run_file(self.audio)
        self.assertIn(r.status, ("answered", "unknown"))
        row = self.broker.state.get(self.gym)
        assert row is not None
        self.assertEqual(row.status, "approved")
        actions = {a["action"] for a in self.broker.state.audit_events()}
        self.assertNotIn("memory.forget", actions)

    def test_private_note_is_not_read_aloud_or_mentioned(self) -> None:
        r = self.loop("猫の名前は？").run_file(self.audio)
        self.assertEqual(r.status, "unknown")
        spoken = "".join(r.sentences)
        self.assertNotIn("ミケ", spoken)
        self.assertNotIn("猫の名前", spoken)
        self.assertNotIn("公開範囲", spoken)  # withheld matches are not announced aloud

    def test_stop_between_sentences(self) -> None:
        token = CancelToken()
        loop = self.loop("バックアップの暗号化方式は？")

        def sink(chunk: bytes) -> None:
            self.chunks.append(chunk)
            token.cancel()  # the owner presses stop while the first sentence plays

        loop.sink = sink
        r = loop.run_file(self.audio, token)
        self.assertEqual(r.status, "cancelled")
        self.assertEqual(len(r.sentences), 1)
        self.assertEqual(self.states[-1], "stopped")
        cancelled_first = CancelToken()
        cancelled_first.cancel()
        self.assertEqual(self.loop("x").run_file(self.audio, cancelled_first).status, "cancelled")

    def test_silence_does_not_search(self) -> None:
        before = len(self.broker.state.query("SELECT query_id FROM recall_queries"))
        r = self.loop("   ").run_file(self.audio)
        self.assertEqual(r.status, "no_speech")
        self.assertEqual(len(self.broker.state.query("SELECT query_id FROM recall_queries")), before)

    def test_microphone_and_cloud_asr_are_refused_even_with_an_approval(self) -> None:
        loop = self.loop("x")
        with self.assertRaises(PolicyDenied):
            loop.run_microphone(None)
        for action in ("voice.microphone", "voice.cloud_asr"):
            with self.subTest(action=action), self.assertRaises(PolicyDenied):
                self.owner.approve(ActionProposal(action, "push_to_talk"))

    def test_every_reply_opens_with_a_prewarmed_fixed_phrase(self) -> None:
        calls: list[str] = []

        class CountingTTS(MockTTS):
            def synthesize(self, text: str, voice_id: str, style: str = "normal",
                           output_format: str = "wav") -> list[bytes]:
                calls.append(text)
                return super().synthesize(text, voice_id, style, output_format)

        cached = PhraseCacheTTS(CountingTTS(), FIXED_PHRASES)
        warm = self.loop("x")
        self.assertEqual(warm.prewarm(), 0)  # a plain adapter has nothing to prewarm
        warm.tts = cached
        self.assertEqual(warm.prewarm(), len(FIXED_PHRASES))
        calls.clear()
        for question, opener in (("バックアップの暗号化方式は？", OPENER_FOUND), ("火星の天気は？", OPENER_NOT_FOUND)):
            loop = self.loop(question)
            loop.tts = cached
            r = loop.run_file(self.audio)
            self.assertEqual(r.sentences[0], opener)
            self.assertNotIn(opener, calls)  # the first sentence came from the cache, not the engine
        self.assertEqual(cached.hits, 2)

    def test_scope_must_match_the_spoken_output_setting(self) -> None:
        with self.assertRaises(ValueError):
            VoiceLoop(Recall(self.broker, max_sensitivity="private"), MockASR(), MockTTS(), self.chunks.append)


if __name__ == "__main__":
    unittest.main()
