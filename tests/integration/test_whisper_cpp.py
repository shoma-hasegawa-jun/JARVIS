"""whisper.cpp adapter: lock checks without the engine; one real transcription when the engine is present."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
import unittest
import wave
from pathlib import Path

from jarvis.voice.whisper_cpp import (
    AUTO_AUDIO_CTX,
    DEFAULT_ENGINE_DIR,
    DEFAULT_ENGINE_LOCK,
    DEFAULT_MODEL_LOCK,
    EXE,
    ASRUnavailable,
    WhisperCppASR,
    choose_audio_ctx,
)

REPO = Path(__file__).resolve().parents[2]
SAMPLE = REPO / "var/voice/samples/sample_ja_speech.wav"


def _engine_present() -> bool:
    try:
        old = os.getcwd()
        os.chdir(REPO)
        try:
            WhisperCppASR()
        finally:
            os.chdir(old)
    except ASRUnavailable:
        return False
    return SAMPLE.is_file()


class LockTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis-asr-lock-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.engine = self.tmp / "engine"
        (self.engine / "Release").mkdir(parents=True)
        self.files = {EXE: b"fake exe", "Release/whisper.dll": b"fake dll", "Release/whisper-server.exe": b"unused"}
        for rel, data in self.files.items():
            (self.engine / rel).write_bytes(data)
        self.model = self.tmp / "model.bin"
        self.model.write_bytes(b"fake model")
        lock = {"files": {rel: {"size": len(d), "sha256": hashlib.sha256(d).hexdigest()} for rel, d in self.files.items()}}
        self.engine_lock = self.tmp / "engine.lock.json"
        self.engine_lock.write_text(json.dumps(lock), encoding="utf-8")
        mlock = {"model": self.model.as_posix(), "files": {self.model.as_posix(): {
            "size": 10, "sha256": hashlib.sha256(b"fake model").hexdigest()}}}
        self.model_lock = self.tmp / "model.lock.json"
        self.model_lock.write_text(json.dumps(mlock), encoding="utf-8")

    def asr(self) -> WhisperCppASR:
        return WhisperCppASR(self.engine, self.engine_lock, self.model_lock, work_root=self.tmp / "work")

    def test_matching_files_are_accepted_and_unused_tools_are_not_checked(self) -> None:
        (self.engine / "Release/whisper-server.exe").write_bytes(b"changed but never run")
        self.asr()

    def test_tampered_dll_or_model_is_refused(self) -> None:
        for path in (self.engine / "Release/whisper.dll", self.model):
            with self.subTest(path=path.name):
                original = path.read_bytes()
                path.write_bytes(b"tampered!!")
                with self.assertRaises(ASRUnavailable):
                    self.asr()
                path.write_bytes(original)

    def test_change_after_start_is_caught_before_the_next_call(self) -> None:
        asr = self.asr()
        audio = self.tmp / "a.wav"
        audio.write_bytes(b"x")
        time.sleep(0.01)
        self.model.write_bytes(b"evil model")  # same size, different content and mtime
        with self.assertRaises(ASRUnavailable):
            asr.transcribe(str(audio))

    def test_other_languages_and_missing_files_are_refused(self) -> None:
        asr = self.asr()
        with self.assertRaises(ValueError):
            asr.transcribe("a.wav", language="en")
        with self.assertRaises(ASRUnavailable):
            asr.transcribe(str(self.tmp / "missing.wav"))


def _wav(path: Path, seconds: float) -> Path:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(bytes(2) * int(16000 * seconds))
    return path


class AudioWindowTests(unittest.TestCase):
    def test_short_window_only_for_short_wav(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="jarvis-asr-ctx-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        self.assertEqual(choose_audio_ctx(_wav(tmp / "a.wav", 5), AUTO_AUDIO_CTX), 768)
        self.assertEqual(choose_audio_ctx(_wav(tmp / "b.wav", 20), AUTO_AUDIO_CTX), 0)  # never cut longer speech
        (tmp / "c.mp3").write_bytes(b"not a wav")
        self.assertEqual(choose_audio_ctx(tmp / "c.mp3", AUTO_AUDIO_CTX), 0)
        self.assertEqual(choose_audio_ctx(tmp / "a.wav", 0), 0)  # an explicit setting is kept

    def test_model_outside_the_lock_is_refused(self) -> None:
        old = os.getcwd()
        os.chdir(REPO)
        try:
            with self.assertRaises(ASRUnavailable):
                WhisperCppASR(model_path=Path("var/models/unknown.bin"))
        finally:
            os.chdir(old)


@unittest.skipUnless(_engine_present(), "whisper.cpp engine, model or sample not installed")
class RealEngineTests(unittest.TestCase):
    def test_japanese_clip_is_transcribed_locally(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="jarvis-asr-real-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        clip = tmp / "clip.wav"
        with wave.open(str(SAMPLE)) as src, wave.open(str(clip), "wb") as dst:
            dst.setnchannels(1)
            dst.setsampwidth(2)
            dst.setframerate(src.getframerate())
            dst.writeframes(src.readframes(src.getframerate() * 5))  # first 5 seconds
        asr = WhisperCppASR.accurate(engine_dir=REPO / DEFAULT_ENGINE_DIR, engine_lock=REPO / DEFAULT_ENGINE_LOCK,
                                     model_lock=REPO / DEFAULT_MODEL_LOCK, work_root=tmp / "work",
                                     beam_size=1, audio_ctx=768)  # kotoba-whisper hears "NLP" correctly
        old = os.getcwd()
        os.chdir(REPO)  # the model path in the lock is relative to the repository
        try:
            out = asr.transcribe(str(clip))
        finally:
            os.chdir(old)
        self.assertIn("NLP", out.text)  # the sample opens with a talk about NLP
        self.assertGreater(out.latency_ms, 0)
        self.assertFalse((tmp / "work").exists() and any((tmp / "work").iterdir()))  # no files left behind

    def test_fast_profile_uses_the_small_model(self) -> None:
        old = os.getcwd()
        os.chdir(REPO)
        try:
            clip = Path("var/voice/clips/clip_090s_05s.wav")
            if not clip.is_file():
                self.skipTest("clips not generated")
            asr = WhisperCppASR()  # the default is the fast profile (owner decision 2026-11-18)
            self.assertIn("small", asr.name)
            self.assertEqual((asr.beam_size, asr.audio_ctx), (1, -1))
            out = asr.transcribe(str(clip))
        finally:
            os.chdir(old)
        self.assertIn("RLHF", out.text.upper())  # "最近 RLHF みたいな言葉が…"


if __name__ == "__main__":
    unittest.main()
