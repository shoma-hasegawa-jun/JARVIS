"""Local Japanese ASR through whisper.cpp (M5 step 3, docs/M5_VOICE_INSTALL_REQUEST_JP.md).

`WhisperCppASR` runs `whisper-cli.exe` (build b5454, locked in `config/asr-engine.lock.json`) on one
audio file. Default: whisper small q5_1 (fast); `accurate()`: kotoba-whisper v2.0 q5_0. Both models
are locked in `config/asr-model.lock.json`.

- Every locked engine file and the model are hash-checked when the adapter is created. Before each
  call the size and modification time of the executable, its DLLs and the model are compared with the
  values seen at that check; any change triggers a full re-hash, and a mismatch refuses the call.
  (Re-hashing the 538 MB model on every call would add about a second to each turn.)
- Only `whisper-cli.exe` is ever started (the archive also holds server, streaming and microphone
  tools; they are never run). It reads one file and prints text; it opens no network connection.
- Language is fixed to Japanese, timestamps and progress output are off, and the process runs with a
  timeout in a private temporary working directory under ./var.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

from jarvis.voice.adapters import Transcript, VoiceDisabled

DEFAULT_ENGINE_DIR = Path("var/voice/whisper.cpp-b5454")
DEFAULT_ENGINE_LOCK = Path("config/asr-engine.lock.json")
DEFAULT_MODEL_LOCK = Path("config/asr-model.lock.json")
DEFAULT_TIMEOUT_S = 120.0
DEFAULT_THREADS = 8  # fastest on this PC (i7-1355U, 2026-11-18): 8 and 10 equal, 4 about 20% slower
# Owner decision 2026-11-18 (「速いsmallを標準に」): the default is the fast profile, whisper small q5_1,
# greedy, short window for short WAV. accurate() keeps kotoba-whisper v2.0 (beam 5, full window).
DEFAULT_BEAM = 1  # 1 = greedy decoding (whisper.cpp itself defaults to 5)
DEFAULT_AUDIO_CTX = -1  # AUTO_AUDIO_CTX; 0 = full 30 s window, 768 covers about 15 s
AUTO_AUDIO_CTX = -1  # 768 for WAV audio up to SHORT_AUDIO_S, else the full window (never cuts speech)
SHORT_AUDIO_S = 14.0
FAST_MODEL = Path("var/models/whisper.cpp-ggml/ggml-small-q5_1.bin")
ACCURATE_MODEL = Path("var/models/kotoba-whisper-v2.0-ggml/ggml-kotoba-whisper-v2.0-q5_0.bin")


def wav_seconds(path: Path) -> float | None:
    """Duration of a WAV file, or None if it is not a readable WAV."""
    try:
        with wave.open(str(path)) as w:
            seconds: float = w.getnframes() / float(w.getframerate())
            return seconds
    except (wave.Error, EOFError, OSError):
        return None


def choose_audio_ctx(path: Path, setting: int) -> int:
    if setting != AUTO_AUDIO_CTX:
        return setting
    seconds = wav_seconds(path)
    return 768 if seconds is not None and seconds <= SHORT_AUDIO_S else 0
EXE = "Release/whisper-cli.exe"


class ASRUnavailable(VoiceDisabled):
    """The engine or model is missing, does not match its lock, or failed."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _stat(path: Path) -> tuple[int, int]:
    st = path.stat()
    return st.st_size, st.st_mtime_ns


class WhisperCppASR:
    name = "whisper.cpp-b5454/kotoba-whisper-v2.0-q5_0"

    def __init__(self, engine_dir: Path = DEFAULT_ENGINE_DIR, engine_lock: Path = DEFAULT_ENGINE_LOCK,
                 model_lock: Path = DEFAULT_MODEL_LOCK, *, threads: int = DEFAULT_THREADS,
                 timeout_s: float = DEFAULT_TIMEOUT_S, work_root: Path = Path("var/voice/tmp"),
                 beam_size: int = DEFAULT_BEAM, audio_ctx: int = DEFAULT_AUDIO_CTX,
                 model_path: Path | None = None) -> None:
        self.threads = max(1, min(int(threads), os.cpu_count() or 1))
        self.beam_size = max(1, int(beam_size))
        self.audio_ctx = int(audio_ctx) if int(audio_ctx) == AUTO_AUDIO_CTX else max(0, int(audio_ctx))
        self.timeout_s = timeout_s
        self.work_root = work_root
        try:
            engine = json.loads(engine_lock.read_text(encoding="utf-8"))
            model = json.loads(model_lock.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ASRUnavailable(f"ASR lock files unreadable: {exc}") from exc
        # The executable and every DLL it may load are checked; the other tools in the archive are not used.
        self._checked: dict[Path, tuple[str, int]] = {}
        for rel, meta in engine["files"].items():
            if rel == EXE or rel.lower().endswith(".dll"):
                self._checked[engine_dir / rel] = (meta["sha256"], meta["size"])
        # The default model, or another one listed in the same lock (e.g. whisper small/medium).
        self.model = Path(model["model"]) if model_path is None else Path(model_path)
        mmeta = model["files"].get(self.model.as_posix())
        if mmeta is None:
            raise ASRUnavailable(f"model not in the lock: {self.model}")
        self.name = f"whisper.cpp-b5454/{self.model.stem.removeprefix('ggml-')}"
        self._checked[self.model] = (mmeta["sha256"], mmeta["size"])
        self.exe = engine_dir / EXE
        self._seen: dict[Path, tuple[int, int]] = {}
        self._verify_all()

    @classmethod
    def fast(cls, **kwargs: Any) -> WhisperCppASR:
        """The default: whisper small q5_1, greedy, short window for short WAV; about 2.2 s for a 5-s clip
        on this PC (ADR-0004), with more misrecognitions than kotoba-whisper."""
        kwargs.setdefault("model_path", FAST_MODEL)
        kwargs.setdefault("beam_size", 1)
        kwargs.setdefault("audio_ctx", AUTO_AUDIO_CTX)
        return cls(**kwargs)

    @classmethod
    def accurate(cls, **kwargs: Any) -> WhisperCppASR:
        """kotoba-whisper v2.0 q5_0, beam 5, full window: best names and terms, about 19 s for 5-s audio."""
        kwargs.setdefault("model_path", ACCURATE_MODEL)
        kwargs.setdefault("beam_size", 5)
        kwargs.setdefault("audio_ctx", 0)
        return cls(**kwargs)

    def _verify_all(self) -> None:
        seen = {}
        for path, (sha, size) in self._checked.items():
            if not path.is_file():
                raise ASRUnavailable(f"ASR file missing: {path}")
            if path.stat().st_size != size or _sha256(path) != sha:
                raise ASRUnavailable(f"ASR file does not match its lock: {path}")
            seen[path] = _stat(path)
        self._seen = seen

    def _verify_quick(self) -> None:
        try:
            changed = any(_stat(p) != s for p, s in self._seen.items())
        except OSError as exc:
            raise ASRUnavailable(f"ASR file missing: {exc}") from exc
        if changed:
            self._verify_all()

    def transcribe(self, audio_ref: str, language: str = "ja", privacy_tier: str = "private") -> Transcript:
        if language != "ja":
            raise ValueError("this adapter is configured for Japanese only")
        audio = Path(audio_ref).resolve()
        if not audio.is_file():
            raise ASRUnavailable(f"audio file not found: {audio_ref}")
        self._verify_quick()
        self.work_root.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="asr-", dir=self.work_root))
        cmd = [str(self.exe.resolve()), "-m", str(self.model.resolve()), "-f", str(audio), "-l", "ja",
               "-nt", "-np", "-t", str(self.threads), "-bs", str(self.beam_size),
               "-ac", str(choose_audio_ctx(audio, self.audio_ctx))]
        if self.beam_size == 1:
            cmd += ["-bo", "1"]
        flags: dict[str, Any] = {}
        if os.name == "nt":
            flags["creationflags"] = subprocess.CREATE_NO_WINDOW
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(cmd, cwd=work, capture_output=True, timeout=self.timeout_s, check=False,
                                  stdin=subprocess.DEVNULL, **flags)
        except subprocess.TimeoutExpired as exc:
            raise ASRUnavailable(f"ASR timed out after {self.timeout_s:.0f} s") from exc
        finally:
            shutil.rmtree(work, ignore_errors=True)
        latency_ms = (time.perf_counter() - t0) * 1000
        if proc.returncode != 0:
            tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()[-1:] or ["(no output)"]
            raise ASRUnavailable(f"ASR failed (exit {proc.returncode}): {tail[0][:200]}")
        text = " ".join(proc.stdout.decode("utf-8", "replace").split())
        return Transcript(text, self.name, latency_ms, None)
