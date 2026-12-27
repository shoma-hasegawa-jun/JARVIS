"""Owner CLI for local voices (M5).

    python -m jarvis.voice.cli voices                 # list voices, the active one and their credits
    python -m jarvis.voice.cli use voidoll            # switch now (a speaking turn changes at the next sentence)
    python -m jarvis.voice.cli engine-start           # start VOICEVOX on 127.0.0.1:50021 only
    python -m jarvis.voice.cli say "こんにちは" --out var/voice/out/hello.wav
    python -m jarvis.voice.cli engine-stop

The engine is always started bound to 127.0.0.1 with its mutable API disabled; its files are hash-checked
against config/tts-engine.lock.json first (run.exe and the DLLs and model files it loads).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from jarvis.voice.voices import SwitchingTTS, VoiceSelection
from jarvis.voice.voicevox import TTSUnavailable

ENGINE_DIR = Path("var/voice/voicevox-0.26.2")
ENGINE_LOCK = Path("config/tts-engine.lock.json")
PID_FILE = Path("var/voice/voicevox-engine.pid")
LOG_FILE = Path("var/voice/logs/voicevox-engine.log")
URL = "http://127.0.0.1:50021"


def _verify_engine() -> None:
    lock = json.loads(ENGINE_LOCK.read_text(encoding="utf-8"))
    for rel, meta in lock["files"].items():
        if not (rel.endswith((".exe", ".dll", ".pyd", ".vvm", ".bin")) or "/model/" in rel):
            continue
        path = ENGINE_DIR / rel
        h = hashlib.sha256()
        with path.open("rb") as fh:
            while chunk := fh.read(1 << 20):
                h.update(chunk)
        if path.stat().st_size != meta["size"] or h.hexdigest() != meta["sha256"]:
            raise SystemExit(f"refusing: engine file does not match the lock: {rel}")


def _reachable() -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"{URL}/version", timeout=2):
            return True
    except OSError:
        return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="jarvis.voice.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("voices")
    u = sub.add_parser("use")
    u.add_argument("voice")
    s = sub.add_parser("say")
    s.add_argument("text")
    s.add_argument("--out", type=Path, required=True, help="WAV file under ./var")
    sub.add_parser("engine-start")
    sub.add_parser("engine-stop")
    args = ap.parse_args(argv)
    sel = VoiceSelection()

    if args.cmd == "voices":
        active = sel.active().key
        for v in sel.voices.values():
            print(f"{'*' if v.key == active else ' '} {v.key:14} {v.character}（{v.style}）  credit: {v.credit}")
        return 0
    if args.cmd == "use":
        try:
            v = sel.use(args.voice)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"active voice: {v.character}  credit: {v.credit}")
        return 0
    if args.cmd == "say":
        out = args.out.resolve()
        if Path("var").resolve() not in out.parents:
            print("refusing: --out must be under ./var", file=sys.stderr)
            return 2
        tts = SwitchingTTS(sel)
        try:
            wav = tts.synthesize(args.text)[0]
        except TTSUnavailable as exc:
            print(f"error: {exc} (start it with engine-start)", file=sys.stderr)
            return 2
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(wav)
        print(f"{out}  ({len(wav)} bytes)  credit: {tts.credit}")
        return 0
    if args.cmd == "engine-start":
        if _reachable():
            print("engine already running on 127.0.0.1:50021")
            return 0
        _verify_engine()
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        with LOG_FILE.open("ab") as log:
            proc = subprocess.Popen(
                [str((ENGINE_DIR / "windows-cpu/run.exe").resolve()), "--host", "127.0.0.1", "--port", "50021",
                 "--disable_mutable_api", "--cors_policy_mode", "localapps", "--output_log_utf8"],
                stdout=log, stderr=log, stdin=subprocess.DEVNULL, creationflags=flags)
        PID_FILE.write_text(str(proc.pid), encoding="utf-8")
        for _ in range(120):
            if _reachable():
                print(f"engine running on 127.0.0.1:50021 (pid {proc.pid})")
                return 0
            if proc.poll() is not None:
                break
            time.sleep(1)
        print(f"error: engine did not start; see {LOG_FILE}", file=sys.stderr)
        return 2
    # engine-stop
    if not PID_FILE.exists():
        print("no engine started by this CLI")
        return 0
    pid = int(PID_FILE.read_text(encoding="utf-8"))
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, check=False)
    else:  # pragma: no cover
        os.kill(pid, 15)
    PID_FILE.unlink(missing_ok=True)
    print(f"engine stopped (pid {pid})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
