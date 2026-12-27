"""Two owner-chosen voices, switched instantly (also in the middle of a spoken reply)."""

from __future__ import annotations

import json
import shutil
import tempfile
import threading
import unittest
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, ClassVar

from jarvis.memory.broker import JarvisPaths, MemoryBroker
from jarvis.memory.recall import Recall
from jarvis.policy.broker import OwnerApprovalChannel, PolicyBroker
from jarvis.voice.adapters import MockASR
from jarvis.voice.loop import VoiceLoop
from jarvis.voice.voices import DEFAULT_CATALOG, SwitchingTTS, VoiceSelection
from jarvis.voice.voicevox import TTSUnavailable

REPO = Path(__file__).resolve().parents[2]
SPEAKERS = [
    {"name": "猫使ビィ", "speaker_uuid": "c20a2254-0349-4470-9fc8-e5c0f8cf3404", "styles": [{"name": "ノーマル", "id": 58}]},
    {"name": "Voidoll", "speaker_uuid": "0ebe2c7d-96f3-4f0e-a2e3-ae13fe27c403", "styles": [{"name": "ノーマル", "id": 89}]},
]


class _Engine(BaseHTTPRequestHandler):
    speakers: ClassVar[list[dict[str, Any]]] = SPEAKERS
    synth_speakers: ClassVar[list[str]] = []

    def do_GET(self) -> None:
        self._reply(json.dumps(self.speakers).encode(), "application/json")

    def do_POST(self) -> None:
        url = urllib.parse.urlparse(self.path)
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if url.path == "/audio_query":
            self._reply(b"{}", "application/json")
        else:
            self.synth_speakers.append(urllib.parse.parse_qs(url.query)["speaker"][0])
            self._reply(b"RIFF....WAVE", "audio/wav")

    def _reply(self, data: bytes, ctype: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: Any) -> None:
        pass


class VoiceSwitchingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis-voices-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.sel = VoiceSelection(REPO / DEFAULT_CATALOG, self.tmp / "active_voice.json")
        self.server = HTTPServer(("127.0.0.1", 0), _Engine)
        self.addCleanup(self.server.server_close)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.shutdown)
        _Engine.speakers, _Engine.synth_speakers = SPEAKERS, []
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def test_catalog_holds_the_two_chosen_voices_with_their_credits(self) -> None:
        self.assertEqual(self.sel.active().key, "nekotsuka_bi")  # default
        self.assertEqual(sorted(self.sel.credits()), ["VOICEVOX:Voidoll(CV:丹下桜)", "VOICEVOX:猫使ビィ"])
        with self.assertRaises(ValueError):
            self.sel.use("zundamon")  # not in the catalog: its terms were not checked

    def test_switch_takes_effect_from_the_next_sentence_of_a_running_reply(self) -> None:
        policy = PolicyBroker()
        owner = OwnerApprovalChannel(policy)
        broker = MemoryBroker(JarvisPaths(self.tmp / "j"), policy)
        self.addCleanup(broker.close)
        doc = broker.capture("バックアップはAES-256-GCMで暗号化する。鍵はscryptで導出する。", "バックアップ方針")
        packet = broker.stage(doc)
        broker.promote(packet, owner.approve(packet.proposal()))
        audio = self.tmp / "q.wav"
        audio.write_bytes(b"x")
        tts = SwitchingTTS(self.sel, base_url=self.url)

        def sink(chunk: bytes) -> None:
            if len(_Engine.synth_speakers) == 1:
                self.sel.use("voidoll")  # the owner switches while the first sentence plays

        loop = VoiceLoop(Recall(broker), MockASR({str(audio): "バックアップの暗号化方式は？"}), tts, sink)
        result = loop.run_file(audio)
        self.assertEqual(result.status, "answered")
        self.assertEqual(_Engine.synth_speakers[0], "58")
        self.assertTrue(all(s == "89" for s in _Engine.synth_speakers[1:]))
        self.assertGreater(len(_Engine.synth_speakers), 1)
        self.assertEqual(tts.credit, "VOICEVOX:Voidoll(CV:丹下桜)")

    def test_engine_with_a_different_speaker_list_is_refused(self) -> None:
        _Engine.speakers = [dict(SPEAKERS[0], styles=[{"name": "ノーマル", "id": 999}]), SPEAKERS[1]]
        with self.assertRaises(TTSUnavailable):
            SwitchingTTS(self.sel, base_url=self.url).synthesize("こんにちは")

    def test_corrupt_state_falls_back_to_the_default_voice(self) -> None:
        (self.tmp / "active_voice.json").write_text("{not json", encoding="utf-8")
        self.assertEqual(self.sel.active().key, "nekotsuka_bi")


if __name__ == "__main__":
    unittest.main()
