"""VOICEVOX adapter: local-only addresses, request shape against a stand-in local server, credit text."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, ClassVar

from jarvis.voice.voicevox import TTSUnavailable, VoicevoxTTS


class _FakeEngine(BaseHTTPRequestHandler):
    calls: ClassVar[list[tuple[str, dict[str, list[str]], bytes]]] = []

    def do_POST(self) -> None:
        url = urllib.parse.urlparse(self.path)
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.calls.append((url.path, urllib.parse.parse_qs(url.query), body))
        if url.path == "/audio_query":
            payload = json.dumps({"accent_phrases": [], "speedScale": 1.0}).encode()
            self._reply(payload, "application/json")
        elif url.path == "/synthesis":
            self._reply(b"RIFF....WAVEfake", "audio/wav")
        else:
            self.send_error(404)

    def _reply(self, data: bytes, ctype: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: Any) -> None:
        pass


class VoicevoxAdapterTests(unittest.TestCase):
    def test_only_this_computer_is_accepted(self) -> None:
        for url in ("http://192.168.1.10:50021", "http://example.com", "https://127.0.0.1:50021"):
            with self.subTest(url=url), self.assertRaises(TTSUnavailable):
                VoicevoxTTS(1, "四国めたん", base_url=url)

    def test_engine_not_running_is_reported(self) -> None:
        tts = VoicevoxTTS(1, "x", base_url="http://127.0.0.1:9", timeout_s=2)
        with self.assertRaises(TTSUnavailable):
            tts.synthesize("こんにちは")

    def test_query_then_synthesis_against_a_local_stand_in(self) -> None:
        server = HTTPServer(("127.0.0.1", 0), _FakeEngine)
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        _FakeEngine.calls = []
        tts = VoicevoxTTS(3, "ずんだもん", base_url=f"http://127.0.0.1:{server.server_port}")
        chunks = tts.synthesize("記憶にありました。")
        self.assertEqual(chunks, [b"RIFF....WAVEfake"])
        (p1, q1, _), (p2, q2, body2) = _FakeEngine.calls
        self.assertEqual((p1, q1["text"], q1["speaker"]), ("/audio_query", ["記憶にありました。"], ["3"]))
        self.assertEqual((p2, q2["speaker"]), ("/synthesis", ["3"]))
        self.assertEqual(json.loads(body2)["speedScale"], 1.0)  # the query is passed back unchanged
        self.assertEqual(tts.credit, "VOICEVOX:ずんだもん")


if __name__ == "__main__":
    unittest.main()
