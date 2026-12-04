"""ElevenLabs backend against a local fake of the API (no key or network needed)."""
import io
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import soundfile as sf  # noqa: E402

from engineer.voice import eleven  # noqa: E402
from engineer.voice.tts import Speaker  # noqa: E402


def _mp3() -> bytes:
    sr = 22050
    t = np.arange(int(sr * 0.5)) / sr
    buf = io.BytesIO()
    sf.write(buf, (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), sr, format="MP3")
    return buf.getvalue()


MP3 = _mp3()


class Fake(BaseHTTPRequestHandler):
    requests: list = []
    mode = "ok"

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        Fake.requests.append(("GET", self.path, self.headers.get("xi-api-key")))
        voices = [{"voice_id": "JBFqnCBsd6RMkjVDRZzb", "name": "George"},
                  {"voice_id": "onwK4e9ZLuTAKqWW03F9", "name": "Daniel - Steady Broadcaster"}]
        if "search=Daniel" in self.path:
            voices = voices[1:]
        self._send(200, json.dumps({"voices": voices, "has_more": False}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Fake.requests.append(("POST", self.path, body))
        if Fake.mode == "quota":
            self._send(401, b'{"detail":{"status":"quota_exceeded"}}')
        else:
            self._send(200, MP3, "audio/mpeg")


@pytest.fixture
def api(tmp_path, monkeypatch):
    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(eleven, "API", f"http://127.0.0.1:{srv.server_port}")
    monkeypatch.setattr(eleven, "CACHE_DIR", tmp_path / "cache")
    Fake.requests, Fake.mode = [], "ok"
    yield
    srv.shutdown()


def test_resolves_voice_by_name_and_synthesises(api):
    tts = eleven.ElevenLabsTTS(voice="Daniel", api_key="k")
    audio, sr = tts.synth("Box box, box box.")
    assert tts.voice_id == "onwK4e9ZLuTAKqWW03F9"
    assert sr == 22050 and len(audio) > 5000 and audio.dtype == np.float32
    method, path, body = Fake.requests[-1]
    assert path.startswith("/v1/text-to-speech/onwK4e9ZLuTAKqWW03F9/stream")
    assert "output_format=mp3_44100_128" in path
    assert body["model_id"] == "eleven_flash_v2_5" and body["text"] == "Box box, box box."
    assert body["voice_settings"]["speed"] == 1.05
    assert Fake.requests[0][2] == "k"     # api key header


def test_disk_cache_means_repeats_are_free(api):
    tts = eleven.ElevenLabsTTS(voice="George", api_key="k")
    tts.synth("Copy, box this lap.")
    n = sum(1 for r in Fake.requests if r[0] == "POST")
    tts2 = eleven.ElevenLabsTTS(voice="George", api_key="k")   # a new session
    tts2.synth("Copy, box this lap.")
    assert sum(1 for r in Fake.requests if r[0] == "POST") == n


def test_quota_error_trips_breaker_and_speaker_falls_back(api):
    Fake.mode = "quota"
    tts = eleven.ElevenLabsTTS(voice="George", api_key="k")

    class Backup:
        calls = 0

        def synth(self, text):
            Backup.calls += 1
            return np.zeros(1000, np.float32), 22050

    sp = Speaker(tts, {"radio_fx": False}, [Backup()])
    assert sp._synth("Fuel's good.") is not None and Backup.calls == 1
    posts = sum(1 for r in Fake.requests if r[0] == "POST")
    assert sp._synth("Gap ahead point four.") is not None and Backup.calls == 2
    assert sum(1 for r in Fake.requests if r[0] == "POST") == posts, "breaker should skip the API after a 401"


def test_restricted_key_without_voices_read(api, monkeypatch):
    """A key that may speak but not list voices: known names still work, and the breaker stays off."""
    def deny(self):
        body = (b'{"detail":{"type":"authentication_error","code":"unauthorized","message":"The API key you used '
                b'is missing the permission voices_read to execute this operation.","status":"missing_permissions"}}')
        self._send(401, body)
    monkeypatch.setattr(Fake, "do_GET", deny)
    tts = eleven.ElevenLabsTTS(voice="George", api_key="k")
    audio, _ = tts.synth("Radio check.")
    assert tts.voice_id == eleven.KNOWN_VOICES["george"] and len(audio) > 0
    assert tts.disabled_until == 0.0
    other = eleven.ElevenLabsTTS(voice="SomeCustomVoice", api_key="k")
    with pytest.raises(eleven.ElevenLabsError) as e:
        other.synth("Radio check.")
    assert "Voices: Read" in str(e.value) and "voice_id" in str(e.value)


def test_missing_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    with pytest.raises(eleven.ElevenLabsError):
        eleven.ElevenLabsTTS(api_key=None)


def test_make_tts_falls_back_to_edge_without_key(monkeypatch):
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    from engineer.voice.tts import EdgeTTS, make_fallbacks, make_tts
    tts = make_tts({"tts": "elevenlabs"})
    assert isinstance(tts, EdgeTTS)
    assert [type(x).__name__ for x in make_fallbacks({}, object())] == ["EdgeTTS", "SapiTTS"]
