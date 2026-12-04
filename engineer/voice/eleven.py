"""ElevenLabs text to speech (online, paid, the most natural-sounding option).

Uses the REST API directly (stdlib only):
  POST https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream   header: xi-api-key
  GET  https://api.elevenlabs.io/v2/voices?search=...                  to resolve a voice by name

Audio is requested as MP3 (available on every plan) and decoded locally.
Every rendered line is cached on disk, so repeated calls ("Box box, box box.")
are only paid for once, across sessions too.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

API = "https://api.elevenlabs.io"
CACHE_DIR = Path(__file__).resolve().parents[2] / "cache" / "elevenlabs"
MAX_CACHE_FILES = 3000


# IDs of ElevenLabs' default (premade) voices, so a voice can be chosen by name even with a
# restricted API key that isn't allowed to list voices (missing the "Voices: Read" permission).
KNOWN_VOICES = {
    "george": "JBFqnCBsd6RMkjVDRZzb",
    "daniel": "onwK4e9ZLuTAKqWW03F9",
    "brian": "nPczCjzI2devNBz1zQrb",
    "bill": "pqHfZKP75CvOlQylNhV4",
    "charlie": "IKne3meq5aSn9XLyUdCD",
}


class ElevenLabsError(RuntimeError):
    def __init__(self, msg: str, status: int | None = None, reason: str | None = None):
        super().__init__(msg)
        self.status, self.reason = status, reason


def _explain(status: int, body: str) -> tuple[str, str | None]:
    """Turn an API error body into a short human message."""
    try:
        d = json.loads(body).get("detail", {})
    except (ValueError, AttributeError):
        d = {}
    d = d if isinstance(d, dict) else {}
    reason = d.get("status") or d.get("code")
    msg = d.get("message") or body[:200]
    if reason == "missing_permissions":
        perm = re.search(r"permission (\w+)", msg)
        need = perm.group(1) if perm else "a permission"
        nice = {"voices_read": "Voices: Read", "text_to_speech": "Text to Speech"}.get(need, need)
        msg = (f"your ElevenLabs API key doesn't have the '{nice}' permission. Edit the key at "
               f"elevenlabs.io > Developers > API Keys and enable it")
    elif status == 401:
        msg = f"ElevenLabs rejected the API key ({msg})"
    elif reason == "quota_exceeded" or status == 402:
        msg = "ElevenLabs credits are used up for this billing period"
    return msg, reason


class ElevenLabsTTS:
    def __init__(self, voice: str = "George", model: str = "eleven_flash_v2_5", api_key: str | None = None,
                 stability: float = 0.55, similarity: float = 0.75, style: float = 0.0, speed: float = 1.05,
                 output_format: str = "mp3_44100_128", timeout: float = 6.0, cache: bool = True):
        self.api_key = api_key or os.environ.get("ELEVENLABS_API_KEY")
        if not self.api_key:
            raise ElevenLabsError("ELEVENLABS_API_KEY is not set")
        self.model = model
        self.settings = {"stability": stability, "similarity_boost": similarity, "style": style,
                         "use_speaker_boost": True, "speed": speed}
        self.output_format = output_format
        self.timeout = timeout
        self.cache = cache
        self._voice_query = voice
        self.voice_id: str | None = voice if re.fullmatch(r"[A-Za-z0-9]{20}", voice or "") else None
        self.voice_name: str | None = None
        self.disabled_until = 0.0     # circuit breaker after auth/quota errors

    # ------------------------------------------------------------------ http
    def _request(self, method: str, path: str, body: dict | None = None, query: dict | None = None) -> bytes:
        url = API + path + ("?" + urllib.parse.urlencode(query, doseq=True) if query else "")
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method,
                                     headers={"xi-api-key": self.api_key, "Content-Type": "application/json",
                                              "Accept": "*/*"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            msg, reason = _explain(e.code, e.read()[:600].decode("utf-8", "replace"))
            speech = "/text-to-speech/" in path
            if speech and e.code in (401, 402, 403, 429):
                # can't speak (bad key, no credits, rate limited): stop trying for a while so every
                # call doesn't pay a round trip before falling back. A failed voice *listing* doesn't count.
                self.disabled_until = time.monotonic() + (60 if e.code == 429 else 600)
            raise ElevenLabsError(msg, e.code, reason) from e

    def list_voices(self, search: str | None = None, page_size: int = 100) -> list[dict]:
        q = {"page_size": page_size}
        if search:
            q["search"] = search
        return json.loads(self._request("GET", "/v2/voices", query=q)).get("voices", [])

    def resolve_voice(self) -> str:
        if self.voice_id:
            return self.voice_id
        try:
            voices = self.list_voices(self._voice_query)
        except ElevenLabsError as e:
            known = KNOWN_VOICES.get((self._voice_query or "").lower())
            if e.reason == "missing_permissions" and known:
                self.voice_id, self.voice_name = known, self._voice_query
                return known
            if e.reason == "missing_permissions":
                raise ElevenLabsError(f"{e}. Or set eleven_voice to a voice_id (copy it from the voice's page "
                                      f"on elevenlabs.io)", e.status, e.reason) from e
            raise
        want = (self._voice_query or "").lower().strip()
        # names look like "Daniel - Steady Broadcaster"; match the full name or the part before " - "
        exact = [v for v in voices if want in (v.get("name", "").lower(), v.get("name", "").split(" - ")[0].strip().lower())]
        pick = (exact or voices or self.list_voices())[:1]
        if not pick:
            raise ElevenLabsError("no voices available on this account")
        self.voice_id = pick[0]["voice_id"]
        self.voice_name = pick[0].get("name", "").split(" - ")[0].strip() or None
        if not exact:
            print(f"[tts] ElevenLabs voice '{self._voice_query}' not found, using '{self.voice_name}'")
        return self.voice_id

    # ------------------------------------------------------------------ synth
    def _cache_path(self, text: str) -> Path:
        key = json.dumps([self.voice_id, self.model, self.settings, self.output_format, text], sort_keys=True)
        return CACHE_DIR / (hashlib.sha1(key.encode()).hexdigest() + ".mp3")

    def fetch(self, text: str) -> bytes:
        if time.monotonic() < self.disabled_until:
            raise ElevenLabsError("temporarily disabled after an auth/quota error")
        vid = self.resolve_voice()
        path = self._cache_path(text)
        if self.cache and path.exists():
            return path.read_bytes()
        body = {"text": text, "model_id": self.model, "voice_settings": self.settings}
        try:
            data = self._request("POST", f"/v1/text-to-speech/{vid}/stream", body,
                                 {"output_format": self.output_format})
        except (urllib.error.URLError, TimeoutError, OSError):
            data = self._request("POST", f"/v1/text-to-speech/{vid}/stream", body,
                                 {"output_format": self.output_format})   # one retry on a network blip
        if not data:
            raise ElevenLabsError("empty audio response")
        if self.cache:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            self._prune()
        return data

    def synth(self, text: str) -> tuple[np.ndarray, int]:
        import soundfile as sf
        audio, sr = sf.read(io.BytesIO(self.fetch(text)), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        return audio, sr

    def _prune(self) -> None:
        files = sorted(CACHE_DIR.glob("*.mp3"), key=lambda p: p.stat().st_mtime)
        for p in files[:-MAX_CACHE_FILES]:
            try:
                p.unlink()
            except OSError:
                pass
