"""Text to speech backends + a speaker thread that plays radio calls.

Backends
* edge  - Microsoft neural voices (online, free, natural; ~1 s to synthesise)
* sapi  - built-in Windows voices (offline, instant, robotic)
* none  - print only
Synthesis is prefetched as soon as a call is queued, so by the time the
driver hits a straight the audio is usually ready.
"""
from __future__ import annotations

import asyncio
import io
import os
import queue
import re
import tempfile
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np

from . import fx


class EdgeTTS:
    def __init__(self, voice: str = "en-GB-RyanNeural", rate: str = "+10%", pitch: str = "+0Hz"):
        import edge_tts  # noqa: F401
        self.voice, self.rate, self.pitch = voice, rate, pitch
        self.timeout = 6.0

    def synth(self, text: str) -> tuple[np.ndarray, int]:
        import edge_tts
        import soundfile as sf

        async def go() -> bytes:
            buf = bytearray()
            comm = edge_tts.Communicate(text, self.voice, rate=self.rate, pitch=self.pitch)
            async for ch in comm.stream():
                if ch["type"] == "audio":
                    buf += ch["data"]
            return bytes(buf)

        async def bounded() -> bytes:
            # the service occasionally stalls without closing the socket
            return await asyncio.wait_for(go(), timeout=self.timeout)

        try:
            data = asyncio.run(bounded())
        except Exception:
            time.sleep(0.4)          # the service drops the odd request; one retry usually works
            data = asyncio.run(bounded())
        audio, sr = sf.read(io.BytesIO(data), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        return audio, sr


class SapiTTS:
    """Windows SAPI through COM (offline, instant). pyttsx3 hangs on repeated
    runAndWait() calls, so we drive SpVoice directly and render to a WAV file."""

    def __init__(self, voice: str | None = None, rate: int = 185):
        import win32com.client  # noqa: F401  (pywin32)
        self.voice_name = voice
        self.rate = max(-10, min(10, round((rate - 170) / 15)))   # words/min -> SAPI -10..10
        self._local = threading.local()

    def _voice(self):
        v = getattr(self._local, "voice", None)
        if v is None:
            import pythoncom
            import win32com.client
            pythoncom.CoInitialize()
            v = win32com.client.Dispatch("SAPI.SpVoice")
            v.Rate = self.rate
            if self.voice_name:
                for tok in v.GetVoices():
                    if self.voice_name.lower() in tok.GetDescription().lower():
                        v.Voice = tok
                        break
            self._local.voice = v
        return v

    def synth(self, text: str) -> tuple[np.ndarray, int]:
        import soundfile as sf
        import win32com.client
        v = self._voice()
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            stream = win32com.client.Dispatch("SAPI.SpFileStream")
            stream.Open(path, 3)          # SSFMCreateForWrite
            v.AudioOutputStream = stream
            v.Speak(text)
            stream.Close()
            audio, sr = sf.read(path, dtype="float32")
        finally:
            try:
                os.remove(path)
            except OSError:
                pass
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        return audio, sr


def make_tts(cfg: dict):
    kind = cfg.get("tts", "edge")
    if kind == "none":
        return None
    if kind == "elevenlabs":
        try:
            from .eleven import ElevenLabsTTS
            return ElevenLabsTTS(
                voice=cfg.get("eleven_voice", "George"), model=cfg.get("eleven_model", "eleven_flash_v2_5"),
                stability=float(cfg.get("eleven_stability", 0.55)),
                similarity=float(cfg.get("eleven_similarity", 0.75)),
                style=float(cfg.get("eleven_style", 0.0)), speed=float(cfg.get("eleven_speed", 1.05)))
        except Exception as e:
            print(f"[tts] ElevenLabs unavailable ({e}), using the Microsoft voice")
            kind = "edge"
    if kind == "edge":
        try:
            return EdgeTTS(cfg.get("edge_voice", "en-GB-RyanNeural"), cfg.get("edge_rate", "+10%"),
                           cfg.get("edge_pitch", "+0Hz"))
        except ImportError:
            print("[tts] edge-tts not installed, falling back to SAPI")
    return SapiTTS(cfg.get("sapi_voice"), int(cfg.get("sapi_rate", 185)))


def make_fallbacks(cfg: dict, primary) -> list:
    """Engines to try, in order, when the primary fails: Microsoft neural, then offline Windows."""
    out = []
    if primary is not None and not isinstance(primary, (EdgeTTS, SapiTTS)):
        try:
            out.append(EdgeTTS(cfg.get("edge_voice", "en-GB-RyanNeural"), cfg.get("edge_rate", "+10%"),
                               cfg.get("edge_pitch", "+0Hz")))
        except ImportError:
            pass
    if primary is not None and not isinstance(primary, SapiTTS):
        try:
            out.append(SapiTTS(cfg.get("sapi_voice"), int(cfg.get("sapi_rate", 185))))
        except Exception:
            pass
    return out


def sentences(text: str) -> list[str]:
    """Split a transmission into sentences so the first can play while the rest synthesise.
    Very short fragments ("Copy.") are kept with the next sentence to avoid choppy audio."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]
    out: list[str] = []
    carry = ""
    for p in parts:
        p = f"{carry} {p}".strip() if carry else p
        if len(p.split()) < 3 and p is not parts[-1]:
            carry = p
            continue
        carry = ""
        out.append(p)
    if carry:
        out.append(carry)
    return out or [text]


class Speaker:
    """Plays one radio call at a time on a background thread.

    Each call is split into sentences that are synthesised in parallel; playback
    starts as soon as the first sentence is ready. Raw (dry) audio is cached and
    the radio effect is applied at playback, so squelch and beep only happen at
    the start and end of a transmission."""

    def __init__(self, tts, cfg: dict, fallback=None):
        self.tts = tts
        self.fallbacks = list(fallback) if isinstance(fallback, (list, tuple)) else ([fallback] if fallback else [])
        self._warned: set[str] = set()
        self.fx_on = bool(cfg.get("radio_fx", True))
        self.fx_intensity = float(cfg.get("radio_fx_intensity", 1.0))
        self.beep = bool(cfg.get("radio_beep", True))
        self.gap_s = float(cfg.get("sentence_gap_s", 0.12))
        from .devices import resolve
        self.device = resolve(cfg.get("output_device"), "output")
        self.volume = float(cfg.get("volume", 1.0))
        self._cache: OrderedDict[str, Future] = OrderedDict()
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="tts")
        self._q: queue.Queue = queue.Queue()
        self.busy = False
        self._interrupted = threading.Event()
        self._stop_flag = threading.Event()
        self.on_done = None
        self.on_cut = None
        from collections import deque
        self._urgent: deque[str] = deque()
        threading.Thread(target=self._run, daemon=True, name="speaker").start()

    def _synth(self, text: str) -> tuple[np.ndarray, int] | None:
        for eng in [self.tts, *self.fallbacks]:
            if eng is None:
                continue
            try:
                return eng.synth(text)
            except Exception as e:  # network down, quota etc. -> try the next engine
                msg = f"{type(eng).__name__}: {e}"
                if msg not in self._warned:
                    self._warned.add(msg)
                    print(f"[tts] {msg} (falling back)")
        return None

    def _future(self, chunk: str) -> Future:
        with self._lock:
            fut = self._cache.get(chunk)
            if fut is None:
                fut = self._cache[chunk] = self._pool.submit(self._synth, chunk)
                while len(self._cache) > 96:
                    self._cache.popitem(last=False)
            else:
                self._cache.move_to_end(chunk)
            return fut

    def prefetch(self, text: str) -> None:
        if self.tts is None:
            return
        for chunk in sentences(text):
            self._future(chunk)

    def render(self, audio: np.ndarray, sr: int, head: bool, tail: bool) -> np.ndarray:
        if self.fx_on:
            audio = fx.radio(audio, sr, self.fx_intensity, beep=self.beep, head=head, tail=tail)
        return np.clip(audio * self.volume, -1.0, 1.0)

    def say(self, text: str) -> None:
        self.busy = True
        self.prefetch(text)
        self._q.put(text)

    def say_urgent(self, text: str) -> None:
        """Spotter calls: cut off whatever's playing and say this now. If an engineer call was
        cut short, `on_cut(text)` is called so the app can repeat it afterwards."""
        self.busy = True
        self.prefetch(text)
        self._urgent.append(text)
        self._interrupted.set()
        self._q.put(None)              # wake the speaker thread if it's idle

    def interrupt(self) -> None:
        # Only set a flag: the speaker thread stops its own stream within one 40 ms block.
        # (Stopping audio from another thread is what crashed PortAudio.)
        self._interrupted.set()

    def _speak(self, text: str, quick: bool = False) -> bool:
        """Play one transmission. Returns False if it was cut off."""
        from .audio import play
        chunks = sentences(text)
        for i, chunk in enumerate(chunks):
            if self._interrupted.is_set():
                return False
            res = self._future(chunk).result(timeout=15)
            if res is None:
                continue
            audio, sr = res
            if quick and self.fx_on:
                # spotter: radio filter and squelch, but no beep (it's a different voice on the channel)
                out = np.clip(fx.radio(audio, sr, self.fx_intensity, beep=False) * self.volume, -1, 1)
            else:
                out = self.render(audio, sr, head=i == 0, tail=i == len(chunks) - 1)
            if i < len(chunks) - 1:
                out = np.concatenate([out, np.zeros(int(sr * self.gap_s), np.float32)])
            if not play(out, sr, device=self.device, stop=self._interrupted):
                return False
        return True

    def _run(self) -> None:
        while not self._stop_flag.is_set():
            if self._urgent:
                text, urgent = self._urgent.popleft(), True
            else:
                text, urgent = self._q.get(), False
                if text is None:           # wake-up for an urgent call
                    continue
            self._interrupted.clear()
            try:
                done = self._speak(text, quick=urgent)
                if not done and not urgent and self._urgent and self.on_cut:
                    self.on_cut(text)      # cut off by the spotter, not by the driver
            except Exception as e:
                print(f"[tts] playback error: {e}")
            finally:
                self.busy = bool(self._urgent) or not self._q.empty()
                if self.on_done:
                    self.on_done()

    def blip(self, audio: np.ndarray, sr: int = 24000) -> None:
        """Play a short UI sound (PTT press/release) on its own stream, so it never cuts off
        or queues behind the engineer's speech."""
        def go():
            try:
                from .audio import play
                play(np.clip(audio * self.volume, -1.0, 1.0), sr, device=self.device)
            except Exception as e:
                print(f"[tts] sound effect failed: {e}")
        threading.Thread(target=go, daemon=True, name="blip").start()

    def set_output(self, name: str | None) -> None:
        """Switch output device; takes effect from the next transmission."""
        from .devices import resolve
        self.device = resolve(name, "output")

    def close(self) -> None:
        self._stop_flag.set()
        self._pool.shutdown(wait=False, cancel_futures=True)
