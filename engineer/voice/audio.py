"""Thread-safe audio playback and recording.

sounddevice's convenience functions (sd.play / sd.stop / sd.rec / sd.wait) share one global
stream and aren't thread-safe: calling sd.stop() from the push-to-talk thread while the speaker
thread is inside sd.play() crashed PortAudio with an access violation mid-race. So:
  * every sound gets its own stream, opened/closed while holding one global lock
    (PortAudio's open/close isn't safe to call concurrently),
  * audio is written in short blocks, and an interrupt just sets an Event the writer checks,
  * nothing ever stops a stream from another thread.
"""
from __future__ import annotations

import threading

import numpy as np

_pa_lock = threading.Lock()
BLOCK_S = 0.04


def play(audio: np.ndarray, sr: int, device=None, stop: threading.Event | None = None) -> bool:
    """Play mono float32 audio, blocking. Returns False if interrupted via `stop`."""
    import sounddevice as sd
    audio = np.ascontiguousarray(audio, dtype=np.float32).reshape(-1, 1)
    with _pa_lock:
        st = sd.OutputStream(samplerate=sr, channels=1, dtype="float32", device=device)
        st.start()
    finished = True
    try:
        n = max(1, int(sr * BLOCK_S))
        for i in range(0, len(audio), n):
            if stop is not None and stop.is_set():
                finished = False
                break
            st.write(audio[i:i + n])
    finally:
        with _pa_lock:
            try:
                if finished:
                    st.stop()      # let the last block drain
                else:
                    st.abort()     # cut off now
            finally:
                st.close()
    return finished


def record(seconds: float, sr: int = 16000, device=None) -> np.ndarray:
    """Record mono float32 audio, blocking (used by the mic test)."""
    import sounddevice as sd
    with _pa_lock:
        st = sd.InputStream(samplerate=sr, channels=1, dtype="float32", device=device)
        st.start()
    try:
        data, _ = st.read(int(seconds * sr))
    finally:
        with _pa_lock:
            st.stop()
            st.close()
    return data[:, 0].copy()


def open_input(sr: int, device, callback):
    """Open and start a callback input stream (push-to-talk) under the PortAudio lock."""
    import sounddevice as sd
    with _pa_lock:
        st = sd.InputStream(samplerate=sr, channels=1, dtype="float32", callback=callback, device=device)
        st.start()
    return st


def close_stream(st) -> None:
    with _pa_lock:
        try:
            st.stop()
        finally:
            st.close()
