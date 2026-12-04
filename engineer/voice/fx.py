"""Make clean TTS sound like a pit-to-car radio: band-limited, a bit compressed,
with a hiss bed and a squelch at each end."""
from __future__ import annotations

import numpy as np


def _bandpass(x: np.ndarray, sr: int, lo: float, hi: float) -> np.ndarray:
    n = len(x)
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, 1 / sr)
    # soft shoulders so it doesn't ring
    mask = np.clip((freqs - lo * 0.7) / (lo * 0.3), 0, 1) * np.clip((hi * 1.25 - freqs) / (hi * 0.25), 0, 1)
    return np.fft.irfft(spec * mask, n).astype(np.float32)


def _squelch(sr: int, ms: float, rng: np.random.Generator) -> np.ndarray:
    n = int(sr * ms / 1000)
    env = np.linspace(1, 0, n) ** 2
    return (rng.standard_normal(n) * 0.25 * env).astype(np.float32)


def ptt_press(sr: int = 24000) -> np.ndarray:
    """Driver keys the mic: a quick rising two-tone chirp over a burst of squelch."""
    rng = np.random.default_rng(1)
    n = int(sr * 0.05)
    t = np.arange(n) / sr
    a = np.sin(2 * np.pi * 880 * t) * np.hanning(n)
    b = np.sin(2 * np.pi * 1320 * t) * np.hanning(n)
    chirp = np.concatenate([a, np.zeros(int(sr * 0.015)), b]) * 0.22
    sq = _bandpass(rng.standard_normal(len(chirp)).astype(np.float32), sr, 400, 3200)
    sq *= np.linspace(0.5, 0, len(sq)) * 0.08
    return (chirp + sq).astype(np.float32)


def ptt_release(sr: int = 24000) -> np.ndarray:
    """Driver lets go: a short squelch tail and a low click, like the channel closing."""
    rng = np.random.default_rng(2)
    tail = _squelch(sr, 120, rng) * 0.6
    n = int(sr * 0.012)
    click = (np.sin(2 * np.pi * 600 * np.arange(n) / sr) * np.linspace(1, 0, n) * 0.25).astype(np.float32)
    return np.concatenate([click, tail]).astype(np.float32)


def radio(x: np.ndarray, sr: int, intensity: float = 1.0, beep: bool = True, seed: int | None = None,
          head: bool = True, tail: bool = True) -> np.ndarray:
    """head/tail control the opening squelch (and beep) and closing squelch, so a
    transmission split into sentences only clicks at its start and end."""
    if len(x) == 0 or intensity <= 0:
        return x
    rng = np.random.default_rng(seed)
    x = x.astype(np.float32)
    peak = np.max(np.abs(x)) or 1.0
    x = x / peak
    y = _bandpass(x, sr, 320, 3300)
    drive = 1.0 + 2.5 * intensity
    y = np.tanh(y * drive) / np.tanh(drive)
    y = _bandpass(y, sr, 300, 3500)
    hiss = _bandpass(rng.standard_normal(len(y)).astype(np.float32), sr, 1000, 6000) * 0.02 * intensity
    y = y + hiss
    parts = []
    if beep and head:
        t = np.arange(int(sr * 0.07)) / sr
        parts.append((0.18 * np.sin(2 * np.pi * 1250 * t) * np.hanning(len(t))).astype(np.float32))
        parts.append(np.zeros(int(sr * 0.04), np.float32))
    if head:
        parts.append(_squelch(sr, 40, rng))
    parts.append(y)
    if tail:
        parts.append(_squelch(sr, 90, rng))
    out = np.concatenate(parts)
    return (out / (np.max(np.abs(out)) or 1.0) * 0.85).astype(np.float32)
