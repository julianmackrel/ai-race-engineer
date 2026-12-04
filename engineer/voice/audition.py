"""Compare engineer voices: python -m engineer --audition [voice ...] [--save DIR]"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

import os

from .tts import EdgeTTS, SapiTTS, Speaker, sentences

# Premade ElevenLabs voices that suit a pit wall (used when ELEVENLABS_API_KEY is set).
ELEVEN_SHORTLIST = ["eleven:George", "eleven:Daniel", "eleven:Brian", "eleven:Bill"]

SHORTLIST = [
    "en-GB-RyanNeural", "en-GB-ThomasNeural", "en-IE-ConnorNeural",
    "en-US-AndrewNeural", "en-US-ChristopherNeural", "en-GB-SoniaNeural", "en-GB-LibbyNeural",
]

# One transmission of each kind the engineer makes: lap report, coaching, urgent call.
SCRIPT = [
    "1 32 point 4. Gap ahead point eight, you took three tenths. Energy 61 percent, plus 1.2 laps.",
    "Lost two tenths in turn 6, you braked about 15 metres early.",
    "Undercut's on. Fresh tyres are worth about four tenths a lap, gap to Okafor is point three. Box this lap.",
    "For the stop, set virtual energy to 86 percent. Four tyres.",
    "Safety car, safety car. Keep the delta positive.",
    "Box box, box box. Box this lap.",
]


def _render(sp: Speaker, eng, text: str) -> tuple[np.ndarray, int, float]:
    t0 = time.time()
    chunks = sentences(text)
    outs, sr, first = [], 24000, None
    for i, c in enumerate(chunks):
        audio, sr = eng.synth(c)
        if first is None:
            first = time.time() - t0
        y = sp.render(audio, sr, head=i == 0, tail=i == len(chunks) - 1)
        outs += [y, np.zeros(int(sr * sp.gap_s), np.float32)]
    return np.concatenate(outs), sr, first


def audition(cfg: dict, voices: list[str] | None = None, save_dir: Path | None = None) -> None:
    import sounddevice as sd
    import soundfile as sf
    if not voices:
        voices = SHORTLIST + ["sapi:David"]
        if os.environ.get("ELEVENLABS_API_KEY"):
            voices = ELEVEN_SHORTLIST + voices
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
    for v in voices:
        if v.startswith("sapi:"):
            eng = SapiTTS(v[5:], int(cfg.get("sapi_rate", 185)))
        elif v.startswith("eleven:"):
            from .eleven import ElevenLabsTTS
            name = v[7:]
            eng = ElevenLabsTTS(voice=name, model=cfg.get("eleven_model", "eleven_flash_v2_5"),
                                stability=float(cfg.get("eleven_stability", 0.55)),
                                similarity=float(cfg.get("eleven_similarity", 0.75)),
                                style=float(cfg.get("eleven_style", 0.0)), speed=float(cfg.get("eleven_speed", 1.05)))
            try:
                eng.resolve_voice()
            except Exception as e:
                print(f"{v:36s} unavailable: {e}")
                continue
            if eng.voice_name and eng.voice_name.lower() != name.lower() and eng.voice_id != name:
                print(f"{v:36s} not on your account (try --eleven-voices)")
                continue
        else:
            eng = EdgeTTS(v, cfg.get("edge_rate", "+10%"), cfg.get("edge_pitch", "+0Hz"))
        sp = Speaker(None, cfg)
        pieces, sr, firsts = [], 24000, []
        try:
            rendered = [_render(sp, eng, line) for line in SCRIPT]
        except Exception as e:
            print(f"{v:36s} unavailable right now ({type(e).__name__})")
            continue
        for y, sr, first in rendered:
            firsts.append(first)
            pieces += [y, np.zeros(int(sr * 0.7), np.float32)]
        audio = np.concatenate(pieces)
        print(f"{v:36s} first sentence ready in ~{np.mean(firsts):.1f}s")
        if save_dir:
            sf.write(save_dir / f"{v.replace(':', '-')}.wav", audio, sr)
        else:
            from .audio import play
            from .devices import resolve
            play(audio, sr, device=resolve(cfg.get("output_device"), "output"))
