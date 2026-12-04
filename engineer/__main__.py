"""python -m engineer [--sim lmu|f1|iracing|mock|auto] [options]"""
from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: Path | None) -> dict:
    cfg: dict = {}
    for p in (ROOT / "config.example.toml", path or ROOT / "config.toml"):
        if p and p.exists():
            with open(p, "rb") as f:
                data = tomllib.load(f)
            for section in data.values() if all(isinstance(v, dict) for v in data.values()) else [data]:
                cfg.update(section)
    return cfg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="engineer", description="AI race engineer for LMU, F1 25 and iRacing")
    ap.add_argument("--sim", help="lmu, f1, iracing, mock or auto (default from config)")
    ap.add_argument("--config", type=Path, help="config file (default config.toml)")
    ap.add_argument("--no-voice", action="store_true", help="text only: no TTS, no microphone")
    ap.add_argument("--tts", choices=["elevenlabs", "edge", "sapi", "none"])
    ap.add_argument("--verbosity", type=int, choices=[0, 1, 2, 3])
    ap.add_argument("--hud", action="store_true", help="print a telemetry line every second")
    ap.add_argument("--mock-speed", type=float, help="mock sim speed multiplier")
    ap.add_argument("--diagnose", action="store_true", help="check the sim connection and exit")
    ap.add_argument("--list-buttons", action="store_true", help="show wheel button numbers for push-to-talk")
    ap.add_argument("--say", help="speak one line through the radio voice and exit (test your audio)")
    ap.add_argument("--audition", nargs="*", metavar="VOICE",
                    help="play a sample radio exchange in each voice (default: a shortlist of good ones)")
    ap.add_argument("--save", type=Path, metavar="DIR", help="with --audition: write WAV files instead of playing")
    ap.add_argument("--voice", help="edge voice name, e.g. en-GB-ThomasNeural")
    ap.add_argument("--rate", help="edge speaking rate, e.g. +15%%")
    ap.add_argument("--pitch", help="edge pitch, e.g. -4Hz")
    ap.add_argument("--eleven-voices", nargs="?", const="", metavar="SEARCH",
                    help="list the ElevenLabs voices on your account (optionally filtered)")
    ap.add_argument("--fx", type=float, help="radio effect intensity (0 = clean, 1 = default, 1.6 = heavy)")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    if a.sim:
        cfg["sim"] = a.sim
    if a.tts:
        cfg["tts"] = a.tts
    if a.verbosity is not None:
        cfg["verbosity"] = a.verbosity
    if a.hud:
        cfg["hud"] = True
    if a.mock_speed:
        cfg["mock_speed"] = a.mock_speed
    if a.no_voice:
        cfg["tts"], cfg["ptt_type"] = "none", "none"

    if a.voice:
        cfg["edge_voice"] = a.voice
    if a.rate:
        cfg["edge_rate"] = a.rate
    if a.pitch:
        cfg["edge_pitch"] = a.pitch
    if a.fx is not None:
        cfg["radio_fx"], cfg["radio_fx_intensity"] = a.fx > 0, a.fx

    if a.eleven_voices is not None:
        from .voice.eleven import KNOWN_VOICES, ElevenLabsError, ElevenLabsTTS
        try:
            el = ElevenLabsTTS(api_key=None)
            voices = el.list_voices(a.eleven_voices or None)
        except ElevenLabsError as e:
            print(f"Can't list voices: {e}.")
            if e.reason == "missing_permissions":
                print("You can still use these default voices by name without that permission: "
                      + ", ".join(n.capitalize() for n in KNOWN_VOICES)
                      + "\nor any voice by its voice_id, e.g. --audition eleven:JBFqnCBsd6RMkjVDRZzb")
            return 1
        for v in voices:
            labels = v.get("labels") or {}
            desc = ", ".join(str(labels[k]) for k in ("gender", "accent", "age", "description", "use_case") if labels.get(k))
            print(f"{v['voice_id']}  {v.get('name', ''):24s} {desc}")
        return 0
    if a.audition is not None:
        from .voice.audition import audition
        audition(cfg, a.audition or None, a.save)
        return 0
    if a.list_buttons:
        from .voice.stt import list_buttons
        list_buttons()
        return 0
    if a.say:
        import time
        from .voice.tts import Speaker, make_fallbacks, make_tts
        tts = make_tts(cfg)
        sp = Speaker(tts, cfg, make_fallbacks(cfg, tts))
        sp.say(a.say)
        time.sleep(0.2)
        while sp.busy:
            time.sleep(0.1)
        return 0
    if a.diagnose:
        from .sims import make_source
        for name in ([cfg.get("sim")] if cfg.get("sim", "auto") != "auto" else ["lmu", "iracing", "f1"]):
            print(f"== {name}")
            try:
                print(make_source(name, cfg).diagnose())
            except Exception as e:
                print(f"error: {e}")
        return 0

    from .app import App
    app = App(cfg)
    app.setup_voice()
    app.start_typing()
    print("AI race engineer. Hold push-to-talk to speak, or type a message and press Enter. Ctrl+C to quit.")
    try:
        app.run()
    except KeyboardInterrupt:
        pass
    finally:
        app.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
