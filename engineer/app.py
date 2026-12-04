"""Main loop: poll the sim, run the engineer, manage the radio and the driver's voice."""
from __future__ import annotations

import datetime as dt
import os
import queue
import sys
import threading
import time
from pathlib import Path

from .brain import Brain
from .calls import CRITICAL, Engineer, RadioCall
from .coach import Coach
from .radio import RadioQueue
from .spotter import PHRASES as SPOTTER_PHRASES, Spotter
from .sims import autodetect, make_source
from .tracker import Tracker

ROOT = Path(__file__).resolve().parent.parent


def _ts() -> str:
    return dt.datetime.now().strftime("%H:%M:%S")


_crash_file = None


def enable_crash_log() -> None:
    """If the process dies in native code (audio driver, GPU), write the Python stack of every
    thread to logs/crash.log so we can see what it was doing."""
    global _crash_file
    import faulthandler
    if _crash_file is None:
        (ROOT / "logs").mkdir(exist_ok=True)
        _crash_file = open(ROOT / "logs" / "crash.log", "a", encoding="utf-8")
        _crash_file.write(f"\n=== session started {dt.datetime.now():%Y-%m-%d %H:%M:%S}\n")
        _crash_file.flush()
        faulthandler.enable(file=_crash_file, all_threads=True)


class App:
    def __init__(self, cfg: dict, on_line=None):
        enable_crash_log()
        self.cfg = cfg
        # on_line(kind, text): kind is "ENG", "YOU", "info" or "hud". Default prints to the console.
        self.on_line = on_line
        self.tracker = Tracker()
        self.coach = Coach()
        self.engineer = Engineer(cfg, self.coach)
        self.radio = RadioQueue(min_gap=float(cfg.get("min_gap_s", 2.5)))
        self.spotter = Spotter(bool(cfg.get("spotter", True)))
        self._on_air: RadioCall | None = None
        self._map_said = ""
        self.brain = Brain(self.engineer, self.tracker, self.coach, cfg)
        self.driver_q: queue.Queue[str] = queue.Queue()
        self.speaker = None
        self.stt = None
        self.ptt = None
        self.source = None
        self._stop = threading.Event()
        self._log_lock = threading.Lock()
        self._errors_seen: set[str] = set()
        self.snap = None
        log_dir = ROOT / "logs"
        log_dir.mkdir(exist_ok=True)
        self.log = open(log_dir / f"radio-{dt.datetime.now():%Y%m%d-%H%M%S}.log", "a", encoding="utf-8")

    # ------------------------------------------------------------- setup
    def setup_voice(self) -> None:
        cfg = self.cfg
        if cfg.get("tts", "edge") != "none":
            from .voice.tts import Speaker, make_fallbacks, make_tts
            tts = make_tts(cfg)
            self.speaker = Speaker(tts, cfg, make_fallbacks(cfg, tts))
            self.speaker.on_done = self.radio.mark_done
            self.speaker.on_cut = self._requeue_cut
            if self.spotter.enabled:
                for phrase in SPOTTER_PHRASES:      # synthesise now so spotter calls play instantly
                    self.speaker.prefetch(phrase)
        if cfg.get("stt", "whisper") == "whisper" and cfg.get("ptt_type", "key") != "none":
            def load():
                try:
                    from .voice.stt import WhisperSTT
                    self.stt = WhisperSTT(cfg.get("whisper_model", "small.en"))
                    self.say_console(f"speech recognition ready ({self.stt.device})" + (f" - {self.stt.note}" if self.stt.note else ""))
                except Exception as e:
                    self.say_console(f"speech recognition unavailable: {e}. Type to talk instead.")
            threading.Thread(target=load, daemon=True).start()
            try:
                from .voice.stt import PushToTalk
                self.ptt = PushToTalk(cfg, self._on_audio, self._on_ptt_press)
                what = cfg.get("ptt_key", "caps lock") if cfg.get("ptt_type", "key") == "key" else \
                    f"wheel device {cfg.get('ptt_device', 0)} button {cfg.get('ptt_button', 1)}"
                self.say_console(f"push-to-talk: hold {what}")
            except Exception as e:
                self.say_console(f"push-to-talk unavailable: {e}")

    def _on_ptt_press(self) -> None:
        self.radio.driver_talking = True
        self.emit("ptt", "down")
        if self.speaker and self.cfg.get("ptt_interrupts", True):
            self.speaker.interrupt()
        if self.speaker and self.cfg.get("ptt_sounds", True):
            from .voice import fx
            self.speaker.blip(fx.ptt_press())

    def _on_audio(self, audio) -> None:
        self.radio.driver_talking = False
        self.emit("ptt", "up")
        if self.speaker and self.cfg.get("ptt_sounds", True):
            from .voice import fx
            self.speaker.blip(fx.ptt_release())
        if self.stt is None:
            self.say_console("(still loading speech recognition)")
            return
        text = self.stt.transcribe(audio)
        if text:
            self.driver_q.put(text)

    def emit(self, kind: str, text: str) -> None:
        if self.on_line:
            self.on_line(kind, text)
        elif kind != "ptt":
            tag = {"info": "..", "hud": "hud"}.get(kind, kind)
            print(f"{_ts()}  {tag:<4} {text}", flush=True)
        if kind in ("ENG", "YOU", "SPOT", "info", "err"):     # radio, spotter, status and errors, for review
            tag = {"info": "..", "err": "ERR"}.get(kind, kind)
            with self._log_lock:
                if not self.log.closed:
                    self.log.write(f"{_ts()}  {tag:<3}  {text}\n")
                    self.log.flush()

    def say_console(self, msg: str) -> None:
        self.emit("info", msg)

    # ------------------------------------------------------------- loop
    def connect(self) -> None:
        sim = self.cfg.get("sim", "auto")
        while not self._stop.is_set():
            if sim == "auto":
                self.source = autodetect(self.cfg)
                if self.source is None:
                    try:
                        from .sims.f1_25 import F125Source
                        f1 = F125Source(int(self.cfg.get("f1_udp_port", 20777)))
                        f1.connect()
                        f1._drain()
                        if f1.lap:
                            self.source = f1
                        else:
                            f1.close()
                    except OSError:
                        pass
            else:
                src = make_source(sim, self.cfg)
                if src.connect():
                    self.source = src
            if self.source:
                self.say_console(f"connected to {self.source.name}")
                return
            self.say_console("waiting for a sim (LMU, iRacing, or F1 25 UDP on port "
                             f"{self.cfg.get('f1_udp_port', 20777)})...")
            time.sleep(3)

    def _requeue_cut(self, text: str) -> None:
        """The spotter cut the engineer off: say important calls again once it's clear."""
        call = self._on_air
        if call is not None and call.text == text and call.priority <= 1:
            self.radio.push(RadioCall(call.text, call.priority, call.category, call.key, ttl=call.ttl))

    def transmit(self, call: RadioCall) -> None:
        self._on_air = call
        self.emit("ENG", call.text)
        if self.speaker:
            self.speaker.say(call.text)

    def _driver_input(self, text: str) -> None:
        self.emit("YOU", text)

        def work():
            reply = self.brain.answer(text)
            if reply:
                self.radio.push(RadioCall(reply, CRITICAL, "reply", "reply", ttl=20))
                if self.speaker:
                    self.speaker.prefetch(reply)
        threading.Thread(target=work, daemon=True).start()

    def start_typing(self) -> None:
        def run():
            for line in sys.stdin:
                if line.strip():
                    self.driver_q.put(line.strip())
        threading.Thread(target=run, daemon=True, name="stdin").start()

    def run(self, hz: float = 20.0) -> None:
        if self.brain.client is None:
            self.say_console(f"Claude: off ({self.brain.llm_error}). Common questions are answered locally.")
        else:
            self.say_console(f"Claude: on ({self.brain.model}) for open questions")
        self.connect()
        period = 1.0 / hz
        missing_since = None
        warned = False
        hud_t = 0.0
        while not self._stop.is_set():
            t0 = time.monotonic()
            snap = None
            try:
                snap = self.source.read()
            except Exception as e:
                self.say_console(f"telemetry read error: {e}")
            self.snap = snap
            if snap is not None:
                for line in self.spotter.update(snap):
                    self.emit("SPOT", line)
                    if self.speaker:
                        self.speaker.say_urgent(line)
                self.radio.hold = self.spotter.active
            if snap is not None:
                if missing_since is not None and t0 - missing_since > 10:
                    self.say_console("telemetry back")
                missing_since = None
                warned = False
                try:
                    completed = self.tracker.update(snap)
                    for call in self.engineer.update(snap, self.tracker, completed):
                        self.radio.push(call)
                        if self.speaker:
                            self.speaker.prefetch(call.text)
                    if self.engineer.coach.map_line and self.engineer.coach.map_line != self._map_said:
                        self._map_said = self.engineer.coach.map_line
                        self.emit("info", self._map_said)
                except Exception as e:
                    # A bug in one rule must not end the session: log it once, keep racing.
                    key = f"{type(e).__name__}: {e}"
                    if key not in self._errors_seen:
                        self._errors_seen.add(key)
                        import traceback
                        self.emit("err", f"engineer error (continuing): {key}\n{traceback.format_exc()}")
                if self.cfg.get("hud") and t0 - hud_t > 1.0:
                    hud_t = t0
                    self._hud(snap)
            elif missing_since is None:
                missing_since = t0
                warned = False
            elif not warned and t0 - missing_since > 10:
                warned = True
                self.say_console("no telemetry for 10 s: are you on track? (menus, garage and pause send nothing)")
            while not self.driver_q.empty():
                self._driver_input(self.driver_q.get())
            if not (self.speaker and self.speaker.busy):
                call = self.radio.next_call(snap)
                if call:
                    self.transmit(call)
                    if not self.speaker:
                        self.radio.mark_done()
            time.sleep(max(0.0, period - (time.monotonic() - t0)))

    def _hud(self, s) -> None:
        fs = self.tracker.fuel_status() or {}
        self.emit("hud", f"L{s.lap} {s.lap_pct or 0:4.0%}  P{s.class_position or s.position}  {s.speed_kph:5.0f}kph  "
              f"thr{s.throttle:4.0%} brk{s.brake:4.0%}  fuel {s.fuel_l or 0:5.1f}L "
              f"({fs.get('laps_left', 0):.1f} laps)  flag {s.flag.value}")

    def stop(self) -> None:
        self._stop.set()
        if self.ptt:
            self.ptt.stop()
        if self.speaker:
            self.speaker.interrupt()
            self.speaker.close()
        if self.source:
            self.source.close()
        with self._log_lock:
            self.log.close()
