"""Desktop window for the race engineer:  pythonw -m engineer.gui

Start/stop, pick the sim, see the radio conversation and the numbers the
engineer is working from, and type to the engineer. Settings you change here
are remembered in gui_state.json.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from . import speech as say
from .__main__ import load_config

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "gui_state.json"

SIMS = [("Auto-detect", "auto"), ("Le Mans Ultimate", "lmu"), ("F1 25", "f1"), ("iRacing", "iracing"),
        ("Demo race (no game)", "mock")]
RADIO = [("Quiet (critical only)", 0), ("Essentials", 1), ("Full", 2), ("Chatty", 3)]
PERSONALITY = [("Classic (calm, terse)", "classic"), ("Banter (expressive, funny)", "banter")]

BG, PANEL, FG, DIM = "#101317", "#181c22", "#e6e9ef", "#7d8590"
ACCENT, GREEN, AMBER, RED, CYAN, YELLOW = "#ff5a36", "#3fb950", "#d29922", "#f85149", "#58c4dc", "#e3b341"


def load_user_env() -> None:
    """Pick up API keys set with `setx` even if this process started before they were set."""
    if sys.platform != "win32":
        return
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            for name in ("ANTHROPIC_API_KEY", "ELEVENLABS_API_KEY"):
                if not os.environ.get(name):
                    try:
                        os.environ[name] = winreg.QueryValueEx(k, name)[0]
                    except OSError:
                        pass
    except OSError:
        pass


class _Pipe:
    """File-like object that forwards complete lines to the GUI log."""

    def __init__(self, q: queue.Queue, kind: str):
        self.q, self.kind, self.buf = q, kind, ""

    def write(self, s: str) -> int:
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            if line.strip():
                self.q.put((self.kind, line.rstrip()))
        return len(s)

    def flush(self) -> None:
        pass


class EngineerGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.app = None
        self.thread: threading.Thread | None = None
        self.lines: queue.Queue = queue.Queue()
        self.state = self._load_state()
        self.cfg = load_config(None)
        root.title("Race Engineer")
        root.configure(bg=BG)
        root.geometry(self.state.get("geometry", "900x640"))
        root.minsize(720, 480)
        icon = ROOT / "assets" / "engineer.ico"
        if icon.exists():
            try:
                root.iconbitmap(str(icon))
            except tk.TclError:
                pass
        self._style()
        self._build()
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        # No console in a desktop app: route stray prints and thread errors into the log.
        sys.stdout = _Pipe(self.lines, "info")
        sys.stderr = _Pipe(self.lines, "err")
        self.root.after(100, self._pump)
        self.root.after(500, self._refresh)
        if self.state.get("autostart"):
            self.root.after(300, self.start)

    # ------------------------------------------------------------------ ui
    def _style(self) -> None:
        st = ttk.Style()
        st.theme_use("clam")
        st.configure(".", background=BG, foreground=FG, fieldbackground=PANEL, font=("Segoe UI", 10))
        st.configure("TFrame", background=BG)
        st.configure("Panel.TFrame", background=PANEL)
        st.configure("TLabel", background=BG, foreground=FG)
        st.configure("Dim.TLabel", background=PANEL, foreground=DIM, font=("Segoe UI", 8))
        st.configure("Val.TLabel", background=PANEL, foreground=FG, font=("Segoe UI Semibold", 13))
        st.configure("Title.TLabel", background=BG, foreground=FG, font=("Segoe UI Semibold", 15))
        st.configure("TCheckbutton", background=BG, foreground=FG)
        st.map("TCheckbutton", background=[("active", BG)])
        st.configure("TCombobox", fieldbackground=PANEL, background=PANEL, foreground=FG, arrowcolor=FG)
        st.map("TCombobox", fieldbackground=[("readonly", PANEL)], foreground=[("readonly", FG)])
        st.configure("Go.TButton", background=ACCENT, foreground="white", font=("Segoe UI Semibold", 11),
                     padding=(18, 6), borderwidth=0)
        st.map("Go.TButton", background=[("active", "#ff7452")])
        st.configure("TButton", background=PANEL, foreground=FG, borderwidth=0, padding=(10, 4))
        st.map("TButton", background=[("active", "#232933")])

    def _build(self) -> None:
        top = ttk.Frame(self.root, padding=(14, 12, 14, 6))
        top.pack(fill="x")
        ttk.Label(top, text="RACE ENGINEER", style="Title.TLabel").pack(side="left")
        self.pills = {}
        for key in ("claude", "voice", "mic", "sim"):
            lab = tk.Label(top, text="", bg=PANEL, fg=DIM, font=("Segoe UI", 9), padx=8, pady=2)
            lab.pack(side="right", padx=(6, 0))
            self.pills[key] = lab
        self._pill("sim", "SIM: stopped", DIM)
        self._pill("mic", "MIC: -", DIM)
        self._pill("voice", "VOICE: -", DIM)
        self._pill("claude", "CLAUDE: -", DIM)

        ctl = ttk.Frame(self.root, padding=(14, 4))
        ctl.pack(fill="x")
        self.sim_var = tk.StringVar(value=self._label(SIMS, self.state.get("sim", self.cfg.get("sim", "auto"))))
        ttk.Combobox(ctl, textvariable=self.sim_var, values=[s[0] for s in SIMS], state="readonly",
                     width=22).pack(side="left")
        self.go = ttk.Button(ctl, text="Start", style="Go.TButton", command=self.toggle)
        self.go.pack(side="left", padx=10)
        self.radio_var = tk.StringVar(value=self._label(RADIO, self.state.get("verbosity", self.cfg.get("verbosity", 2))))
        cb = ttk.Combobox(ctl, textvariable=self.radio_var, values=[r[0] for r in RADIO], state="readonly", width=20)
        cb.pack(side="left", padx=(10, 0))
        cb.bind("<<ComboboxSelected>>", lambda e: self._apply_live())
        self.pers_var = tk.StringVar(value=self._label(PERSONALITY, self.state.get("personality",
                                                                                    self.cfg.get("personality", "classic"))))
        pb = ttk.Combobox(ctl, textvariable=self.pers_var, values=[p[0] for p in PERSONALITY], state="readonly", width=24)
        pb.pack(side="left", padx=(10, 0))
        pb.bind("<<ComboboxSelected>>", lambda e: self._apply_live())
        self.coach_var = tk.BooleanVar(value=self.state.get("coaching", self.cfg.get("coaching", True)))
        self.strat_var = tk.BooleanVar(value=self.state.get("auto_strategy", self.cfg.get("auto_strategy", True)))
        ttk.Checkbutton(ctl, text="Coaching", variable=self.coach_var, command=self._apply_live).pack(side="left", padx=10)
        ttk.Checkbutton(ctl, text="Strategy calls", variable=self.strat_var, command=self._apply_live).pack(side="left")
        self.spot_var = tk.BooleanVar(value=self.state.get("spotter", self.cfg.get("spotter", True)))
        ttk.Checkbutton(ctl, text="Spotter", variable=self.spot_var, command=self._apply_live).pack(side="left", padx=(10, 0))
        ttk.Button(ctl, text="Test voice", command=self.test_voice).pack(side="right")

        # Audio: output device, microphone, volume
        from .voice.devices import DEFAULT, list_devices
        aud = ttk.Frame(self.root, padding=(14, 6, 14, 0))
        aud.pack(fill="x")
        try:
            outs, ins = list_devices("output"), list_devices("input")
        except Exception:
            outs, ins = [DEFAULT], [DEFAULT]
        ttk.Label(aud, text="Output").pack(side="left")
        self.out_var = tk.StringVar(value=self._pick(outs, self.state.get("output_device", self.cfg.get("output_device"))))
        out_cb = ttk.Combobox(aud, textvariable=self.out_var, values=outs, state="readonly", width=30)
        out_cb.pack(side="left", padx=(6, 14))
        out_cb.bind("<<ComboboxSelected>>", lambda e: self._apply_audio())
        ttk.Label(aud, text="Mic").pack(side="left")
        self.in_var = tk.StringVar(value=self._pick(ins, self.state.get("input_device", self.cfg.get("input_device"))))
        in_cb = ttk.Combobox(aud, textvariable=self.in_var, values=ins, state="readonly", width=30)
        in_cb.pack(side="left", padx=(6, 6))
        in_cb.bind("<<ComboboxSelected>>", lambda e: self._apply_audio())
        ttk.Button(aud, text="Test mic", command=self.test_mic).pack(side="left", padx=(0, 14))
        ttk.Label(aud, text="Volume").pack(side="left")
        self.vol_var = tk.DoubleVar(value=float(self.state.get("volume", self.cfg.get("volume", 1.0))) * 100)
        self.vol_label = ttk.Label(aud, text="", width=5)
        ttk.Scale(aud, from_=0, to=150, variable=self.vol_var, orient="horizontal", length=140,
                  command=lambda v: self._apply_audio(save=False)).pack(side="left", padx=(6, 4))
        self.vol_label.pack(side="left")
        self.vol_label.configure(text=f"{self.vol_var.get():.0f}%")
        aud.bind_all("<ButtonRelease-1>", lambda e: self._save_state(), add="+")

        dash = ttk.Frame(self.root, padding=(14, 8))
        dash.pack(fill="x")
        self.tiles = {}
        for key, title in (("lap", "LAP"), ("pos", "POSITION"), ("ahead", "AHEAD"), ("behind", "BEHIND"),
                           ("energy", "FUEL / ENERGY"), ("tyres", "TYRES"), ("plan", "STRATEGY")):
            f = ttk.Frame(dash, style="Panel.TFrame", padding=(10, 6))
            f.pack(side="left", fill="both", expand=True, padx=(0, 6))
            ttk.Label(f, text=title, style="Dim.TLabel").pack(anchor="w")
            v = ttk.Label(f, text="-", style="Val.TLabel")
            v.pack(anchor="w")
            self.tiles[key] = v

        mid = ttk.Frame(self.root, padding=(14, 4))
        mid.pack(fill="both", expand=True)
        self.talk = tk.Label(mid, text="", bg=BG, fg=RED, font=("Segoe UI Semibold", 10))
        self.talk.pack(anchor="w")
        self.log = tk.Text(mid, bg=PANEL, fg=FG, insertbackground=FG, relief="flat", wrap="word",
                           font=("Segoe UI", 11), padx=10, pady=8, state="disabled")
        self.log.pack(fill="both", expand=True)
        for tag, color in (("ENG", CYAN), ("YOU", YELLOW), ("SPOT", GREEN), ("info", DIM), ("time", DIM), ("err", RED)):
            self.log.tag_configure(tag, foreground=color)

        bot = ttk.Frame(self.root, padding=(14, 8, 14, 12))
        bot.pack(fill="x")
        self.entry = tk.Entry(bot, bg=PANEL, fg=FG, insertbackground=FG, relief="flat", font=("Segoe UI", 11))
        self.entry.pack(side="left", fill="x", expand=True, ipady=6)
        self.entry.insert(0, "")
        self.entry.bind("<Return>", lambda e: self.send())
        ttk.Button(bot, text="Send", command=self.send).pack(side="left", padx=(8, 0))
        self.auto_var = tk.BooleanVar(value=self.state.get("autostart", False))
        ttk.Checkbutton(bot, text="Start automatically", variable=self.auto_var,
                        command=self._save_state).pack(side="left", padx=(12, 0))
        self._write("info", "Pick your sim and press Start. Hold your push-to-talk button to talk, or type below.")

    def _pill(self, key: str, text: str, color: str) -> None:
        self.pills[key].configure(text=text, fg=color)

    @staticmethod
    def _pick(names: list[str], saved) -> str:
        """Saved device if it's still connected, otherwise Windows default."""
        return saved if saved in names else names[0]

    def _audio_cfg(self, cfg: dict) -> dict:
        from .voice.devices import DEFAULT
        cfg["output_device"] = None if self.out_var.get() == DEFAULT else self.out_var.get()
        cfg["input_device"] = None if self.in_var.get() == DEFAULT else self.in_var.get()
        cfg["volume"] = round(self.vol_var.get() / 100, 2)
        return cfg

    def _apply_audio(self, save: bool = True) -> None:
        self.vol_label.configure(text=f"{self.vol_var.get():.0f}%")
        cfg = self._audio_cfg({})
        if self.app and self.app.speaker:
            self.app.speaker.volume = cfg["volume"]
            self.app.speaker.set_output(cfg["output_device"])
        if self.app and self.app.ptt:
            self.app.ptt.set_input(cfg["input_device"])
        if save:
            self._save_state()

    def test_mic(self) -> None:
        """Record 3 s from the selected mic and report the level."""
        if self.app and self.app.ptt and self.app.ptt.held:
            return
        name = self._audio_cfg({})["input_device"]
        self._write("info", "Mic test: say something for 3 seconds…")

        def go():
            try:
                import numpy as np
                from .voice.audio import record
                from .voice.devices import resolve
                rec = record(3.0, 16000, device=resolve(name, "input"))[:, None]
                peak = float(np.abs(rec).max())
                db = 20 * np.log10(max(peak, 1e-6))
                verdict = ("good" if -20 < db <= -1 else "too quiet, turn the mic gain up" if db <= -20
                           else "clipping, turn the mic gain down")
                msg = f"Mic test: peak {db:.0f} dB, {verdict}."
                stt = self.app.stt if self.app else None
                if stt is not None and db > -40:
                    heard = stt.transcribe(rec[:, 0])
                    msg += f' Heard: "{heard}"' if heard else " (no words recognised)"
                self.lines.put(("info", msg))
            except Exception as e:
                self.lines.put(("err", f"Mic test failed: {e}"))
        threading.Thread(target=go, daemon=True).start()

    @staticmethod
    def _label(options, value):
        return next((label for label, v in options if v == value), options[0][0])

    @staticmethod
    def _value(options, label):
        return next((v for l, v in options if l == label), options[0][1])

    # --------------------------------------------------------------- engine
    def toggle(self) -> None:
        self.stop() if self.app else self.start()

    def start(self) -> None:
        if self.app:
            return
        load_user_env()
        cfg = load_config(None)
        cfg["sim"] = self._value(SIMS, self.sim_var.get())
        cfg["verbosity"] = self._value(RADIO, self.radio_var.get())
        cfg["coaching"] = self.coach_var.get()
        cfg["auto_strategy"] = self.strat_var.get()
        cfg["personality"] = self._value(PERSONALITY, self.pers_var.get())
        cfg["spotter"] = self.spot_var.get()
        self._audio_cfg(cfg)
        self.cfg = cfg
        self._save_state()
        from .app import App
        try:
            self.app = App(cfg, on_line=lambda k, t: self.lines.put((k, t)))
        except Exception as e:
            self._write("err", f"Couldn't start: {e}")
            return
        self.go.configure(text="Stop")
        self._pill("sim", "SIM: waiting", AMBER)
        if cfg.get("ptt_type", "key") == "none" or cfg.get("stt", "whisper") == "none":
            self._pill("mic", "MIC: off", DIM)
        else:
            self._pill("mic", "MIC: loading", AMBER)
        voice = cfg.get("tts", "edge")
        self._pill("voice", f"VOICE: {'ElevenLabs' if voice == 'elevenlabs' else voice}", GREEN)
        app = self.app

        def run():
            try:
                app.setup_voice()
                if app.speaker and type(app.speaker.tts).__name__ != "ElevenLabsTTS" and voice == "elevenlabs":
                    self.lines.put(("voice", "fallback"))
                app.run()
            except Exception as e:
                self.lines.put(("err", f"Engineer stopped: {type(e).__name__}: {e}"))
        self.thread = threading.Thread(target=run, daemon=True, name="engineer")
        self.thread.start()

    def stop(self) -> None:
        app, self.app = self.app, None
        if app:
            app.stop()
            self._write("info", "Engineer stopped.")
        self.go.configure(text="Start")
        self._pill("sim", "SIM: stopped", DIM)
        self._pill("mic", "MIC: -", DIM)
        self.talk.configure(text="")

    def _apply_live(self) -> None:
        self._save_state()
        if self.app:
            self.app.engineer.verbosity = self._value(RADIO, self.radio_var.get())
            self.app.engineer.coaching = self.coach_var.get()
            self.app.engineer.auto_strategy = self.strat_var.get()
            self.app.brain.set_personality(self._value(PERSONALITY, self.pers_var.get()))
            self.app.spotter.enabled = self.spot_var.get()
            if not self.spot_var.get():
                self.app.spotter.reset()

    def send(self) -> None:
        text = self.entry.get().strip()
        if not text:
            return
        self.entry.delete(0, "end")
        if self.app:
            self.app.driver_q.put(text)
        else:
            self._write("info", "Start the engineer first.")

    def test_voice(self) -> None:
        line = "Radio check. Loud and clear, I'm with you."
        if self.app and self.app.speaker:
            self.app.speaker.say(line)
            return
        load_user_env()

        def go():
            try:
                from .voice.tts import Speaker, make_fallbacks, make_tts
                cfg = self._audio_cfg(load_config(None))
                tts = make_tts(cfg)
                sp = Speaker(tts, cfg, make_fallbacks(cfg, tts))
                sp.say(line)
            except Exception as e:
                self.lines.put(("err", f"Voice test failed: {e}"))
        threading.Thread(target=go, daemon=True).start()

    # --------------------------------------------------------------- updates
    def _pump(self) -> None:
        try:
            while True:
                kind, text = self.lines.get_nowait()
                if kind == "hud":
                    continue
                if kind == "ptt":
                    self.talk.configure(text="● TALKING" if text == "down" else "")
                    continue
                if kind == "voice":
                    self._pill("voice", "VOICE: fallback", AMBER)
                    continue
                if kind == "info":
                    low = text.lower()
                    if low.startswith("connected to"):
                        self._pill("sim", f"SIM: {text.split()[-1].upper()}", GREEN)
                    elif low.startswith("speech recognition ready"):
                        self._pill("mic", "MIC: ready", GREEN)
                    elif low.startswith("speech recognition unavailable") or low.startswith("push-to-talk unavailable"):
                        self._pill("mic", "MIC: off", RED)
                    elif low.startswith("claude: on"):
                        self._pill("claude", "CLAUDE: on", GREEN)
                    elif low.startswith("claude: off"):
                        self._pill("claude", "CLAUDE: off", DIM)
                    elif low.startswith("no telemetry"):
                        self._pill("sim", "SIM: no data", AMBER)
                    elif low.startswith("telemetry back"):
                        self._pill("sim", f"SIM: {self.app.source.name.upper() if self.app and self.app.source else 'ON'}", GREEN)
                self._write(kind, text)
        except queue.Empty:
            pass
        if self.app is None and self.thread and not self.thread.is_alive():
            self.thread = None
        self.root.after(100, self._pump)

    def _write(self, kind: str, text: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", dt.datetime.now().strftime("%H:%M:%S  "), "time")
        prefix = {"ENG": "ENGINEER  ", "YOU": "YOU  ", "SPOT": "SPOTTER  "}.get(kind, "")
        self.log.insert("end", prefix + text + "\n", kind if kind in ("ENG", "YOU", "SPOT", "err") else "info")
        self.log.configure(state="disabled")
        self.log.see("end")

    def _refresh(self) -> None:
        app = self.app
        s = app.snap if app else None
        if app and s is not None:
            tr = app.tracker
            T = self.tiles
            total = f"/{s.laps_total}" if s.laps_total else ""
            T["lap"].configure(text=f"{s.lap}{total}")
            pos = s.class_position or s.position
            T["pos"].configure(text=f"P{pos}" + (f" {s.car_class}" if s.class_position and s.car_class else ""))
            T["ahead"].configure(text=f"{s.gap_ahead:.1f}s" if s.gap_ahead else "-")
            T["behind"].configure(text=f"{s.gap_behind:.1f}s" if s.gap_behind else "-")
            es, fs = tr.energy_status(), tr.fuel_status()
            if es:
                T["energy"].configure(text=f"{es['energy'] * 100:.0f}% · {es['laps_left']:.1f} laps")
            elif fs:
                T["energy"].configure(text=f"{fs['fuel_l']:.1f}L · {fs['laps_left']:.1f} laps")
            elif s.fuel_l is not None:
                T["energy"].configure(text=f"{s.fuel_l:.1f}L")
            temps = [w.surface_c for w in s.wheels]
            if all(t is not None for t in temps):
                T["tyres"].configure(text=f"{(temps[0] + temps[1]) / 2:.0f}° / {(temps[2] + temps[3]) / 2:.0f}°")
            p = app.engineer.strat.plan
            if p and p.stops_needed is not None:
                txt = "No stop" if p.stops_needed == 0 else f"{p.stops_needed} stop" + (
                    f" · L{p.window[0]}-{p.window[1]}" if p.window else "")
                if app.engineer.box_this_lap:
                    txt = "BOX THIS LAP"
                T["plan"].configure(text=txt)
            else:
                T["plan"].configure(text="-" if not s.is_race else "Learning…")
        self.root.after(500, self._refresh)

    # --------------------------------------------------------------- state
    def _load_state(self) -> dict:
        try:
            return json.loads(STATE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _save_state(self) -> None:
        self.state.update(sim=self._value(SIMS, self.sim_var.get()), verbosity=self._value(RADIO, self.radio_var.get()),
                          coaching=self.coach_var.get(), auto_strategy=self.strat_var.get(),
                          personality=self._value(PERSONALITY, self.pers_var.get()),
                          spotter=self.spot_var.get() if hasattr(self, "spot_var") else True,
                          autostart=self.auto_var.get() if hasattr(self, "auto_var") else False,
                          **({"output_device": self.out_var.get(), "input_device": self.in_var.get(),
                              "volume": round(self.vol_var.get() / 100, 2)} if hasattr(self, "vol_var") else {}),
                          geometry=self.root.geometry())
        try:
            STATE.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        except OSError:
            pass

    def on_close(self) -> None:
        self._save_state()
        self.stop()
        self.root.destroy()


def main() -> None:
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)      # crisp text on high-DPI screens
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("RaceEngineer.App")  # own taskbar icon
        except Exception:
            pass
    root = tk.Tk()
    EngineerGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
