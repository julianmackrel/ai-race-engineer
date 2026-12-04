"""Push-to-talk + speech recognition (faster-whisper, local, on the GPU if there is one)."""
from __future__ import annotations

import ctypes as C
import sys
import threading
import time
import types

import numpy as np

SR = 16000

# Racing vocabulary nudges Whisper toward the words drivers actually say.
PROMPT = ("Race engineer radio. Box box, box this lap, fuel, energy, tyres, tires, gap ahead, gap behind, "
          "delta, lap time, brake bias, traction control, understeer, oversteer, safety car, pit window, "
          "stint, deg, push, lift and coast, copy, radio check.")


def add_cuda_dll_dirs() -> list[str]:
    """CTranslate2 needs cuBLAS 12 and cuDNN 9 on the GPU. We ship them as pip wheels
    (nvidia-cublas-cu12, nvidia-cudnn-cu12); make their DLL folders findable."""
    found = []
    if sys.platform != "win32":
        return found
    import importlib.util
    import os
    from pathlib import Path
    for mod in ("nvidia.cublas", "nvidia.cudnn", "nvidia.cuda_runtime", "nvidia.cuda_nvrtc"):
        try:
            spec = importlib.util.find_spec(mod)
        except (ImportError, ValueError):
            continue
        for loc in (spec.submodule_search_locations or []) if spec else []:
            b = Path(loc) / "bin"
            if b.is_dir():
                os.add_dll_directory(str(b))
                # CTranslate2 loads cuBLAS lazily with LoadLibrary, which searches PATH
                os.environ["PATH"] = str(b) + os.pathsep + os.environ.get("PATH", "")
                found.append(str(b))
    return found


class WhisperSTT:
    def __init__(self, model: str = "small.en", device: str = "auto", compute_type: str = "auto"):
        # faster-whisper imports PyAV for file decoding at import time. We only
        # pass raw numpy audio, so a stub is enough where PyAV has no wheel.
        try:
            import av  # noqa: F401
        except ImportError:
            sys.modules["av"] = types.ModuleType("av")
        add_cuda_dll_dirs()
        self.model_name = model
        self.note = ""
        if device == "auto":
            try:
                import ctranslate2
                device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
            except Exception:
                device = "cpu"
        self._load(device, compute_type)
        if self.device == "cuda":
            # Run one tiny transcription now so a missing GPU library shows up at startup
            # (and we switch to CPU) instead of the first time the driver talks.
            try:
                self._run(np.zeros(SR, np.float32))
            except Exception as e:
                self.note = f"GPU failed ({e}); using CPU"
                self._load("cpu", "auto")

    def _load(self, device: str, compute_type: str = "auto") -> None:
        from faster_whisper import WhisperModel
        if compute_type == "auto":
            compute_type = "float16" if device == "cuda" else "int8"
        self.model = WhisperModel(self.model_name, device=device, compute_type=compute_type)
        self.device = device

    def _run(self, audio: np.ndarray) -> str:
        segs, _ = self.model.transcribe(audio, language="en", beam_size=1, initial_prompt=PROMPT,
                                        condition_on_previous_text=False, without_timestamps=True)
        return " ".join(s.text.strip() for s in segs).strip()

    def transcribe(self, audio: np.ndarray) -> str:
        if len(audio) < SR * 0.3:
            return ""
        try:
            text = self._run(audio)
        except RuntimeError as e:
            if self.device != "cuda":
                raise
            print(f"[stt] GPU transcription failed ({e}); switching to CPU")
            self._load("cpu", "auto")
            text = self._run(audio)
        # Whisper sometimes echoes the prompt on silence
        if text.lower().startswith("race engineer radio"):
            return ""
        return text


# ---------------------------------------------------------------- push to talk

class JOYINFOEX(C.Structure):
    _fields_ = [("dwSize", C.c_uint32), ("dwFlags", C.c_uint32), ("dwXpos", C.c_uint32),
                ("dwYpos", C.c_uint32), ("dwZpos", C.c_uint32), ("dwRpos", C.c_uint32),
                ("dwUpos", C.c_uint32), ("dwVpos", C.c_uint32), ("dwButtons", C.c_uint32),
                ("dwButtonNumber", C.c_uint32), ("dwPOV", C.c_uint32), ("dwReserved1", C.c_uint32),
                ("dwReserved2", C.c_uint32)]


def joystick_buttons(dev: int) -> int | None:
    """Bitmask of pressed buttons on a game controller / wheel (Windows winmm, buttons 1-32)."""
    if sys.platform != "win32":
        return None
    info = JOYINFOEX()
    info.dwSize = C.sizeof(JOYINFOEX)
    info.dwFlags = 0xFF  # JOY_RETURNALL
    if C.windll.winmm.joyGetPosEx(dev, C.byref(info)) != 0:
        return None
    return info.dwButtons


def list_buttons(seconds: float = 30.0) -> None:
    """Print button presses from every connected controller so you can pick a PTT button."""
    print("Press buttons on your wheel (Ctrl+C to stop)...")
    last: dict[int, int] = {}
    t0 = time.time()
    while time.time() - t0 < seconds:
        for dev in range(16):
            b = joystick_buttons(dev)
            if b is None:
                continue
            if b != last.get(dev) and b:
                pressed = [i + 1 for i in range(32) if b & (1 << i)]
                print(f"  device {dev}: button(s) {pressed}")
            last[dev] = b
        time.sleep(0.02)


class PushToTalk:
    """Polls a keyboard key or a wheel button; records the mic while held."""

    def __init__(self, cfg: dict, on_audio, on_press=None):
        self.kind = cfg.get("ptt_type", "key")
        self.key = cfg.get("ptt_key", "caps lock")
        self.dev = int(cfg.get("ptt_device", 0))
        self.button = int(cfg.get("ptt_button", 1))
        from .devices import resolve
        self.input_device = resolve(cfg.get("input_device"), "input")
        self.on_audio, self.on_press = on_audio, on_press
        self.held = False
        self._frames: list[np.ndarray] = []
        self._stream = None
        self._stopped = threading.Event()
        if self.kind == "key":
            import keyboard  # noqa: F401
        threading.Thread(target=self._poll, daemon=True, name="ptt").start()

    def _pressed(self) -> bool:
        if self.kind == "key":
            import keyboard
            try:
                return keyboard.is_pressed(self.key)
            except Exception:
                return False
        b = joystick_buttons(self.dev)
        return bool(b and b & (1 << (self.button - 1)))

    def _cb(self, indata, frames, t, status):
        self._frames.append(indata[:, 0].copy())

    def _poll(self) -> None:
        from .audio import close_stream, open_input
        while not self._stopped.is_set():
            try:
                p = self._pressed()
                if p and not self.held:
                    self.held = True
                    self._frames = []
                    if self.on_press:
                        self.on_press()
                    try:
                        self._stream = open_input(SR, self.input_device, self._cb)
                    except Exception as e:
                        print(f"[ptt] couldn't open the microphone: {e}")
                        self._stream = None
                elif not p and self.held:
                    time.sleep(0.15)  # catch the tail of the last word
                    self.held = False
                    if self._stream:
                        close_stream(self._stream)
                        self._stream = None
                    audio = np.concatenate(self._frames) if self._frames else np.zeros(0, np.float32)
                    threading.Thread(target=self.on_audio, args=(audio,), daemon=True).start()
            except Exception as e:      # never let the push-to-talk loop die mid-race
                print(f"[ptt] error: {e}")
                self.held = False
            time.sleep(0.01)
        if self._stream:
            close_stream(self._stream)
            self._stream = None

    def set_input(self, name: str | None) -> None:
        """Switch microphone; takes effect from the next press."""
        from .devices import resolve
        self.input_device = resolve(name, "input")

    def stop(self) -> None:
        self._stopped.set()
