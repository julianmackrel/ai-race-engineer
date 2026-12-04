"""Audio device listing and lookup by name.

Windows exposes each device several times (MME, DirectSound, WASAPI, WDM-KS). We list
DirectSound devices: full names (MME truncates them to 31 characters) and Windows
resamples for us, so 16 kHz recording and 24/44.1 kHz playback work on any device
(WASAPI shared mode would reject rates that don't match the device). Devices are
stored by name, because indices change when you plug things in.
"""
from __future__ import annotations

DEFAULT = "Windows default"
PREFERRED_API = "Windows DirectSound"
SKIP = ("Primary Sound", "Sound Mapper")


def _api_index(sd) -> int | None:
    for i, api in enumerate(sd.query_hostapis()):
        if api["name"] == PREFERRED_API:
            return i
    return None


def list_devices(kind: str) -> list[str]:
    """Names of input ("input") or output ("output") devices, default first."""
    import sounddevice as sd
    api = _api_index(sd)
    key = "max_input_channels" if kind == "input" else "max_output_channels"
    names = []
    for d in sd.query_devices():
        if d[key] > 0 and (api is None or d["hostapi"] == api) and not any(s in d["name"] for s in SKIP):
            if d["name"] not in names:
                names.append(d["name"])
    return [DEFAULT] + names


def resolve(name: str | int | None, kind: str) -> int | None:
    """sounddevice index for a saved device name (None = Windows default, also if it's unplugged)."""
    if name is None or name == "" or name == DEFAULT:
        return None
    if isinstance(name, int):
        return name
    import sounddevice as sd
    api = _api_index(sd)
    key = "max_input_channels" if kind == "input" else "max_output_channels"
    devs = list(enumerate(sd.query_devices()))
    for want_api in (api, None):
        for i, d in devs:
            if d[key] > 0 and (want_api is None or d["hostapi"] == want_api) and d["name"] == name:
                return i
    for i, d in devs:   # MME-style truncated names from older configs
        if d[key] > 0 and d["hostapi"] == api and d["name"].startswith(name):
            return i
    return None
