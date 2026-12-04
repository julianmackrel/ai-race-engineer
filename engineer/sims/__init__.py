from __future__ import annotations

from .base import SimSource


def make_source(name: str, cfg: dict) -> SimSource:
    name = name.lower()
    if name in ("lmu", "lemans", "le-mans-ultimate"):
        from .lmu import LMUSource
        return LMUSource()
    if name in ("f1", "f125", "f1-25", "f1_25"):
        from .f1_25 import F125Source
        return F125Source(port=int(cfg.get("f1_udp_port", 20777)))
    if name in ("iracing", "ir"):
        from .iracing import IRacingSource
        return IRacingSource()
    if name == "mock":
        from .mock import MockSource
        return MockSource(speed=float(cfg.get("mock_speed", 1.0)), seed=cfg.get("mock_seed"))
    raise ValueError(f"unknown sim '{name}' (use lmu, f1, iracing, mock or auto)")


def autodetect(cfg: dict) -> SimSource | None:
    """Return the first sim that connects. F1 is UDP so it is tried last (it 'connects' by binding a port)."""
    for name in ("lmu", "iracing"):
        try:
            src = make_source(name, cfg)
            if src.connect():
                return src
        except Exception:
            pass
    return None
