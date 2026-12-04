from __future__ import annotations

import abc

from ..model import Snapshot


class SimSource(abc.ABC):
    """A telemetry source. `read()` is polled by the app loop (~20 Hz)."""

    name: str = "sim"

    @abc.abstractmethod
    def connect(self) -> bool:
        """Try to attach to the sim. Return True when connected. Safe to call repeatedly."""

    @abc.abstractmethod
    def read(self) -> Snapshot | None:
        """Return the latest snapshot, or None if there's no fresh data (menus, not running)."""

    def close(self) -> None:  # pragma: no cover - optional
        pass

    def diagnose(self) -> str:
        return "no diagnostics for this source"
