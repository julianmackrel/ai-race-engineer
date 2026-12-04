"""Spotter: "car left", "clear right", "three wide", "car close behind".

Adapters give each Snapshot the number of cars overlapping on each side (`spot_left`,
`spot_right`) and the distance to a car tucked in right behind (`spot_behind_m`). For LMU and
F1 they're computed here from world positions; iRacing computes left/right itself.

Calls are debounced like a human spotter: a car must overlap for a moment before "car left",
and stay gone for a moment before "clear left", so a car darting past doesn't cause chatter.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

from .model import Snapshot

CAR_LEN = 4.8          # metres, centre to centre for an overlap (GT3 ~4.6, hypercar ~5.0)
LAT_MIN, LAT_MAX = 1.0, 5.5     # beside us: not directly ahead/behind, not across the track or in the pit lane
BEHIND_MAX = 14.0      # "car close behind" range beyond the overlap zone
BEHIND_LAT = 2.2

PHRASES = ["Car left.", "Car right.", "Two cars left.", "Two cars right.", "Three wide, you're in the middle.",
           "Clear left.", "Clear right.", "Clear all round.", "Still there.", "Car close behind."]


def classify(me: tuple[float, float, float], fwd: tuple[float, float, float], left: tuple[float, float, float],
             others: list[tuple[float, float, float]]) -> tuple[int, int, float | None]:
    """Count cars overlapping on each side and find the closest car tucked in behind.
    `fwd` and `left` are unit vectors of our car in world space."""
    n_left = n_right = 0
    behind = None
    for o in others:
        d = (o[0] - me[0], o[1] - me[1], o[2] - me[2])
        if abs(d[1]) > 6:                     # different level (bridge, tunnel)
            continue
        along = d[0] * fwd[0] + d[1] * fwd[1] + d[2] * fwd[2]
        lat = d[0] * left[0] + d[1] * left[1] + d[2] * left[2]
        if abs(along) < CAR_LEN and LAT_MIN < abs(lat) < LAT_MAX:
            if lat > 0:
                n_left += 1
            else:
                n_right += 1
        elif -CAR_LEN - BEHIND_MAX < along <= -CAR_LEN and abs(lat) < BEHIND_LAT:
            dist = -along - CAR_LEN
            behind = dist if behind is None else min(behind, dist)
    return n_left, n_right, behind


@dataclass
class _Side:
    shown: int = 0                 # what we last told the driver
    seen: int = 0                  # what the sensors say now
    since: float = 0.0             # when `seen` last changed
    called_at: float = 0.0
    stills: int = 0                # "still there" calls during this overlap


class Spotter:
    ON_DELAY = 0.2       # overlap must persist this long before "car left"
    OFF_DELAY = 0.5      # and be gone this long before "clear left"
    STILL_EVERY = 4.0    # "still there" if a car sits alongside this long

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.left, self.right = _Side(), _Side()
        self._three_wide = False
        self._behind_said = -1e9
        self._behind_since = None

    @property
    def active(self) -> bool:
        """Someone is alongside: the engineer should hold non-urgent chatter."""
        return self.left.shown > 0 or self.right.shown > 0

    def reset(self) -> None:
        self.left, self.right = _Side(), _Side()
        self._three_wide = False

    def update(self, s: Snapshot, now: float | None = None) -> list[str]:
        now = time.monotonic() if now is None else now
        if not self.enabled or s.spot_left is None or s.spot_right is None:
            return []
        if s.in_pit_lane or s.speed_kph < 30 or not s.on_track:
            self.reset()
            return []
        out: list[str] = []
        for side, n in ((self.left, s.spot_left), (self.right, s.spot_right)):
            if n != side.seen:
                side.seen, side.since = n, now
        both_before = self.left.shown > 0 and self.right.shown > 0

        changed = {}
        for name, side in (("left", self.left), ("right", self.right)):
            settle = self.ON_DELAY if side.seen > side.shown else self.OFF_DELAY
            if side.seen != side.shown and now - side.since >= settle:
                changed[name] = (side.shown, side.seen)
                side.shown, side.called_at, side.stills = side.seen, now, 0

        both_now = self.left.shown > 0 and self.right.shown > 0
        if both_now and not both_before:
            self._three_wide = True
            out.append("Three wide, you're in the middle.")
        elif changed:
            all_clear = self.left.shown == 0 and self.right.shown == 0
            if self._three_wide and all_clear:
                out.append("Clear all round.")
            else:
                for name, (was, now_n) in changed.items():
                    if now_n > was:
                        out.append(f"Car {name}." if now_n == 1 else f"Two cars {name}.")
                    elif now_n == 0 and not self._three_wide:
                        out.append(f"Clear {name}.")
            if all_clear:
                self._three_wide = False
        else:
            for side in (self.left, self.right):
                # at most twice per overlap, the second one later: a spotter doesn't nag
                if side.shown and side.stills < 2 and now - side.called_at >= self.STILL_EVERY * (1 + side.stills):
                    side.called_at, side.stills = now, side.stills + 1
                    out.append("Still there.")
                    break

        # Car tucked in close behind (only when nobody's alongside, it's the less urgent call)
        if s.spot_behind_m is not None and s.spot_behind_m < 8 and not self.active:
            if self._behind_since is None:
                self._behind_since = now
            elif now - self._behind_since > 1.0 and now - self._behind_said > 20:
                self._behind_said = now
                out.append("Car close behind.")
        else:
            self._behind_since = None
        return out[:1] if len(out) > 1 and out[0].startswith("Three") else out


def unit(v: tuple[float, float, float]) -> tuple[float, float, float]:
    n = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2) or 1.0
    return (v[0] / n, v[1] / n, v[2] / n)
