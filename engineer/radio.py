"""Radio discipline: what gets said, in what order, and when.

Real engineers wait for a straight. We hold non-urgent calls until the driver
is in a "quiet" phase (on the throttle, wheel straight, not braking) and keep
a minimum gap between transmissions. Critical calls (flags, limiter, box)
go straight out.
"""
from __future__ import annotations

import time

from .calls import CRITICAL, HIGH, RadioCall
from .model import Snapshot


class RadioQueue:
    def __init__(self, min_gap: float = 2.5, quiet_hold: float = 0.35, max_pending: int = 6):
        self.pending: list[RadioCall] = []
        self.min_gap = min_gap
        self.quiet_hold = quiet_hold
        self.max_pending = max_pending
        self.last_tx_end = 0.0
        self._quiet_since: float | None = None
        self.busy_until = 0.0            # set by the speaker while audio is playing
        self.driver_talking = False
        self.hold = False                # spotter busy (car alongside): only critical calls go out

    def push(self, call: RadioCall) -> None:
        if call.key:
            self.pending = [c for c in self.pending if c.key != call.key]
        self.pending.append(call)
        self.pending.sort(key=lambda c: (c.priority, c.created))
        del self.pending[self.max_pending:]

    def clear(self, below_priority: int = HIGH) -> None:
        self.pending = [c for c in self.pending if c.priority < below_priority]

    def _is_quiet(self, s: Snapshot | None, now: float) -> bool:
        if s is None or not s.on_track:
            q = True
        elif s.in_pit_lane or s.speed_kph < 60:
            q = True
        else:
            q = s.brake < 0.05 and abs(s.steer) < 0.25 and s.throttle > 0.5
        if not q:
            self._quiet_since = None
            return False
        if self._quiet_since is None:
            self._quiet_since = now
        return now - self._quiet_since >= self.quiet_hold

    def next_call(self, s: Snapshot | None, now: float | None = None) -> RadioCall | None:
        now = time.monotonic() if now is None else now
        self.pending = [c for c in self.pending if not c.expired(now)]
        quiet = self._is_quiet(s, now)
        if not self.pending or self.driver_talking or now < self.busy_until:
            return None
        top = self.pending[0]
        if self.hold and top.priority != CRITICAL:
            return None
        if top.priority == CRITICAL:
            self.pending.pop(0)
            return top
        gap = self.min_gap if top.priority <= HIGH else self.min_gap * 1.6
        if now - self.last_tx_end < gap:
            return None
        if top.priority <= HIGH or quiet:
            self.pending.pop(0)
            return top
        return None

    def mark_done(self, now: float | None = None) -> None:
        self.last_tx_end = time.monotonic() if now is None else now
