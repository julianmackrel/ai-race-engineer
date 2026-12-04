"""Corner-by-corner coaching: compare a lap against the reference (best) lap.

Corners are found automatically from the reference lap's speed trace (local
speed minima after a real slow-down), so this works on any track without a
map. They're numbered in order from the start line, which usually but not
always matches the official turn numbers; a track file can rename them.
"""
from __future__ import annotations

from dataclasses import dataclass

from .tracker import Trace


@dataclass
class Corner:
    number: int
    apex: int          # bin index
    start: int         # zone start bin (before braking)
    end: int           # zone end bin (after throttle back on)
    brake_bin: int | None
    throttle_bin: int | None
    min_speed: float


@dataclass
class CornerDelta:
    corner: Corner
    loss: float                    # seconds lost (+) or gained (-) through the zone
    brake_early_m: float | None    # + means braked earlier than reference
    min_speed_diff: float          # km/h, + means faster than reference at apex
    throttle_late_m: float | None  # + means back on throttle later


def _smooth(xs: list[float], k: int = 3) -> list[float]:
    n = len(xs)
    out = []
    for i in range(n):
        a, b = max(0, i - k), min(n, i + k + 1)
        out.append(sum(xs[a:b]) / (b - a))
    return out


def find_corners(ref: Trace, min_drop_kph: float = 18.0) -> list[Corner]:
    sp = _smooth(ref.speed, 4)
    n = len(sp)
    m_per_bin = ref.bin_m
    look = max(1, int(350 / m_per_bin))
    minima = []
    for i in range(2, n - 2):
        if sp[i] <= sp[i - 1] and sp[i] < sp[i + 1]:
            before = max(sp[max(0, i - look):i] or [sp[i]])
            after = max(sp[i + 1:min(n, i + look)] or [sp[i]])
            if before - sp[i] >= min_drop_kph and after - sp[i] >= min_drop_kph * 0.5:
                if minima and i - minima[-1] < int(120 / m_per_bin):
                    if sp[i] < sp[minima[-1]]:
                        minima[-1] = i
                    continue
                minima.append(i)
    corners = []
    for num, apex in enumerate(minima, 1):
        # braking point: walk back while brake is applied
        b = None
        j = apex
        limit = max(0, apex - int(400 / m_per_bin))
        while j > limit and (ref.brake[j] or 0) > 0.1:
            j -= 1
        if j < apex and (ref.brake[j + 1] or 0) > 0.1:
            b = j + 1
        else:
            # maybe a lift rather than a brake; find where braking ended before apex
            for k in range(apex, limit, -1):
                if (ref.brake[k] or 0) > 0.1:
                    j = k
                    while j > limit and (ref.brake[j] or 0) > 0.1:
                        j -= 1
                    b = j + 1
                    break
        t = None
        for k in range(apex, min(n, apex + int(500 / m_per_bin))):
            if (ref.throttle[k] or 0) > 0.8:
                t = k
                break
        start = max(0, (b if b is not None else apex - int(150 / m_per_bin)) - int(40 / m_per_bin))
        end = min(n - 1, (t if t is not None else apex + int(150 / m_per_bin)) + int(80 / m_per_bin))
        corners.append(Corner(num, apex, start, end, b, t, ref.speed[apex]))
    # make zones non-overlapping
    for a, c in zip(corners, corners[1:]):
        if a.end >= c.start:
            mid = (a.apex + c.apex) // 2
            a.end, c.start = min(a.end, mid), max(c.start, mid + 1)
    return corners


def _brake_point(tr: Trace, c: Corner) -> int | None:
    """First bin in the zone (before the apex) where the driver is on the brakes."""
    for k in range(c.start, c.apex + 1):
        if (tr.brake[k] or 0) > 0.1:
            return k
    return None


def _throttle_point(tr: Trace, c: Corner) -> int | None:
    for k in range(c.apex, c.end + 1):
        if (tr.throttle[k] or 0) > 0.8:
            return k
    return None


def compare(lap: Trace, ref: Trace, corners: list[Corner]) -> list[CornerDelta]:
    if lap.n != ref.n:
        return []
    out = []
    for c in corners:
        dl = lap.time[c.end] - lap.time[c.start]
        dr = ref.time[c.end] - ref.time[c.start]
        if dl is None or dr is None or dl <= 0 or dr <= 0:
            continue
        lb, rb = _brake_point(lap, c), _brake_point(ref, c)
        lt, rt = _throttle_point(lap, c), _throttle_point(ref, c)
        lo, hi = max(c.start, c.apex - int(60 / lap.bin_m)), min(c.end, c.apex + int(60 / lap.bin_m))
        lap_min = min(lap.speed[lo:hi + 1])
        ref_min = min(ref.speed[lo:hi + 1])
        out.append(CornerDelta(
            corner=c, loss=dl - dr,
            brake_early_m=(rb - lb) * lap.bin_m if lb is not None and rb is not None else None,
            min_speed_diff=lap_min - ref_min,
            throttle_late_m=(lt - rt) * lap.bin_m if lt is not None and rt is not None else None,
        ))
    return out


def describe(d: CornerDelta, name: str) -> str:
    """Engineer-style one-liner for a corner where time was lost."""
    if d.loss >= 1.5:
        # seconds, not tenths: that's a moment (off, spin, contact), not a technique problem
        return f"{cap(name)} cost you {d.loss:.1f} seconds there. Looked like a moment, shake it off."
    reasons = []
    if d.brake_early_m is not None and d.brake_early_m >= 8:
        reasons.append(f"you braked about {round(d.brake_early_m / 5) * 5:.0f} metres early")
    elif d.brake_early_m is not None and d.brake_early_m <= -8 and d.min_speed_diff < -2:
        reasons.append("you went in too deep and it cost you the exit")
    if d.min_speed_diff <= -3:
        reasons.append(f"apex speed was {abs(d.min_speed_diff):.0f} k down")
    if d.throttle_late_m is not None and d.throttle_late_m >= 10 and len(reasons) < 2:
        reasons.append("you were late back on the power")
    tenths = say_tenths(d.loss)
    if not reasons:
        return f"Lost {tenths} in {name}."
    return f"Lost {tenths} in {name}, " + " and ".join(reasons) + "."


def cap(s: str) -> str:
    """Capitalise the first letter only ("the Parabolica" -> "The Parabolica")."""
    return s[:1].upper() + s[1:]


def say_tenths(x: float) -> str:
    x = abs(x)
    if x < 0.15:
        return "a tenth"
    if x < 1.0:
        t = round(x * 10)
        words = {1: "a tenth", 2: "two tenths", 3: "three tenths", 4: "four tenths", 5: "half a second",
                 6: "six tenths", 7: "seven tenths", 8: "eight tenths", 9: "nine tenths", 10: "a second"}
        return words[t]
    return f"{x:.1f} seconds"


class Coach:
    """Keeps the reference lap and corner map, produces per-lap coaching."""

    def __init__(self, corner_names: dict[int, str] | None = None):
        self.ref: Trace | None = None
        self.ref_time: float | None = None
        self.corners: list[Corner] = []
        self.fixed_names = corner_names or {}
        self.names: dict[int, str] = dict(self.fixed_names)
        self.history: dict[int, list[float]] = {}   # corner -> recent losses
        self.track = ""
        self.track_length_m: float | None = None
        self.map_line = ""                           # "corner map" summary for the session log

    def set_track(self, name: str, length_m: float | None) -> None:
        self.track, self.track_length_m = name or "", length_m

    def name(self, c: Corner) -> str:
        return self.names.get(c.number, f"turn {c.number}")

    def set_reference(self, trace: Trace, lap_time: float) -> None:
        self.ref, self.ref_time = trace, lap_time
        self.corners = find_corners(trace)
        self._name_corners(trace.n)

    def _name_corners(self, n_bins: int) -> None:
        from .tracks import find_track, name_corners
        apexes = [c.apex / n_bins for c in self.corners]
        named = name_corners(apexes, self.track, self.track_length_m)
        self.names = {c.number: named[i] for i, c in enumerate(self.corners) if i in named}
        self.names.update(self.fixed_names)
        known = find_track(self.track, self.track_length_m) is not None
        parts = [f"{self.names.get(c.number, 'unnamed')} {a:.3f}" for c, a in zip(self.corners, apexes)]
        self.map_line = (f"corner map, {self.track or 'unknown track'}"
                         f"{'' if known else ' (not in tracks.toml, using turn numbers)'}: " + ", ".join(parts))

    def analyse(self, trace: Trace) -> list[CornerDelta]:
        if self.ref is None or trace is None:
            return []
        deltas = compare(trace, self.ref, self.corners)
        for d in deltas:
            h = self.history.setdefault(d.corner.number, [])
            h.append(d.loss)
            del h[:-5]
        return deltas

    def biggest_loss(self, deltas: list[CornerDelta], threshold: float = 0.08) -> CornerDelta | None:
        worst = max(deltas, key=lambda d: d.loss, default=None)
        return worst if worst and worst.loss >= threshold else None

    def biggest_gain(self, deltas: list[CornerDelta], threshold: float = 0.1) -> CornerDelta | None:
        best = min(deltas, key=lambda d: d.loss, default=None)
        return best if best and best.loss <= -threshold else None

    def repeat_offender(self, min_laps: int = 3, threshold: float = 0.07) -> tuple[Corner, float] | None:
        """A corner that's cost time on each of the last few laps."""
        worst = None
        for c in self.corners:
            h = self.history.get(c.number, [])[-min_laps:]
            if len(h) == min_laps and all(x >= threshold for x in h):
                avg = sum(h) / len(h)
                if worst is None or avg > worst[1]:
                    worst = (c, avg)
        return worst

    def summary(self) -> list[dict]:
        out = []
        for c in self.corners:
            h = self.history.get(c.number, [])
            if h:
                out.append({"corner": self.name(c), "avg_loss_last_laps_s": round(sum(h) / len(h), 3),
                            "apex_kph_ref": round(c.min_speed)})
        return sorted(out, key=lambda x: -x["avg_loss_last_laps_s"])
