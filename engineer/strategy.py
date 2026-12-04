"""Race strategy: the numbers a strategist feeds the race engineer.

* pit loss: estimated per sim, then measured from your own stops
* tyre degradation: seconds per lap lost with tyre age, from your clean laps
* stint limits: laps left on fuel / virtual energy / tyres
* stops needed and the pit window (earliest lap a stop still gets you to the end, latest lap you can reach)
* rejoin prediction: where you'd come out if you boxed now, and who you'd be racing
* undercut / overcut: whether fresh tyres beat the gap ahead, and the threat from the car behind
* cheap stops under safety car / FCY
* how much fuel / energy to take at the stop
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import mean

from .model import Car, Snapshot
from .tracker import Tracker

DEFAULT_PIT_LOSS = {"f1": 22.0, "lmu": 55.0, "iracing": 40.0, "mock": 30.0}
CAUTION_PIT_FACTOR = 0.45      # under SC/FCY the field is slow, so a stop costs roughly half
OUTLAP_PENALTY = 0.8           # cold tyres on the out-lap
MIN_TYRE_LIFE = 0.15           # don't plan to run tyres below 15 % tread


@dataclass
class Rejoin:
    position: int
    ahead: str | None              # car you'd rejoin behind
    gap_ahead: float | None        # seconds behind them
    behind: str | None             # car right behind you after the stop
    gap_behind: float | None
    traffic: bool                  # rejoining within 1.5 s of someone


@dataclass
class Plan:
    pit_loss: float
    pit_loss_measured: bool
    deg_per_lap: float | None
    stint_laps_done: int
    laps_remaining: float | None
    limit_laps: float | None           # laps left before fuel/energy/tyres force a stop
    limit_reason: str | None           # "fuel" | "energy" | "tyres"
    full_stint_laps: float | None      # how far a fresh tank / fresh tyres go
    stops_needed: int | None
    window: tuple[int, int] | None     # (earliest lap, latest lap) to box
    rejoin: Rejoin | None
    undercut_gain: float | None        # what fresh tyres would gain over one lap vs the car ahead
    fuel_to_add_l: float | None = None
    energy_target: float | None = None
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        r = lambda x, n=1: None if x is None else round(x, n)
        d = {
            "pit_loss_s": r(self.pit_loss), "pit_loss_measured": self.pit_loss_measured,
            "tyre_deg_s_per_lap": r(self.deg_per_lap, 3), "stint_laps_done": self.stint_laps_done,
            "laps_remaining": r(self.laps_remaining), "laps_until_forced_stop": r(self.limit_laps),
            "forced_by": self.limit_reason, "full_stint_laps": r(self.full_stint_laps),
            "stops_needed": self.stops_needed, "pit_window_laps": self.window,
            "undercut_gain_s": r(self.undercut_gain, 2), "fuel_to_add_l": r(self.fuel_to_add_l),
            "energy_fill_target_pct": r(self.energy_target * 100 if self.energy_target else None, 0),
        }
        if self.rejoin:
            d["if_box_now_rejoin"] = {"position": self.rejoin.position, "behind_car": self.rejoin.ahead,
                                      "gap_to_it_s": r(self.rejoin.gap_ahead), "car_behind": self.rejoin.behind,
                                      "gap_behind_s": r(self.rejoin.gap_behind), "in_traffic": self.rejoin.traffic}
        return d


def race_distance(c: Car) -> float | None:
    if c.lap is None or c.lap_pct is None:
        return None
    return (c.lap - 1) + c.lap_pct


class Strategist:
    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        self.cfg_pit_loss = cfg.get("pit_loss_s")
        self.measured_losses: list[float] = []
        self.plan: Plan | None = None
        self._last_pit_state: dict[int, bool] = {}
        self.events: list[tuple[str, Car]] = []    # ("pitted", car) for cars near us

    # ------------------------------------------------------------------ inputs
    def pit_loss(self, s: Snapshot) -> tuple[float, bool]:
        if self.measured_losses:
            return mean(self.measured_losses[-3:]), True
        if self.cfg_pit_loss:
            return float(self.cfg_pit_loss), False
        return DEFAULT_PIT_LOSS.get(s.sim, 30.0), False

    def on_lap(self, tr: Tracker) -> None:
        """Measure pit loss after an in-lap + out-lap pair."""
        laps = tr.laps
        if len(laps) >= 3 and laps[-1].pit and laps[-2].pit and not laps[-3].pit and not laps[-1].caution:
            ref = [l.time for l in tr.clean_laps(5) if l.time > 0]
            if ref:
                loss = laps[-1].time + laps[-2].time - 2 * mean(ref)
                if 5 < loss < 180:
                    self.measured_losses.append(loss)

    def deg(self, tr: Tracker) -> float | None:
        """Lap time lost per lap of tyre age, from the current stint's clean laps (skip warm-up laps)."""
        stint = [l for l in tr.laps if l.number >= tr.stint_start_lap + 1 and l.clean and l.valid and l.time > 0]
        if len(stint) < 4:
            stint = [l for l in tr.laps if l.clean and l.valid and l.time > 0][-8:]
        if len(stint) < 4:
            return None
        xs = [l.number for l in stint]
        ys = [l.time for l in stint]
        mx, my = mean(xs), mean(ys)
        # trim outliers (traffic, mistakes) before fitting
        resid = sorted(abs(y - my) for y in ys)
        cut = resid[int(len(resid) * 0.8)] + 0.3
        pts = [(x, y) for x, y in zip(xs, ys) if abs(y - my) <= cut]
        if len(pts) < 4:
            return None
        mx, my = mean(p[0] for p in pts), mean(p[1] for p in pts)
        den = sum((x - mx) ** 2 for x, _ in pts)
        if den == 0:
            return None
        slope = sum((x - mx) * (y - my) for x, y in pts) / den
        return max(0.0, min(slope, 1.5))

    def tyre_laps_left(self, tr: Tracker) -> tuple[float | None, float | None]:
        """(laps of tyre life left, wear per lap)."""
        laps = [l for l in tr.laps if l.number >= tr.stint_start_lap and l.tyre_wear and None not in l.tyre_wear]
        if len(laps) < 2:
            return None, None
        w0, w1 = min(laps[0].tyre_wear), min(laps[-1].tyre_wear)
        n = laps[-1].number - laps[0].number
        if n <= 0:
            return None, None
        rate = (w0 - w1) / n
        if rate <= 1e-4:
            return None, rate
        return max(0.0, (w1 - MIN_TYRE_LIFE) / rate), rate

    # ------------------------------------------------------------------ rejoin
    def rejoin(self, s: Snapshot, avg_lap: float, loss: float) -> Rejoin | None:
        me = next((c for c in s.cars if c.is_player), None)
        if me is None or race_distance(me) is None or not s.position:
            return None
        my_d = race_distance(me)
        rivals = []
        for c in s.cars:
            if c.is_player or c.in_pit or race_distance(c) is None:
                continue
            if s.car_class and c.car_class and c.car_class != s.car_class:
                continue
            gap = (my_d - race_distance(c)) * avg_lap       # + = they're behind us
            rivals.append((gap, c))
        # After the stop we're `loss` seconds further back.
        after = [(g - loss, c) for g, c in rivals]           # + = still behind us after stop
        passed = [c for g, c in after if g < 0 and g + loss > 0]
        new_pos = (s.class_position or s.position) + len(passed)
        ahead = max(((g, c) for g, c in after if g < 0), default=None, key=lambda x: x[0])
        behind = min(((g, c) for g, c in after if g >= 0), default=None, key=lambda x: x[0])
        ga = -ahead[0] if ahead else None
        gb = behind[0] if behind else None
        return Rejoin(new_pos, ahead[1].name if ahead else None, ga, behind[1].name if behind else None, gb,
                      traffic=bool((ga is not None and ga < 1.5) or (gb is not None and gb < 1.5)))

    # ------------------------------------------------------------------ plan
    def update(self, s: Snapshot, tr: Tracker) -> Plan | None:
        self._watch_rivals(s)
        if not s.is_race:
            self.plan = None
            return None
        loss, measured = self.pit_loss(s)
        if s.is_caution:
            loss *= CAUTION_PIT_FACTOR
        avg = tr.avg_lap
        rem = tr.laps_remaining()
        fs, es = tr.fuel_status(), tr.energy_status()
        deg = self.deg(tr)
        tyre_left, _ = self.tyre_laps_left(tr)

        limits = []
        if es:
            limits.append((es["laps_left"], "energy", 1.0 / es["per_lap"]))
        elif fs and s.sim != "f1":                      # F1 has no refuelling
            full = (s.fuel_capacity_l or s.fuel_l) / fs["per_lap"]
            limits.append((fs["laps_left"], "fuel", full))
        if tyre_left is not None:
            _, rate = self.tyre_laps_left(tr)
            limits.append((tyre_left, "tyres", (1 - MIN_TYRE_LIFE) / rate if rate else None))
        limit = min(limits, key=lambda x: x[0]) if limits else None
        limit_laps, reason, _ = limit if limit else (None, None, None)
        fulls = [f for _, _, f in limits if f]
        full_stint = min(fulls) if fulls else None

        stops = window = None
        if rem is not None and limit_laps is not None and full_stint:
            if limit_laps >= rem:
                stops = 0
            else:
                stops = max(1, math.ceil((rem - limit_laps) / max(full_stint - 0.5, 1)))
                earliest = s.lap + max(0, math.ceil(rem - full_stint * stops + 0.3))
                latest = s.lap + max(0, math.floor(limit_laps - 0.3))
                window = (min(earliest, latest), latest)
        elif s.pit_window:
            window = s.pit_window
            stops = 1 if s.lap <= s.pit_window[1] else None

        rejoin = self.rejoin(s, avg, loss) if avg else None
        age = tr.stint_laps
        ug = deg * age - OUTLAP_PENALTY if deg is not None and age > 3 else None

        fuel_add = energy_target = None
        if stops == 1 and window:
            fuel_add, energy_target = self.fill_for_stop(tr, max(s.lap, window[0]))

        self.plan = Plan(loss, measured, deg, age, rem, limit_laps, reason, full_stint, stops, window,
                         rejoin, ug, fuel_add, energy_target)
        return self.plan

    def fill_for_stop(self, tr: Tracker, stop_lap: int) -> tuple[float | None, float | None]:
        """Fuel (litres) and energy fraction to take at a stop on `stop_lap` to reach the flag, plus half a lap."""
        s = tr.snap
        rem_total = tr.laps_remaining()
        if s is None or rem_total is None:
            return None, None
        laps_after = max(0.0, rem_total - (stop_lap - s.lap + 1 - (s.lap_pct or 0)))
        fuel = energy = None
        fs, es = tr.fuel_status(), tr.energy_status()
        if fs and s.sim != "f1":
            fuel = min(s.fuel_capacity_l or 999, (laps_after + 0.5) * fs["per_lap"])
        if es:
            energy = min(1.0, (laps_after + 0.4) * es["per_lap"])
        return fuel, energy

    # ------------------------------------------------------------------ rivals
    def _watch_rivals(self, s: Snapshot) -> None:
        """Note when a car near us (two places either side, same class) dives into the pits."""
        self.events = []
        me = s.class_position or s.position
        for c in s.cars:
            if c.is_player:
                continue
            was = self._last_pit_state.get(c.idx, False)
            self._last_pit_state[c.idx] = c.in_pit
            if c.in_pit and not was and me and c.position:
                if s.car_class and c.car_class and c.car_class != s.car_class:
                    continue
                pos = c.class_position or c.position
                if abs(pos - me) <= 2:
                    self.events.append(("pitted", c))
