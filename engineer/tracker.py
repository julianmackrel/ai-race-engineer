"""Turns a stream of Snapshots into lap history and the numbers an engineer works from:
fuel per lap, laps of fuel left, what's needed to finish, gap trends, stint length,
and a distance-based trace of every lap for corner coaching."""
from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean

from .model import Flag, Snapshot

BIN_M = 5.0


class Trace:
    """Lap telemetry resampled onto fixed distance bins."""

    def __init__(self, n_bins: int, bin_m: float):
        self.n = n_bins
        self.bin_m = bin_m
        self.time = [None] * n_bins      # seconds since lap start
        self.speed = [None] * n_bins     # km/h
        self.throttle = [None] * n_bins
        self.brake = [None] * n_bins
        self._last_bin = None
        self._last_time = None

    def add(self, pct: float, t_lap: float, speed: float, throttle: float, brake: float) -> None:
        b = int(pct * self.n)
        if not 0 <= b < self.n:
            return
        if self._last_bin is not None and b > self._last_bin + 1 and b - self._last_bin < self.n // 4:
            # fill the bins we skipped by interpolating time
            lb, lt = self._last_bin, self._last_time
            for k in range(lb + 1, b):
                f = (k - lb) / (b - lb)
                self.time[k] = lt + (t_lap - lt) * f
                self.speed[k] = self.speed[lb]
                self.throttle[k] = throttle
                self.brake[k] = brake
        if self.time[b] is None:
            self.time[b] = t_lap
        self.speed[b], self.throttle[b], self.brake[b] = speed, throttle, brake
        self._last_bin, self._last_time = b, t_lap

    def coverage(self) -> float:
        return sum(1 for x in self.time if x is not None) / self.n

    def finalize(self) -> None:
        """Fill any remaining holes by nearest neighbour so comparisons don't hit None."""
        for arr in (self.time, self.speed, self.throttle, self.brake):
            last = next((x for x in arr if x is not None), 0.0)
            for i, x in enumerate(arr):
                if x is None:
                    arr[i] = last
                else:
                    last = x


@dataclass
class LapRecord:
    number: int
    time: float
    valid: bool
    fuel_used: float | None = None
    energy_used: float | None = None
    sectors: list[float | None] = field(default_factory=lambda: [None, None, None])
    position: int | None = None
    gap_ahead: float | None = None
    gap_behind: float | None = None
    car_ahead: str | None = None
    car_behind: str | None = None
    pit: bool = False
    caution: bool = False
    trace: Trace | None = None
    tyre_temps: list[float | None] = field(default_factory=list)
    tyre_wear: list[float | None] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        """Representative race lap: no pit, no caution, not the first lap."""
        return not self.pit and not self.caution and self.number > 1


class Tracker:
    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.laps: list[LapRecord] = []
        self.snap: Snapshot | None = None
        self.prev: Snapshot | None = None
        self._lap_no = None
        self._lap_start_t = None
        self._lap_start_fuel = None
        self._lap_start_energy = None
        self._sector = None
        self._sector_start_t = None
        self._cur_sectors = [None, None, None]
        self._pit_this_lap = False
        self._caution_this_lap = False
        self._invalid_this_lap = False
        self._trace: Trace | None = None
        self._pending: LapRecord | None = None
        self._pending_since = None
        self._pending_prev_last = None
        self.best: LapRecord | None = None
        self.stint_start_lap = 1
        self.session_key = None
        self.completed: list[LapRecord] = []   # laps finalised since last poll

    # -- ingest -----------------------------------------------------------
    def update(self, s: Snapshot) -> list[LapRecord]:
        key = (s.sim, s.session, s.track, s.car_name)
        if key != self.session_key:
            self.reset()
            self.session_key = key
        self.prev, self.snap = self.snap, s
        self.completed = []

        if self._lap_no is None:
            self._start_lap(s)

        if s.lap != self._lap_no and s.lap > (self._lap_no or 0):
            self._finish_lap(s)
            self._start_lap(s)
        elif s.lap < (self._lap_no or 0):   # restart / flashback
            self._start_lap(s)

        # sectors
        if s.sector is not None and s.sector != self._sector:
            if self._sector is not None and self._sector_start_t is not None and s.sector == self._sector + 1:
                self._cur_sectors[self._sector] = s.t - self._sector_start_t
            self._sector, self._sector_start_t = s.sector, s.t

        if s.in_pit_lane:
            self._pit_this_lap = True
            self.stint_start_lap = s.lap + 1
        if s.is_caution:
            self._caution_this_lap = True
        if s.current_lap_invalid:
            self._invalid_this_lap = True

        if self._trace is not None and s.lap_pct is not None and self._lap_start_t is not None:
            self._trace.add(s.lap_pct, s.t - self._lap_start_t, s.speed_kph, s.throttle, s.brake)

        self._resolve_pending(s)
        return self.completed

    def _start_lap(self, s: Snapshot) -> None:
        self._lap_no = s.lap
        self._lap_start_t = s.t - (s.current_lap_time or 0.0) if s.current_lap_time is not None else s.t
        self._lap_start_fuel = s.fuel_l
        self._lap_start_energy = s.virtual_energy
        self._cur_sectors = [None, None, None]
        self._sector_start_t = s.t
        self._sector = 0
        self._pit_this_lap = s.in_pit_lane
        self._caution_this_lap = s.is_caution
        self._invalid_this_lap = False
        n = int((s.track_length_m or 5000.0) / BIN_M)
        self._trace = Trace(n, BIN_M)

    def _finish_lap(self, s: Snapshot) -> None:
        own_time = s.t - (s.current_lap_time or 0.0) - self._lap_start_t if self._lap_start_t is not None else None
        if self._sector == 2 and self._sector_start_t is not None and own_time is not None:
            self._cur_sectors[2] = (s.t - (s.current_lap_time or 0.0)) - self._sector_start_t
        prev = self.prev
        rec = LapRecord(
            number=self._lap_no, time=own_time or 0.0, valid=not self._invalid_this_lap,
            fuel_used=(self._lap_start_fuel - s.fuel_l) if self._lap_start_fuel is not None and s.fuel_l is not None else None,
            energy_used=(self._lap_start_energy - s.virtual_energy)
            if self._lap_start_energy is not None and s.virtual_energy is not None else None,
            sectors=list(self._cur_sectors), position=s.position, gap_ahead=s.gap_ahead, gap_behind=s.gap_behind,
            car_ahead=s.car_ahead, car_behind=s.car_behind, pit=self._pit_this_lap or s.in_pit_lane, caution=self._caution_this_lap, trace=self._trace,
            tyre_temps=[w.surface_c for w in s.wheels], tyre_wear=[w.wear for w in s.wheels],
        )
        if rec.fuel_used is not None and rec.fuel_used < -0.5:   # refuelled
            rec.fuel_used, rec.pit = None, True
        if rec.energy_used is not None and rec.energy_used < -0.01:
            rec.energy_used, rec.pit = None, True
        # Prefer the sim's official lap time; it can arrive a few frames late.
        self._pending = rec
        self._pending_since = s.t
        self._pending_prev_last = prev.last_lap_time if prev else None

    def _resolve_pending(self, s: Snapshot) -> None:
        rec = self._pending
        if rec is None:
            return
        official = s.last_lap_time
        fresh = official is not None and official != self._pending_prev_last and official > 0
        if fresh or s.t - self._pending_since > 2.5:
            if fresh and (rec.time <= 0 or abs(official - rec.time) < 5):
                rec.time = official
            if rec.trace is not None:
                if rec.trace.coverage() > 0.9:
                    rec.trace.finalize()
                else:
                    rec.trace = None
            self.laps.append(rec)
            self.completed.append(rec)
            if rec.valid and rec.number > 1 and not rec.pit and rec.time > 0 and (self.best is None or rec.time < self.best.time):
                self.best = rec
            self._pending = None

    # -- derived numbers -------------------------------------------------
    def clean_laps(self, n: int = 5) -> list[LapRecord]:
        return [l for l in self.laps if l.clean][-n:]

    def _per_lap(self, attr: str, floor: float, ceiling: float | None) -> list[float]:
        """Consumption samples we trust: never lap 1 (the sim often sets race fuel at the start, so the
        'used' figure is nonsense), never a pit lap, green laps preferred, outliers dropped."""
        def ok(l, v):
            return v is not None and v > floor and (ceiling is None or v < ceiling)
        vals = [getattr(l, attr) for l in self.clean_laps(4) if ok(l, getattr(l, attr))]
        if not vals:   # nothing green yet: accept caution laps, still not lap 1 or pit laps
            vals = [getattr(l, attr) for l in self.laps[-3:]
                    if l.number > 1 and not l.pit and ok(l, getattr(l, attr))]
        if len(vals) >= 3:
            med = sorted(vals)[len(vals) // 2]
            vals = [v for v in vals if 0.5 * med <= v <= 1.6 * med] or vals
        return vals

    @property
    def fuel_per_lap(self) -> float | None:
        cap = self.snap.fuel_capacity_l if self.snap else None
        vals = self._per_lap("fuel_used", 0.05, cap * 0.5 if cap else None)
        return mean(vals) if vals else None

    @property
    def energy_per_lap(self) -> float | None:
        vals = self._per_lap("energy_used", 0.001, 0.5)
        return mean(vals) if vals else None

    @property
    def consumption_laps(self) -> int:
        """How many laps the fuel/energy figure is based on (confidence for urgent calls)."""
        return len(self._per_lap("energy_used", 0.001, 0.5) or self._per_lap("fuel_used", 0.05, None))

    @property
    def avg_lap(self) -> float | None:
        vals = [l.time for l in self.clean_laps(5) if l.time > 0]
        if not vals and self.laps:
            vals = [l.time for l in self.laps[-3:] if l.time > 0]
        return mean(vals) if vals else None

    def laps_remaining(self) -> float | None:
        s = self.snap
        if not s:
            return None
        done = (s.lap - 1) + (s.lap_pct or 0.0)
        by_laps = max(0.0, s.laps_total - done) if s.laps_total else None
        by_time = None
        if s.time_remaining is not None and self.avg_lap:
            # timed race: you finish the lap you're on when time expires
            by_time = max(0.0, s.time_remaining / self.avg_lap + (1 - (s.lap_pct or 0)))
        known = [x for x in (by_laps, by_time) if x is not None]
        return min(known) if known else None     # whichever limit ends the race first

    def fuel_status(self) -> dict | None:
        s, fpl = self.snap, self.fuel_per_lap
        if not s or s.fuel_l is None or not fpl:
            return None
        out = {"fuel_l": s.fuel_l, "per_lap": fpl, "laps_left": s.fuel_l / fpl}
        rem = self.laps_remaining()
        if rem is not None and s.is_race:
            need = rem * fpl
            out.update(remaining_laps=rem, needed_l=need, margin_l=s.fuel_l - need,
                       margin_laps=(s.fuel_l - need) / fpl,
                       target_per_lap=s.fuel_l / rem if rem > 0.3 else None)
        return out

    def energy_status(self) -> dict | None:
        s, epl = self.snap, self.energy_per_lap
        if not s or s.virtual_energy is None or not epl:
            return None
        out = {"energy": s.virtual_energy, "per_lap": epl, "laps_left": s.virtual_energy / epl}
        rem = self.laps_remaining()
        if rem is not None and s.is_race:
            out.update(remaining_laps=rem, margin_laps=s.virtual_energy / epl - rem,
                       target_per_lap=s.virtual_energy / rem if rem > 0.3 else None)
        return out

    def gap_trend(self, which: str = "ahead", laps: int = 3) -> float | None:
        """Change in gap per lap over the last few laps (negative = gap shrinking).
        Only laps against the same car count, so an overtake doesn't look like a 2 s swing."""
        recent = [l for l in self.laps[-(laps + 1):] if not l.caution and not l.pit]
        if not recent:
            return None
        car = getattr(recent[-1], f"car_{which}")
        vals = [getattr(l, f"gap_{which}") for l in recent if getattr(l, f"car_{which}") == car]
        vals = [v for v in vals if v is not None]
        if len(vals) < 2:
            return None
        return (vals[-1] - vals[0]) / (len(vals) - 1)

    def last_gap_change(self, which: str = "ahead") -> float | None:
        if len(self.laps) < 2:
            return None
        l1, l2 = self.laps[-2], self.laps[-1]
        a, b = getattr(l1, f"gap_{which}"), getattr(l2, f"gap_{which}")
        if a is None or b is None or l2.caution or l1.pit or l2.pit:
            return None
        if getattr(l1, f"car_{which}") != getattr(l2, f"car_{which}"):
            return None
        return b - a

    def best_sectors(self) -> list[float | None]:
        out = []
        for i in range(3):
            vals = [l.sectors[i] for l in self.laps if l.valid and l.sectors[i] and l.number > 1 and not l.pit]
            out.append(min(vals) if vals else None)
        return out

    @property
    def stint_laps(self) -> int:
        return max(0, (self.snap.lap if self.snap else 1) - self.stint_start_lap)

    def summary(self) -> dict:
        """Compact state for the LLM and for status displays."""
        s = self.snap
        if not s:
            return {"connected": False}
        r = lambda x, n=1: None if x is None else round(x, n)
        return {
            "sim": s.sim, "session": s.session.value, "track": s.track, "car": s.car_name, "class": s.car_class,
            "lap": s.lap, "laps_total": s.laps_total, "time_remaining_s": r(s.time_remaining, 0),
            "laps_remaining_est": r(self.laps_remaining()),
            "position": s.position, "class_position": s.class_position, "cars": s.num_cars,
            "gap_ahead_s": r(s.gap_ahead, 2), "car_ahead": s.car_ahead,
            "gap_behind_s": r(s.gap_behind, 2), "car_behind": s.car_behind,
            "gap_ahead_trend_per_lap": r(self.gap_trend("ahead"), 2),
            "gap_behind_trend_per_lap": r(self.gap_trend("behind"), 2),
            "last_laps": [{"lap": l.number, "time": r(l.time, 3), "valid": l.valid, "pit": l.pit,
                           "caution": l.caution} for l in self.laps[-6:]],
            "best_lap": r(self.best.time, 3) if self.best else r(s.best_lap_time, 3),
            "best_sectors": [r(x, 3) for x in self.best_sectors()],
            "fuel": {k: r(v, 2) for k, v in (self.fuel_status() or {}).items()},
            "virtual_energy": {k: r(v, 3) for k, v in (self.energy_status() or {}).items()},
            "tyres": {
                "compound": s.tyre_compound, "age_laps": s.tyre_age_laps, "stint_laps": self.stint_laps,
                "surface_temp_c": {n: r(w.surface_c, 0) for n, w in zip(("FL", "FR", "RL", "RR"), s.wheels)},
                "optimal_c": next((r(w.optimal_c, 0) for w in s.wheels if w.optimal_c), None),
                "pressure_kpa": {n: r(w.pressure_kpa, 0) for n, w in zip(("FL", "FR", "RL", "RR"), s.wheels)},
                "wear_remaining_pct": {n: r(w.wear * 100 if w.wear is not None else None, 0)
                                       for n, w in zip(("FL", "FR", "RL", "RR"), s.wheels)},
                "brake_temp_c": {n: r(w.brake_c, 0) for n, w in zip(("FL", "FR", "RL", "RR"), s.wheels)},
            },
            "flag": s.flag.value, "in_pit_lane": s.in_pit_lane, "damage": s.damage,
            "penalties": s.penalties, "track_limit_warnings": s.track_limit_warnings, "incidents": s.incidents,
            "weather": {"rain": r(s.rain, 2), "wetness": r(s.track_wetness, 2), "rain_forecast_pct": s.rain_forecast_pct,
                        "air_c": r(s.air_temp_c, 0), "track_c": r(s.track_temp_c, 0)},
            "pit_window": s.pit_window, "battery": r(s.battery, 2),
        }
