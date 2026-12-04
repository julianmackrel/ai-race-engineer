"""A synthetic sim for testing and demos without a game running.

It drives a car round a made-up 4.8 km circuit with 9 corners, with lap-to-lap
driver variation (braking early, over-slowing at a corner), opponents, fuel
burn, virtual energy, tyre warm-up and wear, a local yellow and a safety car.
`speed` > 1 runs faster than real time.
"""
from __future__ import annotations

import math
import random
import time

from ..model import Car, Flag, SessionType, Snapshot, Wheel
from .base import SimSource

TRACK_LEN = 4800.0
VMAX = 290 / 3.6
# (apex distance m, apex speed km/h)
CORNERS = [(420, 95), (900, 165), (1350, 120), (1900, 210), (2350, 80),
           (2900, 140), (3400, 185), (3900, 110), (4500, 150)]
BRAKE_DECEL = 16.0   # m/s^2
ACCEL = 7.5


class MockSource(SimSource):
    name = "mock"

    def __init__(self, speed: float = 1.0, seed: int | None = None, laps: int = 15,
                 session: SessionType = SessionType.RACE, sc_lap: int | None = 7, start_fuel: float = 34.0):
        self.speed = speed
        self.rng = random.Random(seed)
        self.laps_total = laps
        self.session = session
        self.sc_lap = sc_lap
        self.t = 0.0
        self.d = 0.0             # total distance
        self.v = 30.0
        self.fuel = start_fuel
        self.energy = 1.0
        self.wear = [1.0] * 4
        self.temps = [45.0] * 4
        self.brake_temp = [200.0] * 4
        self.lap_start_t = 0.0
        self.last_lap = None
        self.best_lap = None
        self.lap_invalid = False
        self.throttle = 0.0
        self.brake_pedal = 0.0
        self._wall = None
        self._new_lap_errors()
        self.opps = [dict(name=n, base=80.6 + i * 0.12 + self.rng.uniform(-0.5, 0.9), d=-(i - 2) * 45.0)
                     for i, n in enumerate(["Verhoeven", "Okafor", "Lindqvist", "Moreau", "Tanaka",
                                            "Ruiz", "Becker", "Novak", "Hart", "Silva"])]
        for o in self.opps:
            o["lap_time"] = o["base"]
            o["age"] = 0
            o["pit_lap"] = self.rng.randint(max(2, laps // 2 - 3), max(3, laps // 2 + 3)) if laps >= 18 else None
            o["pit_until"] = None
        self.track_limits = 0
        self.in_pit = False
        self.pit_request = False   # set True to make the mock car take the next pit entry

    def connect(self) -> bool:
        return True

    # -- physics ------------------------------------------------------
    def _new_lap_errors(self):
        # per-corner (apex speed factor, braking decel factor)
        self.err = []
        for _ in CORNERS:
            sp = 1.0 + self.rng.gauss(0, 0.012)
            br = 1.0
            if self.rng.random() < 0.25:     # a mistake: brake early / over-slow
                sp -= self.rng.uniform(0.03, 0.08)
                br = self.rng.uniform(0.75, 0.9)
            self.err.append((sp, br))

    @property
    def lap(self) -> int:
        return int(self.d // TRACK_LEN) + 1

    @property
    def lap_d(self) -> float:
        return self.d % TRACK_LEN

    def _caution(self) -> bool:
        return self.sc_lap is not None and self.sc_lap <= self.lap < self.sc_lap + 2

    def target_speed(self, ld: float) -> tuple[float, bool]:
        """Target speed at lap distance and whether we're in a braking zone."""
        best, braking = VMAX, False
        for (apex, vk), (sf, bf) in zip(CORNERS, self.err):
            vmin = vk / 3.6 * sf
            for off in (-TRACK_LEN, 0, TRACK_LEN):
                dist = apex + off - ld
                if dist >= 0:
                    v = math.sqrt(vmin ** 2 + 2 * BRAKE_DECEL * bf * dist)
                    if v < best:
                        best, braking = v, True
                else:
                    v = math.sqrt(vmin ** 2 + 2 * ACCEL * -dist)
                    if v < best:
                        best, braking = v, False
        best *= 1.0 - 0.06 * (1.0 - sum(self.wear) / 4)     # worn tyres -> slower everywhere
        if self._caution():
            best = min(best, 160 / 3.6)
        if self.in_pit:
            best = min(best, 60 / 3.6)
        return best, braking

    def step(self, dt: float) -> None:
        ld = self.lap_d
        tgt, braking = self.target_speed(ld)
        if self.v > tgt:
            self.v = max(tgt, self.v - BRAKE_DECEL * 1.3 * dt)
        else:
            self.v = min(tgt, self.v + ACCEL * dt)
        self.brake_pedal = 1.0 if braking and self.v > tgt - 0.5 and tgt < VMAX - 1 else 0.0
        self.throttle = 0.0 if self.brake_pedal else (1.0 if self.v < tgt - 0.3 or tgt >= VMAX - 1 else 0.6)
        prev_lap = self.lap
        ld_before = self.lap_d
        self.d += self.v * dt
        if self.pit_request and not self.in_pit and ld_before < 4650 <= self.lap_d:
            self.in_pit = True
        if self.in_pit and 450 <= self.lap_d < 900:
            self.in_pit, self.pit_request = False, False
            self.energy, self.fuel = 1.0, 34.0
            self.wear, self.temps = [1.0] * 4, [60.0] * 4
            self.t += 22.0   # stationary time
        self.t += dt
        burn = 0.00055 * self.v * dt * (0.4 + 0.6 * self.throttle)
        self.fuel = max(0.0, self.fuel - burn)
        self.energy = max(0.0, self.energy - burn / 34.0)
        heat = 0.9 * (self.v / VMAX) * (1 if self.brake_pedal or self.throttle < 1 else 0.4)
        for i in range(4):
            self.temps[i] += dt * (heat * (1.15 if i < 2 else 1.0) * 1.2 - (self.temps[i] - 40) * 0.012)
            self.brake_temp[i] += dt * (self.brake_pedal * 140 - (self.brake_temp[i] - 150) * 0.05)
            self.wear[i] = max(0.0, self.wear[i] - dt * self.v * 0.0000032 * (1.2 if i < 2 else 1.0))
        if self.rng.random() < dt * 0.0007:
            self.lap_invalid = True
            self.track_limits += 1
        for o in self.opps:
            olap = int(o["d"] // TRACK_LEN) + 1
            if o["pit_lap"] and olap == o["pit_lap"] and o["pit_until"] is None and o["d"] % TRACK_LEN > 4650:
                o["pit_until"] = self.t + 30.0      # ~30 s pit loss, like ours
            pitting = o["pit_until"] is not None and self.t < o["pit_until"]
            if o["pit_until"] is not None and not pitting and o.get("age", 0) > 0 and o["pit_lap"]:
                o["age"], o["pit_lap"] = 0, None
            o["in_pit"] = pitting
            factor = 0.12 if pitting else (0.55 if self._caution() else 1.0)
            # follow the same speed profile as us (brake for corners), scaled to their pace,
            # so the pack behaves like real cars instead of ghosts sliding past in every corner
            v_t, _ = self.target_speed(o["d"] % TRACK_LEN)
            o["d"] += v_t * (81.0 / o["lap_time"]) * dt * factor
        if self.lap != prev_lap:
            lt = self.t - self.lap_start_t
            self.last_lap = lt
            if not self.lap_invalid and prev_lap > 1 and (self.best_lap is None or lt < self.best_lap):
                self.best_lap = lt
            self.lap_start_t = self.t
            self.lap_invalid = False
            self._new_lap_errors()
            for o in self.opps:
                o["age"] = o.get("age", 0) + 1
                o["lap_time"] = o["base"] + self.rng.gauss(0, 0.3) + o["age"] * 0.09   # tyre deg

    def read(self) -> Snapshot | None:
        now = time.monotonic()
        if self._wall is None:
            self._wall = now
        elapsed = (now - self._wall) * self.speed
        self._wall = now
        while elapsed > 0:
            h = min(0.02, elapsed)
            self.step(h)
            elapsed -= h
        return self.snapshot()

    def snapshot(self) -> Snapshot:
        my_total = self.d
        order = sorted([("me", my_total)] + [(o["name"], o["d"]) for o in self.opps], key=lambda x: -x[1])
        pos = next(i for i, x in enumerate(order) if x[0] == "me") + 1
        avg_v = TRACK_LEN / 98.0
        gap_ahead = (order[pos - 2][1] - my_total) / avg_v if pos > 1 else None
        gap_behind = (my_total - order[pos][1]) / avg_v if pos < len(order) else None
        cars = [Car(idx=0, name="You", position=pos, lap=self.lap, lap_pct=self.lap_d / TRACK_LEN, is_player=True)]
        # Spotter: rivals within a car length are alongside (side alternates by car), a bit further back is "behind"
        spot_l = spot_r = 0
        spot_b = None
        for i, o in enumerate(self.opps):
            if o.get("in_pit"):
                continue
            dd = o["d"] - my_total
            if abs(dd) < 4.8:
                if i % 2:
                    spot_l += 1
                else:
                    spot_r += 1
            elif -18.8 < dd <= -4.8:
                spot_b = -dd - 4.8 if spot_b is None else min(spot_b, -dd - 4.8)
        for i, o in enumerate(self.opps):
            rank = next(j for j, x in enumerate(order) if x[0] == o["name"]) + 1
            cars.append(Car(idx=i + 1, name=o["name"], position=rank, lap=int(o["d"] // TRACK_LEN) + 1,
                            lap_pct=(o["d"] % TRACK_LEN) / TRACK_LEN, last_lap=o["lap_time"],
                            in_pit=o.get("in_pit", False)))
        ld = self.lap_d
        sector = 0 if ld < 1600 else (1 if ld < 3200 else 2)
        flag = Flag.GREEN
        yellow = (False, False, False)
        if self._caution():
            flag = Flag.SC
        elif self.lap == 4 and 1500 < ld < 3500:
            flag, yellow = Flag.YELLOW, (False, True, False)
        if self.lap > self.laps_total:
            flag = Flag.CHEQUERED
        steer = 0.0
        for apex, _ in CORNERS:
            if abs(ld - apex) < 120:
                steer = 0.5 * (1 - abs(ld - apex) / 120)
        return Snapshot(
            sim=self.name, t=self.t, session=self.session, track="Mockingbird Park",
            track_length_m=TRACK_LEN, car_name="Mock GT3", car_class="GT3",
            laps_total=self.laps_total, lap=self.lap, lap_dist_m=ld, lap_pct=ld / TRACK_LEN, sector=sector,
            current_lap_time=self.t - self.lap_start_t, last_lap_time=self.last_lap, best_lap_time=self.best_lap,
            current_lap_invalid=self.lap_invalid, position=pos, num_cars=len(order),
            gap_ahead=gap_ahead, gap_behind=gap_behind,
            car_ahead=order[pos - 2][0] if pos > 1 else None,
            car_behind=order[pos][0] if pos < len(order) else None,
            spot_left=spot_l, spot_right=spot_r, spot_behind_m=spot_b,
            speed_kph=self.v * 3.6, throttle=self.throttle, brake=self.brake_pedal, steer=steer, gear=4,
            fuel_l=self.fuel, fuel_capacity_l=100.0, virtual_energy=self.energy,
            wheels=[Wheel(surface_c=self.temps[i], pressure_kpa=165 + (self.temps[i] - 45) * 0.35,
                          wear=self.wear[i], brake_c=self.brake_temp[i], optimal_c=88.0) for i in range(4)],
            tyre_compound="medium", flag=flag, yellow_sectors=yellow, track_limit_warnings=self.track_limits,
            in_pit_lane=self.in_pit, pit_limiter=self.in_pit, rain=0.0, air_temp_c=22.0, track_temp_c=31.0, cars=cars,
        )
