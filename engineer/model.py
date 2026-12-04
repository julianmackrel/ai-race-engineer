"""Sim-agnostic data model.

Every sim adapter converts its native telemetry into a `Snapshot`. Everything
downstream (tracker, coach, radio rules, LLM brain) only ever sees Snapshots,
so adding a new sim means writing one adapter and nothing else.

Conventions
-----------
* Times are seconds (float). Unknown values are None, never 0, so the
  engineer can tell "no data" apart from "zero".
* Wheels are always ordered FL, FR, RL, RR.
* Tyre wear is the fraction of tread *remaining* (1.0 = new).
* Fuel is litres. Virtual energy / battery are fractions 0..1.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class SessionType(str, Enum):
    PRACTICE = "practice"
    QUALIFYING = "qualifying"
    RACE = "race"
    UNKNOWN = "unknown"


class Flag(str, Enum):
    GREEN = "green"
    YELLOW = "yellow"          # local yellow somewhere on track
    FCY = "fcy"                # full course yellow (LMU / endurance)
    VSC = "vsc"                # virtual safety car (F1)
    SC = "sc"                  # safety car
    RED = "red"
    WHITE = "white"            # last lap (iRacing)
    CHEQUERED = "chequered"
    NONE = "none"


WHEELS = ("FL", "FR", "RL", "RR")


@dataclass
class Wheel:
    surface_c: float | None = None             # average surface temperature
    carcass_c: float | None = None             # inner/carcass temperature if the sim has it
    temps_c: tuple[float, float, float] | None = None  # left/centre/right across the tread
    pressure_kpa: float | None = None
    wear: float | None = None                  # fraction remaining, 1.0 = new
    brake_c: float | None = None
    optimal_c: float | None = None             # sim-provided optimum, if any
    flat: bool = False


@dataclass
class Car:
    """Another car on track (also used for the player in `Snapshot.cars`)."""
    idx: int
    name: str = ""
    car_class: str = ""
    position: int | None = None
    class_position: int | None = None
    lap: int | None = None                     # laps started
    lap_pct: float | None = None               # 0..1 around the lap
    last_lap: float | None = None
    best_lap: float | None = None
    in_pit: bool = False
    is_player: bool = False
    gap_to_player: float | None = None         # seconds, + means they are behind us on track


@dataclass
class Snapshot:
    sim: str
    t: float                                    # session clock, seconds
    on_track: bool = True                       # False in menus/garage/replay

    # Session
    session: SessionType = SessionType.UNKNOWN
    track: str = ""
    track_length_m: float | None = None
    car_name: str = ""
    car_class: str = ""
    laps_total: int | None = None               # race length in laps if lap-limited
    time_remaining: float | None = None         # seconds if time-limited
    race_started: bool = True                   # False during formation / grid

    # Lap
    lap: int = 0                                # current lap number (1 = first lap)
    lap_dist_m: float | None = None
    lap_pct: float | None = None                # 0..1
    sector: int | None = None                   # 0,1,2
    current_lap_time: float | None = None
    last_lap_time: float | None = None
    best_lap_time: float | None = None
    current_lap_invalid: bool = False
    delta_to_best: float | None = None          # sim live delta if provided

    # Position / gaps
    position: int | None = None
    class_position: int | None = None
    num_cars: int | None = None
    gap_ahead: float | None = None              # seconds to car directly ahead on the road/in position
    gap_behind: float | None = None
    car_ahead: str | None = None
    car_behind: str | None = None
    car_behind_class: str | None = None
    car_behind_faster_class: bool = False
    blue_flag: bool = False

    # Spotter (None = this sim doesn't provide it)
    spot_left: int | None = None                # cars overlapping on our left
    spot_right: int | None = None
    spot_behind_m: float | None = None          # gap to a car tucked in right behind, metres

    # Driver inputs / car
    speed_kph: float = 0.0
    throttle: float = 0.0                       # 0..1
    brake: float = 0.0                          # 0..1
    steer: float = 0.0                          # -1..1
    gear: int = 0
    rpm: float | None = None

    # Energy
    fuel_l: float | None = None
    fuel_capacity_l: float | None = None
    virtual_energy: float | None = None         # LMU hypercar/GT3 virtual tank 0..1
    battery: float | None = None                # hybrid state of charge 0..1
    sim_fuel_laps_delta: float | None = None    # F1's MFD "+0.4 laps" figure

    # Tyres / brakes
    wheels: list[Wheel] = field(default_factory=lambda: [Wheel() for _ in range(4)])
    tyre_compound: str | None = None
    tyre_age_laps: int | None = None
    brake_bias_rear: float | None = None        # fraction to the rear

    # Status
    in_pit_lane: bool = False
    pit_limiter: bool = False
    flag: Flag = Flag.GREEN
    yellow_sectors: tuple[bool, bool, bool] = (False, False, False)
    damage: dict[str, float] = field(default_factory=dict)   # part -> 0..1 severity
    penalties: int = 0
    track_limit_warnings: int | None = None
    incidents: int | None = None

    # Weather
    rain: float | None = None                   # 0..1 intensity now
    track_wetness: float | None = None          # 0..1
    rain_forecast_pct: int | None = None        # chance of rain in the near forecast
    air_temp_c: float | None = None
    track_temp_c: float | None = None

    # Strategy hints from the sim
    pit_window: tuple[int, int] | None = None   # (ideal lap, latest lap)

    cars: list[Car] = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    @property
    def is_race(self) -> bool:
        return self.session == SessionType.RACE

    @property
    def is_caution(self) -> bool:
        return self.flag in (Flag.SC, Flag.VSC, Flag.FCY)
