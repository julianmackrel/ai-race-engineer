"""iRacing adapter via pyirsdk (the iRacing SDK memory map).

Note: iRacing only updates tyre temperatures and wear when the car is in the
pits, so live tyre calls are limited compared with LMU and F1. The engineer
reports the last pit-lane readings instead.
"""
from __future__ import annotations

from ..model import Car, Flag, SessionType, Snapshot, Wheel
from .base import SimSource

# irsdk_Flags bits
F_CHECKERED, F_WHITE, F_GREEN, F_YELLOW, F_RED, F_BLUE = 0x1, 0x2, 0x4, 0x8, 0x10, 0x20
F_YELLOW_WAVING, F_CAUTION, F_CAUTION_WAVING, F_BLACK, F_REPAIR = 0x100, 0x4000, 0x8000, 0x10000, 0x100000
ENGINE_PIT_LIMITER = 0x10


class IRacingSource(SimSource):
    name = "iracing"

    def __init__(self):
        try:
            import irsdk  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("pip install pyirsdk") from e
        self._irsdk = irsdk
        self.ir = irsdk.IRSDK()
        self._started = False
        self._info_update = -1
        self._drivers: dict[int, dict] = {}
        self._session_types: dict[int, str] = {}
        self._track_len_m = None
        self._track = ""
        self._last_wheels = [Wheel() for _ in range(4)]

    def connect(self) -> bool:
        if not self._started or not self.ir.is_initialized or not self.ir.is_connected:
            self._started = bool(self.ir.startup())
        return bool(self._started and self.ir.is_connected)

    def close(self) -> None:
        self.ir.shutdown()
        self._started = False

    def _refresh_session_info(self) -> None:
        upd = self.ir.session_info_update if hasattr(self.ir, "session_info_update") else None
        if upd == self._info_update and self._drivers:
            return
        self._info_update = upd
        di = self.ir["DriverInfo"] or {}
        self._drivers = {d["CarIdx"]: d for d in di.get("Drivers", [])}
        si = self.ir["SessionInfo"] or {}
        self._session_types = {s["SessionNum"]: s.get("SessionType", "") for s in si.get("Sessions", [])}
        wi = self.ir["WeekendInfo"] or {}
        self._track = wi.get("TrackDisplayName", "")
        tl = str(wi.get("TrackLength", "")).split()
        if tl:
            try:
                km = float(tl[0])
                self._track_len_m = km * 1000 if "km" in wi.get("TrackLength", "") else km * 1609.34
            except ValueError:
                pass

    def read(self) -> Snapshot | None:
        if not self.connect():
            return None
        ir = self.ir
        ir.freeze_var_buffer_latest()
        try:
            if not ir["IsOnTrack"]:
                return None
            self._refresh_session_info()
            me = ir["PlayerCarIdx"]
            stype = self._session_types.get(ir["SessionNum"], "").lower()
            session = (SessionType.RACE if "race" in stype else SessionType.QUALIFYING if "qual" in stype
                       else SessionType.PRACTICE if stype else SessionType.UNKNOWN)
            flags = ir["SessionFlags"] or 0
            flag = Flag.GREEN
            if flags & F_CHECKERED:
                flag = Flag.CHEQUERED
            elif flags & F_RED:
                flag = Flag.RED
            elif flags & (F_CAUTION | F_CAUTION_WAVING):
                flag = Flag.SC
            elif flags & F_WHITE:
                flag = Flag.WHITE
            elif flags & (F_YELLOW | F_YELLOW_WAVING):
                flag = Flag.YELLOW

            pct = ir["CarIdxLapDistPct"] or []
            pos = ir["CarIdxPosition"] or []
            cpos = ir["CarIdxClassPosition"] or []
            laps = ir["CarIdxLap"] or []
            last = ir["CarIdxLastLapTime"] or []
            best = ir["CarIdxBestLapTime"] or []
            pit = ir["CarIdxOnPitRoad"] or []
            f2 = ir["CarIdxF2Time"] or []
            my_class = self._drivers.get(me, {}).get("CarClassShortName", "") or ""
            cars = []
            for i, d in self._drivers.items():
                if d.get("CarIsPaceCar") or d.get("IsSpectator") or i >= len(pct) or pct[i] < 0:
                    continue
                cars.append(Car(idx=i, name=d.get("UserName", ""), car_class=d.get("CarClassShortName", "") or "",
                                position=pos[i] or None, class_position=cpos[i] or None, lap=laps[i],
                                lap_pct=pct[i], last_lap=last[i] if last[i] > 0 else None,
                                best_lap=best[i] if best[i] > 0 else None, in_pit=bool(pit[i]), is_player=i == me))

            gap_ahead = gap_behind = None
            car_ahead = car_behind = None
            my_pos = ir["PlayerCarPosition"]
            if session == SessionType.RACE and my_pos and f2:
                for c in cars:
                    if c.position == my_pos - 1:
                        gap_ahead, car_ahead = f2[me] - f2[c.idx], c.name
                    elif c.position == my_pos + 1:
                        gap_behind, car_behind = f2[c.idx] - f2[me], c.name

            # tyres: iRacing updates these in the pit box only
            def w(prefix: str) -> Wheel:
                temps = tuple(ir[f"{prefix}temp{s}"] for s in ("CL", "CM", "CR"))
                wear = [ir[f"{prefix}wear{s}"] for s in ("L", "M", "R")]
                pres = ir[f"{prefix}coldPressure"]
                if None in temps:
                    return Wheel()
                return Wheel(surface_c=sum(temps) / 3, temps_c=temps, pressure_kpa=pres,
                             wear=min(wear) if None not in wear else None)
            wheels = [w(p) for p in ("LF", "RF", "LR", "RR")]
            if ir["OnPitRoad"] and wheels[0].surface_c:
                self._last_wheels = wheels

            # Spotter: iRacing computes left/right itself (irsdk_CarLeftRight).
            lr = ir["CarLeftRight"]
            spot_l, spot_r = {0: (None, None), 1: (0, 0), 2: (1, 0), 3: (0, 1), 4: (1, 1), 5: (2, 0),
                              6: (0, 2)}.get(lr if lr is not None else 0, (None, None))
            spot_b = None
            if self._track_len_m and ir["LapDistPct"] is not None and not ir["OnPitRoad"]:
                mine = ir["LapDistPct"]
                for i, c in enumerate(pct):
                    if i == me or c < 0 or (i < len(pit) and pit[i]):
                        continue
                    gap_m = ((mine - c) % 1.0) * self._track_len_m - 4.8
                    if 0 < gap_m < 14 and spot_l == 0 and spot_r == 0:
                        spot_b = gap_m if spot_b is None else min(spot_b, gap_m)

            spd = ir["Speed"] or 0.0
            sw_max = ir["SteeringWheelAngleMax"] or 7.0
            return Snapshot(
                sim=self.name, t=ir["SessionTime"] or 0.0, session=session, track=self._track,
                track_length_m=self._track_len_m,
                car_name=self._drivers.get(me, {}).get("CarScreenName", ""), car_class=my_class,
                laps_total=None if (ir["SessionLapsTotal"] or 0) > 10000 else ir["SessionLapsTotal"],
                time_remaining=ir["SessionTimeRemain"] if (ir["SessionTimeRemain"] or 0) < 1e6 else None,
                lap=ir["Lap"] or 0, lap_pct=ir["LapDistPct"], lap_dist_m=ir["LapDist"],
                current_lap_time=ir["LapCurrentLapTime"],
                last_lap_time=ir["LapLastLapTime"] if (ir["LapLastLapTime"] or 0) > 0 else None,
                best_lap_time=ir["LapBestLapTime"] if (ir["LapBestLapTime"] or 0) > 0 else None,
                delta_to_best=ir["LapDeltaToBestLap"] if ir["LapDeltaToBestLap_OK"] else None,
                position=my_pos or None, class_position=ir["PlayerCarClassPosition"] or None,
                num_cars=len(cars), gap_ahead=gap_ahead, gap_behind=gap_behind,
                car_ahead=car_ahead, car_behind=car_behind, blue_flag=bool(flags & F_BLUE),
                spot_left=spot_l, spot_right=spot_r, spot_behind_m=spot_b,
                speed_kph=spd * 3.6, throttle=ir["Throttle"] or 0.0, brake=ir["Brake"] or 0.0,
                steer=max(-1.0, min(1.0, -(ir["SteeringWheelAngle"] or 0.0) / sw_max)),
                gear=ir["Gear"] or 0, rpm=ir["RPM"],
                fuel_l=ir["FuelLevel"], fuel_capacity_l=(ir["FuelLevel"] / ir["FuelLevelPct"])
                if ir["FuelLevelPct"] else None,
                wheels=self._last_wheels, in_pit_lane=bool(ir["OnPitRoad"]),
                pit_limiter=bool((ir["EngineWarnings"] or 0) & ENGINE_PIT_LIMITER), flag=flag,
                damage={"meatball": 1.0} if flags & F_REPAIR else {},
                penalties=1 if flags & F_BLACK else 0, incidents=ir["PlayerCarMyIncidentCount"],
                air_temp_c=ir["AirTemp"], track_temp_c=ir["TrackTempCrew"],
                track_wetness=((ir["TrackWetness"] or 1) - 1) / 6 if ir["TrackWetness"] is not None else None,
                cars=cars, extra={"brake_bias": ir["dcBrakeBias"]},
            )
        finally:
            ir.unfreeze_var_buffer_latest()

    def diagnose(self) -> str:
        if not self.connect():
            return "iRacing not running (or not in a session)."
        self._refresh_session_info()
        return f"connected: track {self._track}, {len(self._drivers)} drivers, on track: {self.ir['IsOnTrack']}"
