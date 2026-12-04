"""EA SPORTS F1 25 adapter (UDP telemetry, packet format 2025).

In game: Settings > Telemetry Settings > UDP Telemetry ON, UDP Port 20777,
UDP Format 2025, Send Rate 20Hz or higher, Broadcast mode OFF, IP 127.0.0.1.

Layouts are little-endian and packed. Byte offsets follow EA's F1 25 UDP
spec as implemented by the open-source F1Game.UDP parser; sizes are checked
per packet and mismatches are counted rather than crashing.
"""
from __future__ import annotations

import socket
import struct
import time

from ..model import Car, Flag, SessionType, Snapshot, Wheel
from ..spotter import classify, unit
from .base import SimSource

HEADER = struct.Struct("<HBBBBBQfIIBB")           # 29 bytes
N = 22

LAP = struct.Struct("<IIHBHBHBHBfff15BHHBfB")                    # 57
TEL = struct.Struct("<HfffBbHBBH4H4B4BH4f4B")                    # 60
STATUS = struct.Struct("<BBBBBfffHHBBHBBBbfffBfffB")              # 55
DAMAGE = struct.Struct("<4f4B4B4BBBBBBBBBBBBBBBBBBB")            # 46
PARTICIPANT_SIZE = 57
MOTION = struct.Struct("<3f3f3h3h3f3f")                          # 60: pos, vel, forward, right, g, yaw/pitch/roll

PKT_MOTION = 0
PKT_SESSION, PKT_LAP, PKT_EVENT, PKT_PARTICIPANTS = 1, 2, 3, 4
PKT_TELEMETRY, PKT_STATUS, PKT_DAMAGE = 6, 7, 10

# F1 orders wheel arrays RL, RR, FL, FR. We use FL, FR, RL, RR.
REORDER = (2, 3, 0, 1)

COMPOUNDS = {16: "soft", 17: "medium", 18: "hard", 7: "inter", 8: "wet",
             19: "super soft", 20: "soft", 21: "medium", 22: "hard"}
TRACKS = {0: "Melbourne", 1: "Paul Ricard", 2: "Shanghai", 3: "Bahrain", 4: "Catalunya", 5: "Monaco",
          6: "Montreal", 7: "Silverstone", 8: "Hockenheim", 9: "Hungaroring", 10: "Spa-Francorchamps", 11: "Monza",
          12: "Singapore", 13: "Suzuka", 14: "Abu Dhabi", 15: "Circuit of the Americas", 16: "Interlagos",
          17: "Red Bull Ring", 18: "Sochi", 19: "Mexico City", 20: "Baku", 21: "Bahrain Short", 22: "Silverstone Short",
          23: "Texas Short", 24: "Suzuka Short", 25: "Hanoi", 26: "Zandvoort", 27: "Imola", 28: "Portimao",
          29: "Jeddah", 30: "Miami", 31: "Las Vegas", 32: "Losail"}
WEATHER_RAIN = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.3, 4: 0.6, 5: 1.0}


def _session_type(code: int) -> SessionType:
    if 1 <= code <= 4 or code == 18:
        return SessionType.PRACTICE
    if 5 <= code <= 14:
        return SessionType.QUALIFYING
    if 15 <= code <= 17:
        return SessionType.RACE
    return SessionType.UNKNOWN


class F125Source(SimSource):
    name = "f1"

    def __init__(self, port: int = 20777, host: str = "0.0.0.0"):
        self.port, self.host = port, host
        self.sock: socket.socket | None = None
        self.player = 0
        self.lap: list[tuple] = []
        self.tel: list[tuple] = []
        self.status: list[tuple] = []
        self.damage: list[tuple] = []
        self.motion: list[tuple] = []
        self.names: list[str] = [""] * N
        self.session: dict = {}
        self.events: list[tuple[str, bytes]] = []
        self.last_packet = 0.0
        self.session_time = 0.0
        self.bad_sizes: dict[int, int] = {}
        self.format = None

    def connect(self) -> bool:
        if self.sock is None:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((self.host, self.port))
            s.setblocking(False)
            self.sock = s
        return True

    def close(self) -> None:
        if self.sock:
            self.sock.close()
            self.sock = None

    # -- packet parsing -------------------------------------------------
    def feed(self, data: bytes) -> None:
        if len(data) < HEADER.size:
            return
        h = HEADER.unpack_from(data, 0)
        self.format, pid, self.session_time, self.player = h[0], h[5], h[7], h[10]
        o = HEADER.size
        try:
            if pid == PKT_MOTION:
                self.motion = [MOTION.unpack_from(data, o + i * MOTION.size) for i in range(N)]
            elif pid == PKT_LAP:
                self.lap = [LAP.unpack_from(data, o + i * LAP.size) for i in range(N)]
            elif pid == PKT_TELEMETRY:
                self.tel = [TEL.unpack_from(data, o + i * TEL.size) for i in range(N)]
            elif pid == PKT_STATUS:
                self.status = [STATUS.unpack_from(data, o + i * STATUS.size) for i in range(N)]
            elif pid == PKT_DAMAGE:
                self.damage = [DAMAGE.unpack_from(data, o + i * DAMAGE.size) for i in range(N)]
            elif pid == PKT_SESSION:
                self._session(data, o)
            elif pid == PKT_PARTICIPANTS:
                for i in range(min(N, data[o])):
                    base = o + 1 + i * PARTICIPANT_SIZE
                    self.names[i] = data[base + 7: base + 39].split(b"\0", 1)[0].decode("utf-8", "replace")
            elif pid == PKT_EVENT:
                self.events.append((data[o:o + 4].decode("ascii", "replace"), data[o + 4:o + 16]))
            self.last_packet = time.monotonic()
        except struct.error:
            self.bad_sizes[pid] = self.bad_sizes.get(pid, 0) + 1

    def _session(self, d: bytes, o: int) -> None:
        weather, track_t, air_t, total_laps = d[o], struct.unpack_from("<b", d, o + 1)[0], struct.unpack_from("<b", d, o + 2)[0], d[o + 3]
        track_len, = struct.unpack_from("<H", d, o + 4)
        stype = d[o + 6]
        track_id = struct.unpack_from("<b", d, o + 7)[0]
        time_left, = struct.unpack_from("<H", d, o + 9)
        sc_status = d[o + 124]           # after 21 marshal zones (abs offset 153)
        n_fc = d[o + 126]
        rain_fc = None
        for i in range(min(n_fc, 64)):
            s = o + 127 + i * 8
            if d[s] == stype and d[s + 1] in (5, 10, 15):
                rain_fc = max(rain_fc or 0, d[s + 7])
        zones = []
        for i in range(min(d[o + 18], 21)):
            zs = o + 19 + i * 5
            zones.append((struct.unpack_from("<f", d, zs)[0], struct.unpack_from("<b", d, zs + 4)[0]))
        self.session = dict(
            weather=weather, track_temp=track_t, air_temp=air_t, total_laps=total_laps,
            track_len=track_len, type=stype, track=TRACKS.get(track_id, ""), time_left=time_left, sc=sc_status, rain_fc=rain_fc,
            pit_ideal=d[o + 653], pit_latest=d[o + 654], zones=zones,
        )

    def _drain(self) -> None:
        if not self.sock:
            return
        for _ in range(500):
            try:
                data, _ = self.sock.recvfrom(2048)
            except (BlockingIOError, OSError):
                break
            self.feed(data)

    # -- snapshot -------------------------------------------------------
    def read(self) -> Snapshot | None:
        self.connect()
        self._drain()
        if not self.lap or not self.tel or time.monotonic() - self.last_packet > 2.0:
            return None
        return self.build()

    def build(self) -> Snapshot:
        p = self.player
        L, T = self.lap[p], self.tel[p]
        S = self.status[p] if self.status else None
        D = self.damage[p] if self.damage else None
        ses = self.session

        def ms(msp, mins):
            return (mins * 60000 + msp) / 1000.0

        last = L[0] / 1000 if L[0] else None
        cur = L[1] / 1000
        pos = L[13]
        gap_ahead = ms(L[6], L[7]) if pos > 1 and (L[6] or L[7]) else None
        behind = next((i for i, x in enumerate(self.lap) if x[13] == pos + 1), None)
        gap_behind = ms(self.lap[behind][6], self.lap[behind][7]) if behind is not None else None
        ahead = next((i for i, x in enumerate(self.lap) if x[13] == pos - 1), None)

        track_len = ses.get("track_len") or None
        best = None
        cars = []
        for i, x in enumerate(self.lap):
            if x[13] == 0:
                continue
            cars.append(Car(idx=i, name=self.names[i], position=x[13], lap=x[14],
                            lap_pct=(x[10] / track_len) if track_len and x[10] >= 0 else None,
                            last_lap=x[0] / 1000 if x[0] else None, in_pit=x[15] != 0, is_player=i == p))

        wheels = []
        for k in REORDER:
            w = Wheel(surface_c=float(T[14 + k]), carcass_c=float(T[18 + k]), pressure_kpa=T[23 + k] * 6.894757,
                      brake_c=float(T[10 + k]))
            if D:
                w.wear = max(0.0, 1.0 - D[k] / 100.0)
            wheels.append(w)

        flag = Flag.GREEN
        sc = ses.get("sc", 0)
        if sc == 1:
            flag = Flag.SC
        elif sc == 2:
            flag = Flag.VSC
        elif S and S[16] == 3:
            flag = Flag.YELLOW
        zone_yellow = any(z[1] == 3 for z in ses.get("zones", []))
        if flag == Flag.GREEN and zone_yellow:
            flag = Flag.YELLOW

        damage = {}
        if D:
            for name, v in (("front_left_wing", D[16]), ("front_right_wing", D[17]), ("rear_wing", D[18]),
                            ("floor", D[19]), ("diffuser", D[20]), ("sidepod", D[21]), ("gearbox", D[24]),
                            ("engine", D[25])):
                if v >= 10:
                    damage[name] = v / 100.0

        spot_l = spot_r = spot_b = None
        if self.motion:
            m = self.motion[p]
            fwd = unit((m[6] / 32767, m[7] / 32767, m[8] / 32767))
            right = unit((m[9] / 32767, m[10] / 32767, m[11] / 32767))
            others = [(self.motion[i][0], self.motion[i][1], self.motion[i][2]) for i, x in enumerate(self.lap)
                      if i != p and x[13] > 0 and x[15] == 0 and i < len(self.motion)]
            spot_l, spot_r, spot_b = classify((m[0], m[1], m[2]), fwd, (-right[0], -right[1], -right[2]), others)

        stype = ses.get("type", 0)
        pit_ideal, pit_latest = ses.get("pit_ideal", 0), ses.get("pit_latest", 0)
        return Snapshot(
            sim=self.name, t=self.session_time, session=_session_type(stype), track=ses.get("track", ""),
            track_length_m=track_len, laps_total=ses.get("total_laps") or None,
            time_remaining=ses.get("time_left") if _session_type(stype) != SessionType.RACE else None,
            lap=L[14], lap_dist_m=L[10] if L[10] >= 0 else None,
            lap_pct=(L[10] / track_len) if track_len and L[10] >= 0 else None,
            sector=L[17], current_lap_time=cur, last_lap_time=last, best_lap_time=best,
            current_lap_invalid=bool(L[18]),
            position=pos, num_cars=len(cars), gap_ahead=gap_ahead, gap_behind=gap_behind,
            car_ahead=self.names[ahead] if ahead is not None else None,
            car_behind=self.names[behind] if behind is not None else None,
            blue_flag=bool(S and S[16] == 2),
            spot_left=spot_l, spot_right=spot_r, spot_behind_m=spot_b,
            speed_kph=float(T[0]), throttle=T[1], steer=T[2], brake=T[3], gear=T[5], rpm=float(T[6]),
            fuel_l=S[5] if S else None, fuel_capacity_l=S[6] if S else None,
            sim_fuel_laps_delta=S[7] if S else None,
            battery=(S[19] / 4_000_000.0) if S else None,
            wheels=wheels, tyre_compound=COMPOUNDS.get(S[14], str(S[14])) if S else None,
            tyre_age_laps=S[15] if S else None,
            brake_bias_rear=(1 - S[3] / 100.0) if S else None,
            in_pit_lane=L[15] != 0, pit_limiter=bool(S and S[4]),
            flag=flag, damage=damage, penalties=L[19], track_limit_warnings=L[21],
            rain=WEATHER_RAIN.get(ses.get("weather", 0), 0.0), rain_forecast_pct=ses.get("rain_fc"),
            air_temp_c=ses.get("air_temp"), track_temp_c=ses.get("track_temp"),
            pit_window=(pit_ideal, pit_latest) if pit_ideal else None,
            cars=cars,
            extra={"ers_mode": S[20] if S else None, "drs_allowed": bool(S and S[11]),
                   "drs_on": bool(T[7]), "fuel_mix": S[2] if S else None, "format": self.format,
                   "events": self.pop_events()},
        )

    def pop_events(self) -> list[str]:
        ev = [e[0] for e in self.events]
        self.events.clear()
        return ev

    def diagnose(self) -> str:
        self.connect()
        t0 = time.monotonic()
        while time.monotonic() - t0 < 3:
            self._drain()
            time.sleep(0.05)
        if not self.lap:
            return f"No F1 packets on UDP port {self.port}. Enable UDP telemetry (format 2025) in F1 25."
        return (f"packet format {self.format}, player idx {self.player}, laps parsed, "
                f"size mismatches: {self.bad_sizes or 'none'}, session: { {k: v for k, v in self.session.items() if k != 'zones'} }")
