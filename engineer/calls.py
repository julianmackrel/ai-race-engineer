"""The proactive race engineer: decides what to say and when.

Modelled on how real engineers work the radio (see docs/RESEARCH.md):
* short, calm, consistent vocabulary; one thing at a time
* a lap summary at the line, then silence while the driver drives
* safety and flags interrupt anything; strategy beats chat; coaching is lowest
* information has a shelf life: a gap from two corners ago is dropped, not read late
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

from . import speech as say
from .coach import Coach, cap, describe
from .model import Flag, SessionType, Snapshot
from .strategy import Plan, Strategist
from .tracker import LapRecord, Tracker

CRITICAL, HIGH, NORMAL, LOW = 0, 1, 2, 3


@dataclass
class RadioCall:
    text: str
    priority: int = NORMAL
    category: str = "info"
    key: str | None = None          # calls with the same key replace each other in the queue
    ttl: float = 20.0               # seconds before it's too stale to say
    created: float = field(default_factory=time.monotonic)

    def expired(self, now: float) -> bool:
        return now - self.created > self.ttl


def pick(*options: str) -> str:
    return random.choice(options)


class Engineer:
    """Rule-based call generator. Cheap enough to run on every frame."""

    def __init__(self, cfg: dict | None = None, coach: Coach | None = None):
        cfg = cfg or {}
        self.verbosity = int(cfg.get("verbosity", 2))   # 0 = critical only, 1 = essentials, 2 = full, 3 = chatty
        self.coaching = bool(cfg.get("coaching", True))
        self.driver = cfg.get("driver_name", "").strip()
        # "classic": calm and terse.  "banter": expressive, with a dry sense of humour.
        self.personality = cfg.get("personality", "classic")
        self.coach = coach or Coach()
        self.cfg = cfg
        self.strat = Strategist(cfg)
        self.auto_strategy = bool(cfg.get("auto_strategy", True))
        self._plan_said = None
        self._fill_said_lap = None
        self._last_stop_said = False
        self.tracker: Tracker | None = None
        self._prev: Snapshot | None = None
        self._said: dict[str, float] = {}               # key -> session time last said
        self._flags_seen: set[str] = set()
        self._wear_marks: set[int] = set()
        self._damage: dict[str, float] = {}
        self.box_this_lap = False
        self.box_lap: int | None = None
        self._greeted = False
        self._announced_last_lap = False
        self._finished = False
        self._tl = None
        self._pen = 0
        self.muted: set[str] = set()

    # -- driver/pit-wall requests -----------------------------------------
    def request_box(self, s: Snapshot | None = None) -> None:
        """Plan a stop. Late in the lap there's no time to react, so it means next lap."""
        self.box_this_lap = True
        if s is not None:
            self.box_lap = s.lap + (1 if (s.lap_pct or 0) > 0.85 else 0)

    def cancel_box(self) -> None:
        self.box_this_lap = False
        self.box_lap = None

    # -- helpers ----------------------------------------------------------
    def _cool(self, key: str, t: float, every: float) -> bool:
        """True if `key` hasn't been said within `every` seconds of session time."""
        last = self._said.get(key)
        if last is not None and 0 <= t - last < every:
            return False
        self._said[key] = t
        return True

    def _fun(self, straight: list[str] | str, funny: list[str] | str, chance: float = 0.6) -> str:
        """Pick a line: with the banter personality, a funny version most of the time.
        Only used for non-critical calls; flags, box and damage calls are always straight."""
        straight = [straight] if isinstance(straight, str) else straight
        funny = [funny] if isinstance(funny, str) else funny
        if self.personality == "banter" and random.random() < chance:
            return random.choice(funny)
        return random.choice(straight)

    def _name(self) -> str:
        return f", {self.driver}" if self.driver and random.random() < 0.25 else ""

    # -- main entry ---------------------------------------------------------
    def update(self, s: Snapshot, tr: Tracker, completed: list[LapRecord]) -> list[RadioCall]:
        self.tracker = tr
        self.coach.set_track(s.track, s.track_length_m)
        calls: list[RadioCall] = []
        p = self._prev
        if not self._greeted:
            self._greeted = True
            calls.append(self._greeting(s))
        if p is not None and (p.session != s.session or p.track != s.track):
            self.__init__({**self.cfg, "verbosity": self.verbosity, "coaching": self.coaching},
                          Coach(self.coach.fixed_names))
            self._greeted = True
        calls += self._flags(s, p)
        calls += self._pit_lane(s, p)
        calls += self._traffic(s)
        calls += self._damage_calls(s)
        calls += self._penalties(s)
        for _ in completed:
            self.strat.on_lap(tr)
        plan = self.strat.update(s, tr)
        calls += self._strategy(s, p, plan, completed)
        for lap in completed:
            calls += self._lap_complete(s, lap)
        calls += self._mid_lap(s, p)
        self._prev = s
        min_prio = CRITICAL if self.verbosity == 0 else LOW
        return [c for c in calls if c and c.category not in self.muted and c.priority <= min_prio]

    # -- calls -------------------------------------------------------------
    def _greeting(self, s: Snapshot) -> RadioCall:
        where = f" at {s.track}" if s.track else ""
        sess = {SessionType.PRACTICE: "Practice", SessionType.QUALIFYING: "Qualifying",
                SessionType.RACE: "Race"}.get(s.session, "Session")
        return RadioCall(self._fun(
            [f"Radio check{self._name()}. Loud and clear. {sess}{where}, I'm with you.",
             f"Radio check. {sess}{where}. I'll keep it short, shout if you need anything."],
            [f"Radio check! Loud and clear. {sess}{where}, let's go cause some trouble.",
             f"Radio check. {sess}{where}. Coffee's on, data's flowing, I'm all yours.",
             f"Radio check! {sess}{where}. Try to bring the car back in one piece, the mechanics are watching."],
            chance=1.0),
                         HIGH, "greeting", ttl=30)

    def _flags(self, s: Snapshot, p: Snapshot | None) -> list[RadioCall]:
        out = []
        prev = p.flag if p else Flag.GREEN
        if s.flag == prev:
            return out
        f = s.flag
        if f == Flag.SC:
            out.append(RadioCall("Safety car, safety car. Slow down, keep the delta positive, no overtaking.",
                                 CRITICAL, "flag", "flag", ttl=8))
        elif f == Flag.VSC:
            out.append(RadioCall("V S C, V S C. Watch your delta, stay above the minimum.", CRITICAL, "flag", "flag", ttl=8))
        elif f == Flag.FCY:
            out.append(RadioCall("Full course yellow, full course yellow. Slow down, limiter speed.",
                                 CRITICAL, "flag", "flag", ttl=8))
        elif f == Flag.RED:
            out.append(RadioCall("Red flag, red flag. Slow down and bring it back to the pits.", CRITICAL, "flag", "flag", ttl=10))
        elif f == Flag.YELLOW:
            sec = next((i for i, y in enumerate(s.yellow_sectors) if y), None)
            where = f" in {say.sector_name(sec)}" if sec is not None else " ahead"
            if self._cool("yellow", s.t, 20):
                out.append(RadioCall(pick(f"Yellow flag{where}. Careful.", f"Yellows{where}, take care, no overtaking."),
                                     CRITICAL, "flag", "flag", ttl=6))
        elif f == Flag.WHITE:
            out.append(RadioCall("White flag, this is the last lap.", HIGH, "flag", "flag", ttl=10))
        elif f == Flag.CHEQUERED and not self._finished:
            self._finished = True
            out.append(self._finish(s))
        elif f == Flag.GREEN and prev in (Flag.SC, Flag.VSC, Flag.FCY):
            out.append(RadioCall(pick("Green, green, green! Go go go.", "Green flag, green flag. Racing."),
                                 CRITICAL, "flag", "flag", ttl=5))
        elif f == Flag.GREEN and prev == Flag.YELLOW and self._cool("clear", s.t, 15):
            out.append(RadioCall("Track's clear.", HIGH, "flag", "flag", ttl=5))
        if f in (Flag.SC, Flag.VSC, Flag.FCY) and s.is_race and self.verbosity >= 1:
            fs = self.tracker.fuel_status() if self.tracker else None
            if fs and fs.get("margin_laps", 0) < 0:
                out.append(RadioCall("Use the caution to save fuel, short shift and coast.", HIGH, "fuel", "fuel", ttl=30))
        return out

    def _finish(self, s: Snapshot) -> RadioCall:
        if s.is_race and s.position:
            pos = say.ordinal_pos(s.class_position or s.position)
            praise = self._fun("Great job", "Great job, I might even buy you a drink") \
                if (s.class_position or s.position) <= 3 else \
                self._fun("Good effort, good points", "Solid points. We'll call it character building")
            if (s.class_position or s.position) == 1:
                return RadioCall(self._fun(f"Chequered flag! That's P1! Get in there! Fantastic job{self._name()}.",
                                           "Chequered flag! P1! Get in there! I'm not crying, you're crying.",
                                           chance=0.5),
                                 HIGH, "flag", ttl=20)
            return RadioCall(f"Chequered flag. {pos}. {praise}, bring it home safely.", HIGH, "flag", ttl=20)
        return RadioCall("That's the flag, session over. Box this lap.", HIGH, "flag", ttl=20)

    def _pit_lane(self, s: Snapshot, p: Snapshot | None) -> list[RadioCall]:
        out = []
        if p is None:
            return out
        if s.in_pit_lane and not s.pit_limiter and s.speed_kph > 70 and self._cool("limiter", s.t, 4):
            out.append(RadioCall("Limiter, limiter!", CRITICAL, "pit", "limiter", ttl=3))
        if s.in_pit_lane and not p.in_pit_lane:
            self.cancel_box()
            if s.is_race and not self._finished:      # no "hit your marks" on the way in after the flag
                out.append(RadioCall(pick("Pit lane, limiter on. Good stop now.", "In the pit lane. Hit your marks."),
                                     HIGH, "pit", "pit", ttl=6))
        if p.in_pit_lane and not s.in_pit_lane and s.speed_kph > 30:
            msg = "Out of the pits. Mind the white line, tyres will be cold for a lap."
            if s.session == SessionType.QUALIFYING:
                msg = "Out lap. Get heat in the tyres and the brakes, we push from the last corner."
            out.append(RadioCall(msg, HIGH, "pit", "pit", ttl=10))
        return out

    def _traffic(self, s: Snapshot) -> list[RadioCall]:
        out = []
        if s.in_pit_lane:
            return out
        if s.blue_flag and self._cool("blue", s.t, 15):
            out.append(RadioCall(pick("Blue flag, let the faster car through.", "Blue flags, give him room."),
                                 HIGH, "traffic", "blue", ttl=5))
        if s.car_behind_faster_class and s.car_behind_class and self._cool("faster_class", s.t, 25):
            out.append(RadioCall(pick(f"{s.car_behind_class} behind, coming through. Hold your line.",
                                      f"Faster class car behind you, {s.car_behind_class}. Stay predictable."),
                                 HIGH, "traffic", "faster_class", ttl=4))
        return out

    def _damage_calls(self, s: Snapshot) -> list[RadioCall]:
        out = []
        for part, sev in s.damage.items():
            before = self._damage.get(part, 0.0)
            if sev - before >= 0.15:
                nice = part.replace("_", " ")
                if part.startswith("wheel_") or (part.endswith("wing") and sev >= 0.5) or sev >= 0.7:
                    msg = f"We've got {nice} damage, that's serious. Box this lap."
                    self.request_box(s)
                else:
                    msg = f"We've picked up some {nice} damage. Keep going, I'll watch the lap times."
                out.append(RadioCall(msg, HIGH, "damage", f"damage_{part}", ttl=20))
        self._damage = dict(s.damage)
        for i, w in enumerate(s.wheels):
            if w.flat and self._cool(f"flat{i}", s.t, 30):
                out.append(RadioCall(f"Puncture, {('front left', 'front right', 'rear left', 'rear right')[i]}. "
                                     "Box box, bring it in carefully.", CRITICAL, "damage", ttl=10))
        return out

    def _penalties(self, s: Snapshot) -> list[RadioCall]:
        out = []
        if s.track_limit_warnings is not None:
            if self._tl is not None and s.track_limit_warnings > self._tl:
                n = s.track_limit_warnings
                out.append(RadioCall(self._fun(
                    [f"Track limits. That's {n}, watch the white lines.", f"That's a track limits warning, number {n}."],
                    [f"Track limits, that's {n}. The white lines aren't a suggestion, mate.",
                     f"Number {n} on track limits. The stewards have started a fan club.",
                     f"Track limits again, {n}. The kerbs miss you less than you think."]),
                                     HIGH, "penalty", "track_limits", ttl=15))
            self._tl = s.track_limit_warnings
        if s.penalties > self._pen:
            out.append(RadioCall("We've got a penalty. Check the screen for what it is, and serve it within the next "
                                 "few laps.", HIGH, "penalty", "penalty", ttl=20))
        elif s.penalties < self._pen:
            out.append(RadioCall("Penalty served. Back to racing.", HIGH, "penalty", "penalty", ttl=20))
        self._pen = s.penalties
        return out

    def _mid_lap(self, s: Snapshot, p: Snapshot | None) -> list[RadioCall]:
        out = []
        if p is None or s.in_pit_lane:
            return out
        # Box call in the final third of the lap
        if self.box_this_lap and self.box_lap is None:
            self.box_lap = s.lap
        if self.box_this_lap and self.box_lap is not None and s.lap > self.box_lap:
            self.cancel_box()
            out.append(RadioCall("We didn't box. Staying out, tell me when you want to come in.", HIGH, "pit", "box", ttl=15))
        if (self.box_this_lap and s.lap == self.box_lap and s.lap_pct is not None and s.lap_pct > 0.7
                and self._cool(f"boxbox{s.lap}", s.t, 120)):
            out.append(RadioCall("Box box, box box. Box this lap.", CRITICAL, "pit", "box", ttl=15))
        # Fuel emergency
        tr = self.tracker
        # Energy is the real limit when the car has a virtual tank; otherwise fuel. Only call it on
        # solid data (2+ trusted laps) and a known race length; a false "box" call costs a race.
        st = (tr.energy_status() or tr.fuel_status()) if tr else None
        if (st and s.is_race and "remaining_laps" in st and tr.consumption_laps >= 2
                and st["laps_left"] < 1.3 and st["remaining_laps"] > st["laps_left"] + 0.2
                and s.lap_pct and s.lap_pct > 0.5 and self._cool("fuel_crit", s.t, 60)):
            what = "Energy" if "energy" in st else "Fuel"
            self.request_box(s)
            out.append(RadioCall(f"{what} critical. Box this lap, box this lap.", CRITICAL, "fuel", "box", ttl=15))
        # Qualifying: last chance
        if (s.session == SessionType.QUALIFYING and s.time_remaining is not None and tr and tr.avg_lap
                and 0 < s.time_remaining < tr.avg_lap * 0.95 and s.lap_pct is not None and s.lap_pct < 0.1
                and self._cool("lastq", s.t, 300)):
            out.append(RadioCall("Clock's about to run out, this is your last lap. Make it count.", HIGH, "session", ttl=10))
        # Rain
        if s.rain is not None and p.rain is not None and s.rain >= 0.1 > p.rain and self._cool("rain", s.t, 300):
            out.append(RadioCall(self._fun("We've got rain starting. Grip will drop, be careful on the paint.",
                                           "Rain's starting. Good news, free car wash. Bad news, the paint's ice now."),
                                 HIGH, "weather", ttl=20))
        if s.rain_forecast_pct is not None and s.rain_forecast_pct >= 50 and (p.rain_forecast_pct or 0) < 50 \
                and self._cool("rain_fc", s.t, 600):
            out.append(RadioCall(f"Radar shows rain coming, {s.rain_forecast_pct} percent chance in the next few minutes.",
                                 NORMAL, "weather", ttl=60))
        # Pit window (F1)
        if s.pit_window and s.is_race and s.lap_pct is not None and s.lap_pct < 0.15:
            ideal, latest = s.pit_window
            if s.lap == ideal and self._cool("pw_open", s.t, 300):
                out.append(RadioCall(f"Pit window is open. Ideal lap is this one, latest is lap {latest}. "
                                     "Tell me when you want to box.", NORMAL, "strategy", ttl=30))
            elif s.lap == latest and not self.box_this_lap and self._cool("pw_last", s.t, 300):
                self.request_box(s)
                out.append(RadioCall("End of the pit window. We box this lap.", HIGH, "strategy", ttl=30))
        # Last lap (lap-limited race)
        if (s.is_race and s.laps_total and s.lap == s.laps_total and not self._announced_last_lap
                and s.lap_pct is not None and s.lap_pct < 0.3):
            self._announced_last_lap = True
            out.append(RadioCall(self._fun(["Last lap. Bring it home.", "Final lap, final lap. Keep it clean."],
                                           ["Last lap! Bring it home, I've got dinner plans.",
                                            "Final lap. Keep it clean, no heroics. Well, small heroics."]),
                                 HIGH, "session", "lastlap", ttl=20))
        return out

    # -- the lap summary at the line -------------------------------------
    def _lap_complete(self, s: Snapshot, lap: LapRecord) -> list[RadioCall]:
        tr = self.tracker
        out: list[RadioCall] = []
        if self._finished or lap.time <= 0 or lap.pit and s.in_pit_lane:
            return out
        best_before = min((l.time for l in tr.laps[:-1] if l.valid and l.number > 1 and not l.pit and l.time > 0),
                          default=None)
        is_pb = lap.valid and lap.number > 1 and not lap.pit and (best_before is None or lap.time < best_before)

        # Update reference lap for coaching
        deltas = []
        if lap.trace is not None:
            if is_pb:
                if self.coach.ref is not None:
                    deltas = self.coach.analyse(lap.trace)
                self.coach.set_reference(lap.trace, lap.time)
            elif lap.valid and not lap.caution and not lap.pit:
                if self.coach.ref is None:
                    # Short races: use the first clean lap (even lap 1) as a stand-in reference until
                    # a proper personal best replaces it, so coaching starts a lap earlier.
                    self.coach.set_reference(lap.trace, lap.time)
                else:
                    deltas = self.coach.analyse(lap.trace)

        parts: list[str] = []
        racing = s.is_race

        # 1. lap time (not for caution or in/out laps: nobody wants to hear a 2:04)
        if lap.caution or lap.pit:
            pass
        elif not lap.valid:
            parts.append(self._fun(["That lap's deleted, track limits.", "Lap invalidated."],
                                   ["Lap deleted. The stewards send their regards.",
                                    "That one's deleted. Lovely lap, shame about the white line."]))
        elif is_pb and best_before is not None:
            gain = best_before - lap.time
            parts.append(self._fun(
                [f"{say.laptime(lap.time)}, that's a new personal best! Up by {say.delta(gain)}.",
                 f"Personal best, {say.laptime(lap.time)}. Good job."],
                [f"{say.laptime(lap.time)}! Personal best, up by {say.delta(gain)}. Who are you and what have you done with my driver?",
                 f"Personal best, {say.laptime(lap.time)}! Now that's what I'm talking about!",
                 f"{say.laptime(lap.time)}, personal best! Someone's been eating their vegetables."]))
        elif is_pb or best_before is None:
            parts.append(say.laptime(lap.time) + ".")
        else:
            off = lap.time - best_before
            if racing:
                parts.append(f"{say.laptime(lap.time)}." if off > 0.15 or self.verbosity >= 2 else "")
            else:
                parts.append(f"{say.laptime(lap.time)}, {say.delta(off)} off your best.")

        # 2. gaps (race only)
        if racing and not lap.caution:
            parts += self._gap_parts(s, lap)

        # 3. fuel / energy
        if racing and self.verbosity >= 1:
            parts += self._energy_parts(s, lap)

        # 4. tyres
        if self.verbosity >= 1:
            parts += self._tyre_parts(s, lap)

        text = " ".join(p for p in parts if p).strip()
        if text:
            out.append(RadioCall(text, NORMAL, "lap", "lap_summary", ttl=25))

        # 5. coaching (separate, lowest priority, can be dropped)
        if self.coaching and deltas and not lap.caution:
            c = self._coaching_call(s, deltas, is_pb)
            if c:
                out.append(c)

        # 6. finish projections
        if racing and s.laps_total and s.lap == s.laps_total and self.verbosity >= 1:
            pass  # last lap call handled mid-lap
        return out

    def _gap_parts(self, s: Snapshot, lap: LapRecord) -> list[str]:
        tr = self.tracker
        out = []
        ch_a = tr.last_gap_change("ahead")
        ch_b = tr.last_gap_change("behind")
        every = 1 if self.verbosity >= 2 else 3
        close_a = s.gap_ahead is not None and s.gap_ahead < 3.0 and (s.position or 0) > 1
        close_b = s.gap_behind is not None and s.gap_behind < 2.0
        if close_a or (lap.number % every == 0 and s.gap_ahead is not None and (s.position or 0) > 1):
            ga = say.gap(s.gap_ahead)
            g = pick(f"Gap to {s.car_ahead} {ga}", f"{s.car_ahead} ahead, {ga}", f"Gap ahead {ga}")                 if s.car_ahead and s.car_ahead != "me" else f"Gap ahead {ga}"
            if ch_a is not None and abs(ch_a) >= 0.1:
                g += pick(f", you took {say.delta(ch_a)}" if ch_a < 0 else f", he gained {say.delta(ch_a)}",
                          f", {'closing' if ch_a < 0 else 'losing'} {say.delta(ch_a)} a lap")
            if s.gap_ahead is not None and s.gap_ahead < 1.0 and s.extra.get("drs_allowed"):
                g += ". You're in DRS range"
            out.append(g + ".")
        if close_b:
            gb = say.gap(s.gap_behind)
            g = pick(f"{s.car_behind} behind, {gb}", f"{s.car_behind} is {gb} back", f"Car behind at {gb}")                 if s.car_behind and s.car_behind != "me" else f"Car behind at {gb}"
            if ch_b is not None and ch_b <= -0.1:
                g += pick(", he's closing", f", he's taking {say.delta(ch_b)} a lap")
            elif ch_b is not None and ch_b >= 0.1:
                g += ", you're pulling away"
            out.append(g + ".")
        if (s.position and not close_a and not close_b and lap.number % 5 == 0) or (
                tr.laps[-2:-1] and tr.laps[-2].position and s.position and tr.laps[-2].position != s.position):
            prev_pos = tr.laps[-2].position if len(tr.laps) >= 2 else None
            pos = s.class_position or s.position
            if prev_pos and s.position < prev_pos:
                out.insert(0, self._fun([f"Up to P{pos}, nice.", f"P{pos} now, good move."],
                                        [f"P{pos}! Lovely move, he didn't even see you coming.",
                                         f"Up to P{pos}. Clean as a whistle, the stewards are bored.",
                                         f"P{pos} now. That was rude. I love it."]))
            elif prev_pos and s.position > prev_pos:
                out.insert(0, self._fun(f"Down to P{pos}.",
                                        [f"Down to P{pos}. Let's call that a strategic donation.",
                                         f"P{pos}. He'll pay for that, let's go get it back."]))
            elif lap.number % 5 == 0:
                out.insert(0, f"P{pos}.")
        return out

    def _energy_parts(self, s: Snapshot, lap: LapRecord) -> list[str]:
        tr = self.tracker
        out = []
        es = tr.energy_status()
        fs = tr.fuel_status()
        st = es or fs
        if not st or "margin_laps" not in st:
            return out
        margin = st["margin_laps"]
        rem = st.get("remaining_laps", 0)
        if lap.number < 3 or rem < 0.5:
            return out                      # consumption isn't reliable until a couple of green laps
        plan = self.strat.plan
        if plan and plan.stops_needed:
            # A stop is coming anyway: report the stint, not a deficit to the flag.
            if lap.number % 3 == 0 and plan.limit_laps is not None and plan.limit_reason in ("energy", "fuel"):
                what = f"Energy {say.pct(s.virtual_energy)}" if es else f"Fuel {say.litres(s.fuel_l)}"
                out.append(f"{what}, good for {say.laps(plan.limit_laps)} this stint.")
            return out
        tight = margin < 0.5
        if not (tight or lap.number % 3 == 0):
            return out
        if es:
            label = f"Energy {say.pct(s.virtual_energy)}"
            if margin >= 0.5:
                out.append(f"{label}, plus {say.laps(margin)}. We're fine.")
            elif margin >= 0:
                tgt = es.get("target_per_lap")
                out.append(f"{label}, it's tight. Target {tgt * 100:.1f} percent a lap." if tgt else f"{label}, it's tight.")
            else:
                tgt = es.get("target_per_lap")
                out.append(f"{label}. We're short by {say.laps(-margin)}. Lift and coast, target "
                           f"{tgt * 100:.1f} percent per lap." if tgt else f"{label}. We need to save energy.")
        else:
            if margin >= 0.5:
                out.append(f"Fuel's good, plus {say.laps(margin)}.")
            elif margin >= 0:
                tgt = fs.get("target_per_lap")
                out.append(f"Fuel's marginal. Target {tgt:.2f} litres a lap." if tgt else "Fuel's marginal.")
            else:
                save = -fs["margin_l"] / max(rem, 0.5)
                out.append(f"We need to save fuel, {save:.2f} litres a lap. Lift and coast into the big stops.")
        if s.sim_fuel_laps_delta is not None and not es and lap.number % 6 == 0 and not tight:
            out.append(f"Dash says {s.sim_fuel_laps_delta:+.1f} laps.")
        return out

    def _tyre_parts(self, s: Snapshot, lap: LapRecord) -> list[str]:
        out = []
        temps = [w.surface_c for w in s.wheels]
        if all(t is not None for t in temps) and lap.number >= 2:
            opt = next((w.optimal_c for w in s.wheels if w.optimal_c and 50 < w.optimal_c < 130), None)
            opt = opt or {"f1": 95.0, "lmu": 85.0}.get(s.sim, 85.0)
            fr, rr = (temps[0] + temps[1]) / 2, (temps[2] + temps[3]) / 2
            if fr > opt + 15 and self._cool("tyre_temp", s.t, 300):
                out.append(pick("Fronts are running hot, ease the entries and don't overdrive it.",
                                "Front tyres are overheating. Manage the understeer."))
            elif rr > opt + 15 and self._cool("tyre_temp", s.t, 300):
                out.append(pick("Rears are hot, be smooth on the throttle out of the slow corners.",
                                "Rear tyres are overheating, protect the traction."))
            elif max(fr, rr) < opt - 20 and self._cool("tyre_temp", s.t, 300) and not s.is_caution:
                out.append("Tyres are still cold, keep working them.")
        wears = [w.wear for w in s.wheels if w.wear is not None]
        if wears:
            worst = min(wears)
            for mark in (50, 30, 20, 10):
                if worst * 100 <= mark and mark not in self._wear_marks:
                    self._wear_marks.add(mark)
                    if mark <= 20:
                        out.append(f"Tyres are at {worst * 100:.0f} percent, they're going off. Think about boxing.")
                    else:
                        out.append(f"Tyre life is {worst * 100:.0f} percent.")
                    break
        return out

    def _coaching_call(self, s: Snapshot, deltas, is_pb: bool) -> RadioCall | None:
        racing = s.is_race
        # In a race, coach every few laps unless chatty; in practice/quali every lap.
        if racing and self.verbosity < 3 and s.lap % 3 != 0:
            return None
        rep = self.coach.repeat_offender()
        worst = self.coach.biggest_loss(deltas, 0.1 if racing else 0.07)
        if rep and (not worst or rep[0].number != worst.corner.number) and self._cool(f"rep{rep[0].number}", s.t, 300):
            name = self.coach.name(rep[0])
            joke = self._fun("", f"I'm starting to think you and {name} have history. ", chance=0.7)
            return RadioCall(f"{joke}{cap(name)} keeps costing you, about {say.delta(rep[1])} every lap. "
                             "Try a slightly later brake and focus on the exit.", LOW, "coaching", "coaching", ttl=40)
        if worst:
            text = describe(worst, self.coach.name(worst.corner))
            if is_pb:
                text = "There's still more in it. " + text
            return RadioCall(text, LOW, "coaching", "coaching", ttl=40)
        gain = self.coach.biggest_gain(deltas)
        if gain and is_pb:
            return RadioCall(f"Good lap. {cap(self.coach.name(gain.corner))} was much better, "
                             f"{say.delta(gain.loss)} quicker.", LOW, "coaching", "coaching", ttl=40)
        return None

    # -- strategy ------------------------------------------------------------
    def _strategy(self, s: Snapshot, p: Snapshot | None, plan: Plan | None, completed) -> list[RadioCall]:
        out: list[RadioCall] = []
        if plan is None or not s.is_race or self._finished or s.lap < 2:
            return out
        tr = self.tracker
        lap_start = s.lap_pct is not None and s.lap_pct < 0.25
        stops, win, rj = plan.stops_needed, plan.window, plan.rejoin
        just_pitted = tr.stint_laps < 3
        limit = {"energy": "energy", "fuel": "fuel", "tyres": "tyre life"}.get(plan.limit_reason or "", "")

        # 1. The plan, said once it's stable (lap 3+) and again when it changes.
        if stops is not None and s.lap >= 3 and lap_start and not s.is_caution:
            key = (stops, win[0] // 3 if win else None)
            if key != self._plan_said and self._cool("plan", s.t, 240):
                self._plan_said = key
                if stops == 0:
                    if not self._last_stop_said and not any(l.pit for l in tr.laps) and not s.in_pit_lane:
                        out.append(RadioCall(pick(
                            f"Strategy check: no more stops, we go to the end. {limit.capitalize()} is the limit, so manage it.",
                            "We're good to the flag on this stint. No more stops."), NORMAL, "strategy", "plan", ttl=40))
                else:
                    n = {1: "a one", 2: "a two", 3: "a three"}.get(stops, f"a {stops}")
                    w = f" Window opens lap {win[0]}, latest lap {win[1]}." if win else ""
                    out.append(RadioCall(f"Strategy: we're on {n}-stop, {limit} limited.{w}", NORMAL, "strategy", "plan",
                                         ttl=40))

        # 2. Rivals pitting around us.
        me = s.class_position or s.position or 0
        we_stopped = any(l.pit for l in tr.laps) and not stops
        for kind, car in self.strat.events:
            pos = car.class_position or car.position or 0
            window_open = win is not None and s.lap >= win[0] - 1 and stops
            if we_stopped:
                if pos < me:
                    out.append(RadioCall(f"{car.name} ahead has pitted. That's a place back to us once he's out.",
                                         NORMAL, "strategy", "rival_pit", ttl=15))
            elif pos < me:
                out.append(RadioCall(pick(f"{car.name} has boxed. Push now, this is our overcut. Big laps please.",
                                          f"Car ahead, {car.name}, is in the pits. Head down, push, push."),
                                     HIGH, "strategy", "rival_pit", ttl=15))
            elif window_open and not just_pitted and self.auto_strategy:
                self.request_box(s)
                out.append(RadioCall(f"{car.name} has boxed from behind. We cover. Box this lap, box this lap.",
                                     HIGH, "strategy", "rival_pit", ttl=15))
            else:
                out.append(RadioCall(f"{car.name} behind has pitted, he'll be quick on new tyres. Keep pushing.",
                                     NORMAL, "strategy", "rival_pit", ttl=15))

        # 3. Safety car = cheap stop, if one more stop gets us to the end.
        if (s.is_caution and p is not None and not p.is_caution and stops == 1 and not just_pitted
                and self.auto_strategy and win and s.lap >= win[0]):
            self.request_box(s)
            out.append(RadioCall(pick("Box box, box box. Safety car, it's a cheap stop. Box this lap.",
                                      "Take the stop under the safety car. Box this lap, box this lap."),
                                 CRITICAL, "strategy", "box", ttl=20))

        # 4. In the window: undercut, threat, traffic, latest lap.
        if win and stops and lap_start and not s.is_caution and not self.box_this_lap and not just_pitted:
            in_window = win[0] <= s.lap <= win[1]
            ug = plan.undercut_gain
            if in_window and s.lap == win[0] and self._cool("window_open", s.t, 600):
                msg = "Pit window is open."
                if rj:
                    msg += f" Box now and you rejoin P{rj.position}"
                    msg += f", {say.gap(rj.gap_ahead)} behind {rj.ahead}." if rj.ahead and rj.gap_ahead is not None else "."
                out.append(RadioCall(msg, NORMAL, "strategy", "window", ttl=30))
            elif in_window and s.lap >= win[1] and self.auto_strategy:
                self.request_box(s)
                out.append(RadioCall(f"That's the end of the window, {limit} won't go further. Box this lap.",
                                     HIGH, "strategy", "box", ttl=30))
            elif (in_window and ug is not None and s.gap_ahead is not None and (s.position or 0) > 1
                  and s.gap_ahead < ug and not (rj and rj.traffic) and self.auto_strategy
                  and self._cool("undercut", s.t, 300)):
                self.request_box(s)
                out.append(RadioCall(f"Undercut's on. Fresh tyres are worth about {say.delta(ug)} a lap, "
                                     f"gap ahead is {say.gap(s.gap_ahead)}. Box this lap.", HIGH, "strategy", "box",
                                     ttl=25))
            elif (in_window and ug is not None and s.gap_behind is not None and s.gap_behind < ug + 1.0
                  and self._cool("undercut_threat", s.t, 240)):
                out.append(RadioCall(f"Watch the undercut, {s.car_behind or 'car behind'} is {say.gap(s.gap_behind)} back. "
                                     "If he boxes, we cover next lap.", NORMAL, "strategy", "threat", ttl=25))
            elif in_window and rj and rj.traffic and s.lap < win[1] and self._cool("traffic", s.t, 200):
                who = rj.ahead or rj.behind
                out.append(RadioCall(f"If we stop now we come out in traffic with {who}. Stay out, we'll go for clean air.",
                                     NORMAL, "strategy", "traffic", ttl=25))

        # 5. Fill instructions on the lap we box (you set the pit menu yourself in LMU / iRacing).
        if self.box_this_lap and s.lap_pct is not None and 0.3 < s.lap_pct < 0.7 and self._fill_said_lap != s.lap:
            fuel, energy = self.strat.fill_for_stop(tr, self.box_lap or s.lap)
            self._fill_said_lap = s.lap
            if energy is not None:
                out.append(RadioCall(f"For the stop, set virtual energy to {energy * 100:.0f} percent. Four tyres.",
                                     HIGH, "strategy", "fill", ttl=30))
            elif fuel is not None:
                out.append(RadioCall(f"For the stop, we need {fuel:.0f} litres to the end. Four tyres.",
                                     HIGH, "strategy", "fill", ttl=30))

        # 6. Last stint.
        if (stops == 0 and tr.stint_laps == 2 and lap_start and not self._last_stop_said
                and any(l.pit for l in tr.laps) and plan.laps_remaining):
            self._last_stop_said = True
            out.append(RadioCall(f"That's our last stop. {say.laps(plan.laps_remaining)} to go, "
                                 f"{limit or 'energy'} is good to the end. Let's go racing.", NORMAL, "strategy", "plan",
                                 ttl=30))
        return out
