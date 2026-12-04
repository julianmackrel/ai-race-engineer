import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ctypes as C  # noqa: E402

import numpy as np  # noqa: E402

from engineer import speech as say  # noqa: E402
from engineer.brain import Brain  # noqa: E402
from engineer.calls import CRITICAL, LOW, Engineer, RadioCall  # noqa: E402
from engineer.coach import Coach  # noqa: E402
from engineer.model import Flag, SessionType, Snapshot  # noqa: E402
from engineer.radio import RadioQueue  # noqa: E402
from engineer.sims import f1_25, lmu  # noqa: E402
from engineer.tracker import Tracker  # noqa: E402
from engineer.voice import fx  # noqa: E402
from tests.simulate import run  # noqa: E402


# ---------------------------------------------------------------- speech
def test_laptime_words():
    assert say.laptime(92.345) == "1 32 point 3"
    assert say.laptime(65.06) == "1 oh 5 point 1"
    assert say.laptime(59.97) == "1 minute flat"
    assert say.gap(0.8) == "point eight"
    assert say.gap(1.43) == "1.4"


# ---------------------------------------------------------------- layouts
def test_lmu_struct_sizes_match_rf2_layout():
    # These sizes match the long-standing rF2 internals layout LMU's header is based on.
    assert C.sizeof(lmu.TelemWheel) == 260
    assert C.sizeof(lmu.TelemInfo) == 1888
    assert C.sizeof(lmu.VehScoring) == 584
    assert C.sizeof(lmu.ScoringInfo) == 548
    assert lmu.TelemInfo.mWheel.offset == 1888 - 4 * 260


def test_f1_struct_sizes():
    assert f1_25.HEADER.size == 29
    assert f1_25.LAP.size == 57
    assert f1_25.TEL.size == 60
    assert f1_25.STATUS.size == 55
    assert f1_25.DAMAGE.size == 46


def _hdr(pid, player=0):
    return f1_25.HEADER.pack(2025, 25, 1, 0, 1, pid, 123, 100.0, 1, 1, player, 255)


def test_f1_packets_build_snapshot():
    src = f1_25.F125Source(port=0)
    lap = []
    for i in range(22):
        # last lap 90.5s, cur 10s, gap to car in front 1.234s, position i+1, lap 5
        lap.append(f1_25.LAP.pack(90500, 10000, 0, 0, 0, 0, 1234, 0, 0, 0, 300.0, 1000.0, 0.0,
                                  i + 1, 5, 0, 0, 0, 0, 0, 0, 2, 0, 0, i + 1, 4, 2, 0, 0, 0, 0, 300.0, 3))
    src.feed(_hdr(2, player=3) + b"".join(lap) + b"\xff\xff")
    tel = [f1_25.TEL.pack(250, 1.0, 0.0, 0.0, 0, 7, 11000, 0, 50, 0, 500, 510, 520, 530,
                          80, 81, 90, 91, 95, 96, 100, 101, 100, 21.5, 21.6, 23.0, 23.1, 0, 0, 0, 0)] * 22
    src.feed(_hdr(6, player=3) + b"".join(tel) + b"\x00\x00\x00")
    src.last_packet = __import__("time").monotonic()
    s = src.build()
    assert s.position == 4 and s.lap == 5
    assert abs(s.last_lap_time - 90.5) < 1e-6
    assert abs(s.gap_ahead - 1.234) < 1e-6
    assert abs(s.gap_behind - 1.234) < 1e-6
    # F1 sends RL,RR,FL,FR; we store FL,FR,RL,RR
    assert [w.surface_c for w in s.wheels] == [90.0, 91.0, 80.0, 81.0]
    assert [w.brake_c for w in s.wheels] == [520.0, 530.0, 500.0, 510.0]


# ---------------------------------------------------------------- radio discipline
def test_radio_waits_for_straight_but_flags_go_now():
    q = RadioQueue(min_gap=0, quiet_hold=0.3)
    braking = Snapshot(sim="t", t=0, speed_kph=200, brake=0.9, throttle=0, steer=0.4)
    straight = Snapshot(sim="t", t=0, speed_kph=250, brake=0, throttle=1, steer=0.02)
    q.push(RadioCall("coaching tip", LOW, created=0))
    assert q.next_call(braking, now=1.0) is None
    q.push(RadioCall("Safety car", CRITICAL, created=1))
    assert q.next_call(braking, now=1.1).text == "Safety car"
    assert q.next_call(straight, now=1.2) is None          # straight not held long enough yet
    assert q.next_call(straight, now=1.6).text == "coaching tip"


def test_stale_calls_dropped():
    q = RadioQueue(min_gap=0, quiet_hold=0)
    q.push(RadioCall("old gap", LOW, ttl=5, created=0))
    assert q.next_call(Snapshot(sim="t", t=0), now=10) is None


# ---------------------------------------------------------------- brain intents
def _brain():
    tr, coach = Tracker(), Coach()
    eng = Engineer({}, coach)
    s = Snapshot(sim="t", t=10, session=SessionType.RACE, lap=3, lap_pct=0.3, gap_ahead=1.2, gap_behind=0.6,
                 position=4, fuel_l=20.0)
    tr.update(s)
    return Brain(eng, tr, coach, {"llm": False}), eng


def test_commands_and_questions():
    b, eng = _brain()
    assert "box" in b.answer("box this lap").lower() and eng.box_this_lap
    assert "stay out" in b.answer("cancel the box").lower() and not eng.box_this_lap
    assert "point six" in b.answer("gap behind?")
    assert "1.2" in b.answer("what's the gap ahead")
    assert "P4" in b.answer("what position am I")
    b.answer("radio silence please")
    assert eng.verbosity == 0
    assert b.local("should we pit for softs?") is None     # strategic -> goes to the LLM


# ---------------------------------------------------------------- whole-race behaviour
def test_simulated_race_has_core_calls():
    transcript, tr, eng, coach = run("race", laps=12, seed=3, quiet=True,
                                     questions={6: "box this lap"})
    eng_lines = [t for _, _, who, t in transcript if who == "ENG"]
    text = " ".join(eng_lines)
    assert "Radio check" in eng_lines[0]
    assert "Safety car" in text and "Green" in text
    assert "Box box" in text and "Out of the pits" in text
    assert "Chequered flag" in eng_lines[-1]
    assert len(tr.laps) >= 11 and tr.fuel_per_lap
    assert coach.corners, "corners should be detected from the reference lap"
    # never two lap summaries in a row without driving in between
    assert all(eng_lines[i] != eng_lines[i + 1] for i in range(len(eng_lines) - 1))


def test_corner_detection_finds_mock_corners():
    _, tr, _, coach = run("practice", laps=4, seed=1, quiet=True, questions={})
    assert 7 <= len(coach.corners) <= 10      # mock track has 9 corners


# ---------------------------------------------------------------- audio
def test_radio_fx_shapes_audio():
    sr = 24000
    t = np.arange(sr) / sr
    x = (np.sin(2 * np.pi * 120 * t) + np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    y = fx.radio(x, sr, seed=0)
    assert y.dtype == np.float32 and len(y) > len(x) and np.max(np.abs(y)) <= 0.86
    spec = np.abs(np.fft.rfft(y))
    f = np.fft.rfftfreq(len(y), 1 / sr)
    assert spec[(f > 100) & (f < 140)].mean() < spec[(f > 950) & (f < 1050)].mean() * 0.2


# ---------------------------------------------------------------- strategy
def _eng_text(transcript):
    return " ".join(t for _, _, who, t in transcript if who == "ENG")


def test_one_stop_plan_and_undercut():
    transcript, tr, eng, _ = run("race", laps=26, seed=3, quiet=True, sc_lap=None, questions={})
    text = _eng_text(transcript)
    assert "one-stop" in text and "Window opens lap" in text
    assert "Pit window is open" in text and "rejoin P" in text
    assert "set virtual energy to" in text
    assert "last stop" in text
    assert "short by" not in text, "don't tell the driver to save to the flag when a stop is planned"
    assert sum(1 for l in tr.laps if l.pit) >= 1
    assert eng.strat.measured_losses and 30 < eng.strat.measured_losses[0] < 70


def test_safety_car_triggers_cheap_stop():
    transcript, *_ = run("race", laps=26, seed=3, quiet=True, sc_lap=9, questions={})
    text = _eng_text(transcript)
    assert "safety car" in text.lower() and "cheap stop" in text.lower() or "Take the stop under the safety car" in text


def test_driver_strategy_questions_answered_offline():
    transcript, *_ = run("race", laps=26, seed=3, quiet=True, sc_lap=None,
                         questions={6: "what's the plan?", 8: "where would I come out if I box now?"})
    lines = [(w, x) for _, _, w, x in transcript]
    replies = [lines[i + 1][1] for i, (w, _) in enumerate(lines) if w == "YOU"]
    assert all("stop" in r.lower() for r in replies), replies
    assert "come out P" in replies[1]


def test_no_api_key_replies_without_crashing(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    tr, coach = Tracker(), Coach()
    eng = Engineer({}, coach)
    tr.update(Snapshot(sim="t", t=1, session=SessionType.RACE, lap=2, lap_pct=0.2))
    b = Brain(eng, tr, coach, {})
    assert b.client is None and "ANTHROPIC_API_KEY" in b.llm_error
    assert b.answer("We're gonna have fun today.") in ("Copy that. Let's have a good one.",
                                                       "Copy. Enjoy it, we've got your back.", "Love it. Let's get to work.")
    reply = b.answer("Are we gonna have fun today?")
    assert any(x in reply for x in ("Ask me about", "Copy", "Love it")), reply
    assert b.answer("what's the capital of France?").startswith("I don't have that one")


def test_bad_key_does_not_crash(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-invalid")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9")   # nothing listening: connection error
    tr, coach = Tracker(), Coach()
    eng = Engineer({}, coach)
    tr.update(Snapshot(sim="t", t=1, session=SessionType.RACE, lap=2, lap_pct=0.2))
    b = Brain(eng, tr, coach, {})
    b.client = b.client.with_options(max_retries=0, timeout=2)
    reply = b.answer("why am I slow in sector two?")
    assert isinstance(reply, str) and reply


# ---------------------------------------------------------------- regressions from the Monza races
def _laps_with_start_refuel():
    """Session starts with 120 L in the garage, the sim sets 40 L at the race start, then ~3 L/lap."""
    tr = Tracker()
    fuel, t = 120.0, 0.0
    for lap in range(1, 4):
        for k in range(20):
            pct = k / 20
            if lap == 1 and k == 1:
                fuel = 40.0                     # race start fuel set by the sim
            elif k > 0:
                fuel -= 0.15
            t += 4
            tr.update(Snapshot(sim="lmu", t=t, session=SessionType.RACE, lap=lap, lap_pct=pct, fuel_l=fuel,
                               fuel_capacity_l=120.0, time_remaining=None, track_length_m=5000,
                               current_lap_time=pct * 80, speed_kph=200))
    for _ in range(80):                         # let the last lap's official time resolve
        t += 0.05
        tr.update(Snapshot(sim="lmu", t=t, session=SessionType.RACE, lap=4, lap_pct=0.01, fuel_l=fuel,
                           fuel_capacity_l=120.0, track_length_m=5000, current_lap_time=0.5, speed_kph=200))
    return tr


def test_start_refuel_does_not_poison_fuel_per_lap():
    tr = _laps_with_start_refuel()
    assert tr.fuel_per_lap is not None and tr.fuel_per_lap < 5, tr.fuel_per_lap


def test_no_fuel_critical_without_known_race_length():
    tr = _laps_with_start_refuel()
    eng = Engineer({}, Coach())
    s = tr.snap
    s.lap_pct, s.fuel_l = 0.6, 2.0             # nearly empty, but race length unknown
    calls = eng.update(s, tr, [])
    assert not any("critical" in c.text.lower() for c in calls)


def test_race_length_uses_whichever_limit_ends_first():
    tr = Tracker()
    tr.update(Snapshot(sim="t", t=1, session=SessionType.RACE, lap=2, lap_pct=0.0, laps_total=30, time_remaining=300))
    tr.laps = [type("L", (), {"time": 100.0, "clean": True, "number": 2})()]
    assert 3.5 < tr.laps_remaining() < 4.5      # 300 s at 100 s/lap, not 29 laps
