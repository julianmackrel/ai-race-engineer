import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from engineer.calls import CRITICAL, LOW, RadioCall  # noqa: E402
from engineer.coach import Coach  # noqa: E402
from engineer.model import Snapshot  # noqa: E402
from engineer.radio import RadioQueue  # noqa: E402
from engineer.spotter import Spotter, classify  # noqa: E402
from engineer.tracks import name_corners  # noqa: E402
from tests.simulate import run  # noqa: E402

FWD = (0.0, 0.0, -1.0)     # facing -z, LMU style
LEFT = (1.0, 0.0, 0.0)     # local +x is left


def test_classify_sides_and_behind():
    me = (0.0, 0.0, 0.0)
    assert classify(me, FWD, LEFT, [(3.0, 0, 1.0)]) == (1, 0, None)            # beside, left
    assert classify(me, FWD, LEFT, [(-3.0, 0, -2.0)]) == (0, 1, None)          # beside, right, slightly ahead
    assert classify(me, FWD, LEFT, [(3.0, 0, 0), (-3.0, 0, 0)]) == (1, 1, None)
    l, r, b = classify(me, FWD, LEFT, [(0.2, 0, 10.0)])                       # tucked in 10 m behind
    assert (l, r) == (0, 0) and 4 < b < 6
    assert classify(me, FWD, LEFT, [(0.0, 0, -3.0)]) == (0, 0, None)           # directly ahead: not a side
    assert classify(me, FWD, LEFT, [(12.0, 0, 0)]) == (0, 0, None)             # pit lane / far side of track
    assert classify(me, FWD, LEFT, [(3.0, 9.0, 0)]) == (0, 0, None)            # bridge above


def _snap(l, r, behind=None):
    return Snapshot(sim="t", t=0, speed_kph=200, spot_left=l, spot_right=r, spot_behind_m=behind)


def test_spotter_debounces_and_calls_like_a_human():
    sp = Spotter()
    assert sp.update(_snap(1, 0), now=0.0) == []                 # not yet: must overlap for a moment
    assert sp.update(_snap(1, 0), now=0.25) == ["Car left."]
    assert sp.active
    assert sp.update(_snap(0, 0), now=0.3) == []                 # gone for a blink: no call
    assert sp.update(_snap(1, 0), now=0.4) == []
    assert sp.update(_snap(1, 0), now=4.3) == ["Still there."]
    assert sp.update(_snap(0, 0), now=4.4) == []
    assert sp.update(_snap(0, 0), now=5.0) == ["Clear left."]
    assert not sp.active


def test_three_wide_then_clear_all_round():
    sp = Spotter()
    sp.update(_snap(1, 1), now=0.0)
    assert sp.update(_snap(1, 1), now=0.3) == ["Three wide, you're in the middle."]
    sp.update(_snap(0, 0), now=1.0)
    assert sp.update(_snap(0, 0), now=1.6) == ["Clear all round."]


def test_spotter_silent_in_pits_or_when_unsupported():
    sp = Spotter()
    pit = _snap(1, 0)
    pit.in_pit_lane = True
    assert sp.update(pit, now=0) == [] and sp.update(pit, now=1) == []
    assert sp.update(Snapshot(sim="t", t=0, speed_kph=200), now=2) == []


def test_radio_holds_chatter_while_alongside():
    q = RadioQueue(min_gap=0, quiet_hold=0)
    q.hold = True
    q.push(RadioCall("lap summary", LOW, created=0))
    straight = Snapshot(sim="t", t=0, speed_kph=250, throttle=1)
    assert q.next_call(straight, now=1) is None
    q.push(RadioCall("Safety car", CRITICAL, created=1))
    assert q.next_call(straight, now=1.1).text == "Safety car"
    q.hold = False
    assert q.next_call(straight, now=2).text == "lap summary"


def test_spotter_cuts_in_and_engineer_call_is_handed_back():
    from engineer.voice.tts import Speaker

    class Slow:
        def synth(self, text):
            return np.zeros(24000 * 2, np.float32), 24000      # 2 s of silence per sentence

    sp = Speaker(Slow(), {"radio_fx": False, "volume": 0.0})
    cut = []
    sp.on_cut = cut.append
    sp.say("Box this lap. Fuel for two more.")
    time.sleep(0.5)
    sp.say_urgent("Car left.")
    t0 = time.time()
    while sp.busy and time.time() - t0 < 10:
        time.sleep(0.05)
    assert cut == ["Box this lap. Fuel for two more."]


def test_demo_race_has_spotter_calls():
    from engineer.sims.mock import MockSource
    src, sp, lines = MockSource(seed=3, laps=4), Spotter(), []
    while src.lap <= 4:
        src.step(0.05)
        lines += sp.update(src.snapshot(), now=src.t)
    assert any(l.startswith("Car ") for l in lines) and any(l.startswith("Clear") for l in lines)
    assert len(lines) < 60


# ---------------------------------------------------------------- corner names
def test_monza_corner_names():
    names = name_corners([0.112, 0.358, 0.437, 0.493, 0.66, 0.855], "Autodromo Nazionale Monza", 5793)
    assert [names[i] for i in range(6)] == ["the Rettifilo", "Roggia", "Lesmo 1", "Lesmo 2", "Ascari",
                                           "the Parabolica"]


def test_unmatched_and_unknown_tracks():
    names = name_corners([0.12, 0.35, 0.44, 0.50, 0.60, 0.68, 0.87], "Autodromo Nazionale Monza", 5793)
    assert names[4] == "the corner after Lesmo 2"
    assert name_corners([0.1, 0.5], "Unknown Ring", 4000) == {}
    assert name_corners([0.1], "Monza Junior", 2400) == {}            # different layout length


def test_coaching_uses_names_on_known_track():
    from engineer.sims.mock import MockSource
    import engineer.tracks as T
    # Pretend the demo track is in the database with corners at the mock's apex positions.
    apexes = [420, 900, 1350, 1900, 2350, 2900, 3400, 3900, 4500]
    fake = [{"name": "Mockingbird", "match": ["mockingbird"], "length_m": 4800,
             "corners": [{"at": a / 4800, "name": f"Bend {i + 1}"} for i, a in enumerate(apexes)]}]
    orig = T.load
    T.load = lambda path=T.DB: fake
    try:
        _, _, eng, coach = run("practice", laps=5, seed=1, quiet=True, questions={})
    finally:
        T.load = orig
    assert any(n.startswith("Bend") for n in coach.names.values())
    assert "corner map, Mockingbird Park" in coach.map_line
