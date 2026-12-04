"""Run the engineer against the mock sim on a simulated clock and print the radio transcript.

    python tests/simulate.py [--session race|practice|qualifying] [--laps 15] [--seed 3]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engineer.brain import Brain  # noqa: E402
from engineer.calls import Engineer  # noqa: E402
from engineer.coach import Coach  # noqa: E402
from engineer.model import SessionType  # noqa: E402
from engineer.radio import RadioQueue  # noqa: E402
from engineer.sims.mock import MockSource  # noqa: E402
from engineer.tracker import Tracker  # noqa: E402


def run(session="race", laps=15, seed=3, questions=None, quiet=False, words_per_s=2.8, sc_lap=7):
    src = MockSource(seed=seed, laps=laps, session=SessionType(session), sc_lap=sc_lap)
    tr, coach = Tracker(), Coach()
    eng = Engineer({"verbosity": 2}, coach)
    q = RadioQueue()
    brain = Brain(eng, tr, coach, {"llm": False})
    questions = dict(questions or {})
    transcript = []
    speaking_until = 0.0
    dt = 0.05
    while src.lap <= laps + 1 and src.t < laps * 160:
        src.pit_request = eng.box_this_lap
        src.step(dt)
        s = src.snapshot()
        done = tr.update(s)
        for c in eng.update(s, tr, done):
            c.created = s.t
            q.push(c)
        for lap_q, text in list(questions.items()):
            if s.lap == lap_q and s.lap_pct and s.lap_pct > 0.5:
                transcript.append((s.t, s.lap, "YOU", text))
                from engineer.calls import CRITICAL, RadioCall
                q.push(RadioCall(brain.answer(text), CRITICAL, "reply", created=s.t))
                del questions[lap_q]
        if s.t >= speaking_until:
            if speaking_until and q.last_tx_end < speaking_until:
                q.mark_done(speaking_until)
            c = q.next_call(s, now=s.t)
            if c:
                transcript.append((s.t, s.lap, "ENG", c.text))
                speaking_until = s.t + 1.0 + len(c.text.split()) / words_per_s
        if src.lap > laps and s.lap_pct and s.lap_pct > 0.2:
            break
    if not quiet:
        for t, lap, who, text in transcript:
            m, sec = divmod(t, 60)
            print(f"{int(m):02d}:{sec:04.1f}  L{lap:<2} {who}  {text}")
    return transcript, tr, eng, coach


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="race")
    ap.add_argument("--laps", type=int, default=15)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--sc-lap", type=int, default=7, help="safety car lap (0 = none)")
    ap.add_argument("--no-questions", action="store_true")
    a = ap.parse_args()
    if a.no_questions:
        run(a.session, a.laps, a.seed, questions={}, sc_lap=a.sc_lap or None)
        raise SystemExit
    run(a.session, a.laps, a.seed, sc_lap=a.sc_lap or None, questions={3: "how's the fuel?", 5: "gap behind?", 9: "where am I losing time?",
                                              11: "box this lap"})
