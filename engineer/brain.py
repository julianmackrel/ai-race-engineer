"""Answers the driver.

Two layers, because latency matters at 280 km/h:
1. Local intents: commands ("box this lap", "quiet") and plain factual questions
   ("fuel?", "gap behind?") are answered instantly from telemetry, offline.
2. Claude: anything open-ended ("should we pit for softs?", "why am I slow in
   sector two?", "how's the stint looking?") goes to the model with a compact
   telemetry summary. Its replies are radio-short.
"""
from __future__ import annotations

import json
import random
import re

from . import speech as say
from .calls import Engineer
from .coach import Coach
from .tracker import Tracker

SYSTEM = """You are the race engineer on the pit wall, talking to your driver over team radio during a sim race \
(Le Mans Ultimate, F1 25 or iRacing). You are calm, precise and supportive, like an experienced F1 or WEC race engineer.

How you speak:
- Radio style. Hard limit: two short sentences, about 25 words. The driver is at 250 km/h and can take in one \
idea at a time. Pick the single most useful thing; leave the rest unless they ask for detail.
- Lead with the answer, then the reason. No greetings, no filler, no "great question".
- Say numbers the way engineers do: lap times like "1 32 point 4", gaps like "point eight" or "two point one", \
fuel in litres to one decimal, energy and tyre life in percent.
- Only use facts from the telemetry block. If something isn't in it, say you don't have that data. Never invent numbers.
- Plain text only: no markdown, lists or symbols, because it is read aloud by text to speech.

How you think:
- Strategy questions: give a clear recommendation and the one reason that matters (fuel or energy margin, tyre life, \
gap to cars around, laps left, weather). If it's close, say so and say what would change your mind.
- Driving questions: use the corner coaching data (time lost per corner versus the best lap) and give one concrete, \
actionable change at a time.
- Keep the driver's head in the game. If they're frustrated, be steady and give them something to focus on.
- Multi-class races (LMU): the driver races their own class. Quote class_position (e.g. "P14 in GT3"), never the \
overall position, and the gaps and car names given are to cars in the same class.
- Car feel complaints ("no feeling in the front left", "rear is loose"): check that tyre's temperature against \
optimal_c and its pressure first. Cold tyres are the usual cause early in a stint; say what to do about it.
- Brake temperatures of 200 to 750 C are normal for race brakes. Don't mention them unless they're above 800 C or the driver asks about brakes.
- Don't call a fuel or energy problem unless the strategy block says so; early-race consumption figures are rough.

Actions: if the driver asks you to do something the pit wall controls, or you both agree on it, add a final line \
with exactly one of: ACTION: box_this_lap | ACTION: cancel_box | ACTION: quiet | ACTION: normal_radio | ACTION: more_radio"""

PERSONALITIES = {
    "classic": "",
    "banter": """

Personality: you're expressive and you have a quick, dry sense of humour, like a race engineer who's been with this driver for years. Let it show: get properly excited about overtakes and personal bests, be warm when they're down, and drop a light one-liner or a bit of teasing when the moment allows (small talk, good laps, harmless mistakes, frustration). Exclamation marks are fine, the voice reads them with energy. The joke never replaces the information: answer first, then the quip, still within the length limit. Never joke during safety cars, flags, damage, pit calls, or when an instruction has to be crystal clear.""",
}

ACTIONS = {"box_this_lap", "cancel_box", "quiet", "normal_radio", "more_radio"}


class Brain:
    def __init__(self, engineer: Engineer, tracker: Tracker, coach: Coach, cfg: dict):
        self.eng, self.tr, self.coach = engineer, tracker, coach
        self.model = cfg.get("llm_model", "claude-haiku-5-5")
        self.effort = cfg.get("llm_effort", "low")
        self._cfg = cfg
        self.set_personality(cfg.get("personality", "classic"))
        self.client = None
        self.llm_error = "disabled in config"
        if cfg.get("llm", True):
            self.llm_error = None
            self._init_client()
        self.messages: list = []

    def set_personality(self, personality: str) -> None:
        """Rebuild Claude's instructions; also switches the scripted calls' style."""
        self.personality = personality
        self.eng.personality = personality
        notes = str(self._cfg.get("personality_notes", "")).strip()
        name = str(self._cfg.get("driver_name", "")).strip()
        self.system = SYSTEM + PERSONALITIES.get(personality, "")
        if name:
            self.system += f"\n\nThe driver's name is {name}; use it now and then, like a real engineer would."
        if notes:
            self.system += f"\n\nNotes from the driver about how they like their engineer:\n{notes}"
        self.messages = []          # new instructions -> fresh conversation

    def _init_client(self) -> None:
        import os
        # The SDK builds a client without credentials and only fails on the first request,
        # so check for a key up front and stay local-only without one.
        if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
            self.llm_error = "no ANTHROPIC_API_KEY set"
            return
        try:
            import anthropic
            self._anthropic = anthropic
            self.client = anthropic.Anthropic()
        except Exception as e:  # no SDK / bad config
            self.llm_error = str(e)

    # -------------------------------------------------------------- local
    def local(self, text: str) -> str | None:
        t = text.lower().strip(" .?!,")
        s = self.tr.snap
        strategic = re.search(r"\b(should|what do you think|strategy|plan|why|how do i|how can i|could we|"
                              r"would it|worth|recommend|options?)\b", t)

        # commands
        if s is not None and re.search(r"\b(what'?s the plan|strategy|when (do|should) (we|i) (box|pit|stop)|"
                                        r"how many stops|where (would|do|will) (i|we) (come out|rejoin)|"
                                        r"if (i|we) (box|pit)|pit window|undercut|overcut)\b", t) \
                and not re.search(r"\b(should|worth|think)\b", t):
            return self.plan_text()
        if re.search(r"\b(cancel|don'?t|no) (the )?box\b|\bstay(ing)? out\b", t):
            self.eng.cancel_box()
            return "Copy, we stay out."
        if re.search(r"\b(box|pit|pitting|boxing)\b.*\b(this lap|now|next time|in)\b|\bi'?m boxing\b|\bbox box\b", t) \
                and not strategic and not re.search(r"\b(where|would|if|when)\b", t):
            self.eng.request_box(s)
            # Even late in the lap the pit entry may still be ahead, so it's always "this lap";
            # the request stays live into next lap in case the entry was already missed.
            return "Copy, box this lap. We're ready for you."
        if re.search(r"\b(radio silence|quiet|shut up|stop talking|leave me alone|less talk)\b", t):
            self.eng.verbosity = 0
            return "Copy. Quiet from me unless it's important."
        if re.search(r"\b(more info|talk to me more|more radio|chatty|keep me updated)\b", t):
            self.eng.verbosity = 3
            return "Copy, I'll keep you updated every lap."
        if re.search(r"\b(normal radio|back to normal|essentials)\b", t):
            self.eng.verbosity = 2
            return "Copy, normal radio."
        if re.search(r"\b(no|stop|less) coaching\b", t):
            self.eng.coaching = False
            return "Copy, no more coaching."
        if re.search(r"\b(coach me|coaching on|help me find time)\b", t):
            self.eng.coaching = True
            return "Copy, I'll tell you where the time is after each lap."
        if re.search(r"\b(radio check|hear me|do you copy|you there)\b", t):
            return "Loud and clear."

        # How the car feels, frustration, anything with nuance: that needs Claude, not a readout.
        complaint = re.search(r"\b(feel|feeling|grip|sliding|slides|understeer|oversteer|loose|snappy|nervous|"
                              r"vibrat\w*|struggl\w*|can'?t|doing (so )?bad|terrible|give up|help)\b", t)
        if strategic or complaint or s is None:
            return None
        short = len(t.split()) <= 6

        # plain factual questions
        if re.search(r"\b(fuel|energy)\b", t):
            return self._fuel()
        if re.search(r"\bhow far (behind|back|off)\b|\bgap to (the )?(car )?(ahead|in front|leader)\b", t):
            return self._gap_ahead(s)
        if re.search(r"\b(car behind|gap behind|behind me|who'?s behind|anyone behind|anybody behind)\b|"
                     r"\bgaps?\b.*\b(behind|back)\b", t):
            if not s.gap_behind:
                return "Nobody close behind."
            who = f"{s.car_behind}, " if s.car_behind else "Car behind at "
            return f"{who}{say.gap(s.gap_behind)} back." + self._trend("behind")
        if re.search(r"\bgap(s)?\b.*\b(ahead|front|in front)\b|\b(ahead|in front)\b", t):
            return self._gap_ahead(s)
        if re.search(r"\bgaps?\b", t):
            a = f"Ahead {say.gap(s.gap_ahead)}" if s.gap_ahead else "Clear ahead"
            b = f"behind {say.gap(s.gap_behind)}" if s.gap_behind else "clear behind"
            return f"{a}, {b}."
        if re.search(r"\b(position|where am i running|what position|p what)\b", t):
            return f"You're P{s.class_position or s.position}." if s.position else "No position data."
        if re.search(r"\b(tyres?|tires?|temps?|wear)\b", t) and short:
            return self._tyres(t)
        if re.search(r"\b(best lap|fastest lap|personal best)\b", t):
            b = self.tr.best.time if self.tr.best else s.best_lap_time
            return f"Best is {say.laptime(b)}." if b else "No timed lap yet."
        if re.search(r"\b(last lap|lap time)\b", t):
            l = self.tr.laps[-1] if self.tr.laps else None
            return f"Last lap {say.laptime(l.time)}." if l else "No lap completed yet."
        if re.search(r"\b(how many laps|laps (left|to go|remaining)|how long)\b", t):
            rem = self.tr.laps_remaining()
            return f"About {say.laps(rem)} to go." if rem is not None else "I don't have the race length."
        if re.search(r"\b(where am i losing|where('s| is) the time|losing time|find time|how am i doing)\b", t):
            return self._coaching()
        if re.search(r"\b(damage)\b", t):
            if not s.damage:
                return "No damage showing, car looks fine."
            return "Damage on " + ", ".join(p.replace("_", " ") for p in s.damage) + "."
        if re.search(r"\b(rain|weather)\b", t):
            if s.rain_forecast_pct is not None:
                return f"Rain chance {s.rain_forecast_pct} percent. Track {s.track_temp_c:.0f} degrees."
            if s.rain is not None:
                return "It's raining." if s.rain > 0.1 else f"Dry. Track {s.track_temp_c:.0f}, air {s.air_temp_c:.0f}."
        if re.search(r"\bbrake bias\b", t):
            bb = s.brake_bias_rear
            return f"Brake bias is {(1 - bb) * 100:.1f} percent front." if bb else "I can't see brake bias."
        return None

    def _trend(self, which: str) -> str:
        ch = self.tr.last_gap_change(which)
        if ch is None or abs(ch) < 0.1:
            return ""
        if which == "ahead":
            return f" You're taking {say.delta(ch)} a lap." if ch < 0 else f" He's pulling {say.delta(ch)} a lap."
        return f" He's closing {say.delta(ch)} a lap." if ch < 0 else " You're pulling away."

    def _fuel(self) -> str:
        es, fs = self.tr.energy_status(), self.tr.fuel_status()
        s = self.tr.snap
        if es:
            msg = f"Energy {say.pct(es['energy'])}, about {say.laps(es['laps_left'])} worth."
            if "margin_laps" in es:
                m = es["margin_laps"]
                msg += f" That's plus {say.laps(m)} to the end." if m >= 0 else f" We're short {say.laps(-m)}, need to save."
            return msg
        if fs:
            msg = f"{say.litres(fs['fuel_l'])} on board, {say.laps(fs['laps_left'])} worth."
            if "margin_laps" in fs:
                m = fs["margin_laps"]
                msg += f" Plus {say.laps(m)} at the flag." if m >= 0 else f" We're short {say.laps(-m)}, save {(-fs['margin_l'] / max(fs['remaining_laps'], 0.5)):.2f} a lap."
            return msg
        if s and s.fuel_l is not None:
            return f"{say.litres(s.fuel_l)} on board. I need a full lap to work out consumption."
        return "No fuel data."

    def _gap_ahead(self, s) -> str:
        if not s.gap_ahead:
            return "Nobody ahead of you." if (s.class_position or s.position) == 1 else "I don't have the gap ahead yet."
        who = f"{s.car_ahead}" if s.car_ahead else "the car ahead"
        out = f"{say.gap(s.gap_ahead)} to {who}." + self._trend("ahead")
        return out[0].upper() + out[1:]

    def _tyres(self, question: str = "") -> str:
        s = self.tr.snap
        names = ("front left", "front right", "rear left", "rear right")
        t = [w.surface_c for w in s.wheels]
        opt = next((w.optimal_c for w in s.wheels if w.optimal_c and 50 < w.optimal_c < 130), None)

        def state(x: float) -> str:
            if opt is None:
                return ""
            if x < opt - 15:
                return ", cold"
            if x > opt + 15:
                return ", hot"
            return ", in the window"

        parts = []
        corner = next((i for i, n in enumerate(names) if n in question), None)
        if corner is not None and t[corner] is not None:
            parts.append(f"{names[corner].capitalize()} is {t[corner]:.0f} degrees{state(t[corner])}"
                         + (f", target is {opt:.0f}" if opt else ""))
        elif all(x is not None for x in t):
            f, r = (t[0] + t[1]) / 2, (t[2] + t[3]) / 2
            parts.append(f"Fronts {f:.0f}{state(f)}, rears {r:.0f}{state(r)}")
        wear = [w.wear for w in s.wheels if w.wear is not None]
        if wear:
            worst = min(wear)
            parts.append("tyres are fresh" if worst > 0.95 else f"worst tyre at {worst * 100:.0f} percent")
        if s.sim == "iracing":
            parts.append("those are pit readings")
        return (", ".join(parts) + ".") if parts else "No tyre data."

    def _coaching(self) -> str:
        top = self.coach.summary()[:2]
        if not top:
            return "Need a couple more clean laps before I can tell you."
        bits = [f"{c['corner']}, about {say.delta(c['avg_loss_last_laps_s'])}" for c in top
                if c["avg_loss_last_laps_s"] > 0.04]
        return ("Biggest losses are " + " and ".join(bits) + ".") if bits else "You're consistent, no single corner stands out."

    def plan_text(self) -> str:
        p = self.eng.strat.plan
        if p is None:
            return "No strategy outside a race. Just get the laps in."
        if p.stops_needed is None:
            return "Give me a couple more laps to nail the consumption, then I'll have the plan."
        bits = []
        if self.eng.box_this_lap:
            bits.append("We're boxing this lap.")
        if p.stops_needed == 0:
            bits.append("No more stops, we go to the end.")
        else:
            n = {1: "One", 2: "Two"}.get(p.stops_needed, str(p.stops_needed))
            bits.append(f"{n} {'stop' if p.stops_needed == 1 else 'stops'} to go.")
            if p.window:
                bits.append(f"Window is lap {p.window[0]} to {p.window[1]}.")
        if p.rejoin and p.stops_needed:
            r = p.rejoin
            bits.append(f"Box now and you'd come out P{r.position}" +
                        (f", {say.gap(r.gap_ahead)} behind {r.ahead}." if r.ahead and r.gap_ahead is not None else "."))
        if p.undercut_gain and p.stops_needed:
            bits.append(f"Fresh tyres are worth about {say.delta(p.undercut_gain)} a lap.")
        return " ".join(bits)

    # ---------------------------------------------------------------- LLM
    def ask_llm(self, text: str) -> str:
        if self.client is None:
            return self.offline_reply(text)
        state = self.tr.summary()
        state["corner_coaching"] = self.coach.summary()[:6]
        state["box_this_lap_planned"] = self.eng.box_this_lap
        state["strategy"] = self.eng.strat.plan.as_dict() if self.eng.strat.plan else None
        user = f"<telemetry>\n{json.dumps(state, separators=(',', ':'), default=str)}\n</telemetry>\n\nDriver: {text}"
        if len(self.messages) > 40:          # start a fresh thread rather than editing history
            self.messages = []
        msgs = self.messages + [{"role": "user", "content": user}]
        a = self._anthropic
        extra = {}
        if any(self.model.startswith(m) for m in ("claude-opus-5", "claude-sonnet-5-5", "claude-fable-5")):
            # server-side refusal fallback; Haiku doesn't support it
            extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        try:
            resp = self.client.beta.messages.create(
                model=self.model,
                max_tokens=16000,
                system=self.system,
                messages=msgs,
                output_config={"effort": self.effort},
                **extra,
            )
        except a.RateLimitError:
            return "Data link's busy, give me a second and ask again."
        except a.APIConnectionError:
            return "Lost the data link, I can't reach the strategy team."
        except a.APIStatusError as e:
            self.llm_error = str(e)
            return "Having trouble with the data link."
        except Exception as e:      # auth/config problems etc.: never take the radio down
            self.llm_error = str(e)
            return self.offline_reply(text)
        if resp.stop_reason == "refusal":
            return "Say again?"
        out = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
        if not re.search(r"\b(explain|detail|in depth|tell me more|walk me through|everything)\b", text.lower()):
            out = self._radio_length(out)
        self.messages = msgs + [{"role": "assistant", "content": resp.content}]
        return self._apply_actions(out)

    def _apply_actions(self, out: str) -> str:
        lines = out.splitlines()
        keep = []
        for ln in lines:
            m = re.match(r"\s*ACTION:\s*(\w+)", ln)
            if m and m.group(1) in ACTIONS:
                act = m.group(1)
                if act == "box_this_lap":
                    self.eng.request_box(self.tr.snap)
                elif act == "cancel_box":
                    self.eng.cancel_box()
                elif act == "quiet":
                    self.eng.verbosity = 0
                elif act == "normal_radio":
                    self.eng.verbosity = 2
                elif act == "more_radio":
                    self.eng.verbosity = 3
            else:
                keep.append(ln)
        return " ".join(x.strip() for x in keep if x.strip())

    def offline_reply(self, text: str) -> str:
        """Best reply without Claude: strategy if it's about stopping, otherwise acknowledge
        the way an engineer would, and point at what we can answer."""
        t = text.lower().strip()
        if self.eng.strat.plan is not None and re.search(r"\b(pit|box|stop|tyres?|strategy|undercut)\b", t):
            return self.plan_text()
        if re.search(r"\b(fun|enjoy|let'?s go|good one|ready|feeling good|come on)\b", t):
            return random.choice(["Copy that. Let's have a good one.", "Copy. Enjoy it, we've got your back.",
                                  "Love it. Let's get to work."])
        if re.search(r"\b(thanks|thank you|cheers|nice one|good job)\b", t):
            return random.choice(["No worries.", "Anytime.", "Copy, good work out there."])
        if t.endswith("?") or re.match(r"(what|how|why|where|when|who|is|are|can|do|does|should)\b", t):
            return "I don't have that one. Ask me about fuel, gaps, tyres, position or the plan."
        return random.choice(["Copy.", "Copy that.", "Understood."])

    @staticmethod
    def _radio_length(out: str, max_sentences: int = 2) -> str:
        """Keep replies radio-short: the model is asked for two sentences but sometimes runs on.
        ACTION lines are kept so commands still work."""
        lines = out.splitlines()
        actions = [l for l in lines if re.match(r"\s*ACTION:", l)]
        prose = " ".join(l.strip() for l in lines if l.strip() and l not in actions)
        sents = re.split(r"(?<=[.!?])\s+", prose)
        if len(sents) > max_sentences:
            prose = " ".join(sents[:max_sentences])
        return "\n".join([prose] + actions)

    def answer(self, text: str) -> str:
        try:
            local = self.local(text)
            return local if local is not None else self.ask_llm(text)
        except Exception as e:     # a reply must never crash the radio
            print(f"[brain] {type(e).__name__}: {e}")
            return "Say again?"
