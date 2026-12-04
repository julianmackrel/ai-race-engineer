# What a real race engineer does, and how this app copies it

## 1. The job

The race engineer is the one voice the driver hears. On F1 and WEC teams, information from strategists,
performance engineers and data engineers goes to the driver through that one person. That keeps the radio
clear and the driver's attention on driving. ([Ferrari at Le Mans](https://www.ferrari.com/en-CA/magazine/articles/ferrari-car-engineers-at-le-mans),
[F1: what does a race engineer do](https://www.formula1.com/en/latest/article/inside-the-f1-drivers-bubble-what-does-a-race-engineer-actually-do.QyLxjYSE3cy4ZEoZVSd7W),
[Jolyon Palmer on the driver–engineer relationship](https://www.formula1.com/en/latest/article/ex-f1-driver-jolyon-palmer-explains-the-complex-and-crucial-relationship.6VmKLC49W63g7DdutTLkQy))

During a session the engineer:

- **Reports the lap at the line.** Lap time, the delta to target or best, position, and gaps ahead and behind
  with the trend ("gap 1.2, you took three tenths"). Gaps are given in seconds and tenths.
  ([F1 jargon](https://www.planetf1.com/news/f1-jargon-decoded-common-terms-glossary))
- **Manages fuel and energy.** They give consumption targets, call "lift and coast" when the car is short, and
  give the margin to the end. In WEC Hypercar and LMU the limit is the *virtual energy* allocation, not fuel in
  the tank. ([Motorsport: virtual energy](https://www.motorsport.com/imsa/news/how-virtual-energy-has-become-a-defining-principle-in-hypercar-racing/10531672/),
  [Le Mans pit strategy](https://www.24h-lemans.com/en/news/pit-stop-tactics-a-major-factor-at-the-24-hours-of-le-mans-60740))
- **Manages tyres.** They watch temperature windows (fronts or rears overheating), degradation, and tyre life.
- **Calls the race.** Flags, safety car ("keep the delta positive"), traffic and blue flags, faster classes in
  multi-class racing, penalties and track limits, damage, and "box box", said twice so it's heard.
- **Coaches.** In practice and qualifying especially, they tell the driver where the time is going, often
  corner by corner from data overlays against the best lap.
  ([McLaren's coaching of Norris](https://www.motorsport.com/f1/news/whats-behind-mclarens-heavy-norris-coaching-in-f1-austrian-gp/10737950/))
- **Manages the driver.** Engineers stay calm and terse, match the driver's preferences (some want silence,
  some want every number), and give one clear instruction rather than three.
  ([Verstappen and Lambiase at Spa](https://www.formula1.com/en/latest/article/use-your-head-a-bit-more-relive-the-terse-radio-messages-between-verstappen.2j7fFfxfs3bqOFCaVbmGOx))

Unwritten rules of radio discipline (from how teams operate, and how Crew Chief and other sim tools handle it):

1. **Don't talk in braking zones or mid-corner.** Wait for a straight. Safety calls are the only exception.
2. **Old information is worse than no information.** A gap from two corners ago gets dropped, not read late.
3. **Priorities:** safety and flags, then pit and strategy, then the lap report, then coaching.
4. **Consistent vocabulary.** "Box box", "copy", "delta", "point eight", "plus 1.2 laps".
5. **The driver controls the volume.** "Quiet" means quiet.

## 2. How the app maps to that

| Engineer behaviour | Where it lives |
|---|---|
| Lap summary at the line: time, PB, gaps and trend, energy margin, tyres | `calls.py` `_lap_complete` |
| Waits for a straight; flags interrupt; stale calls expire | `radio.py` `RadioQueue` |
| Fuel and virtual energy per lap, laps left, margin to the flag, target per lap | `tracker.py` `fuel_status` / `energy_status` |
| Corner-by-corner coaching against your best lap (brake point, apex speed, throttle) | `coach.py` |
| "Turn 6 keeps costing you", repeated over several laps | `Coach.repeat_offender` |
| Flags, SC/VSC/FCY, green, white, chequered, blue flag, faster class behind | `calls.py` `_flags`, `_traffic` |
| Box box / limiter / pit exit / missed box | `calls.py` `_pit_lane`, `_mid_lap` |
| Damage, punctures, track limits, penalties | `calls.py` |
| Strategist: stops, window, rejoin, undercut/overcut, cover, cheap SC stop, pit fill | `strategy.py` + `calls.py` `_strategy` |
| Driver commands: box this lap, stay out, quiet, more info, coaching on/off | `brain.py` `local` |
| Open questions and strategy ("should we go long?") | `brain.py` → Claude, with a telemetry summary |
| Team-radio sound | `voice/fx.py` |

## 3. Telemetry: what each sim gives us

**Le Mans Ultimate.** The game publishes its own shared memory (`LMU_Data`), described by headers that ship
with the game in `Support/SharedMemoryInterface/`. The layout is the rFactor 2 internals plus LMU additions:
virtual energy, battery state of charge, gaps to the car ahead and behind, TC/ABS/motor-map settings, track
limit points, and vehicle class. Struct sizes in `sims/lmu.py` match the long-standing rF2 layout
(TelemInfo 1888 bytes, VehicleScoring 584, ScoringInfo 548).
([LMU v1.2 changelog](https://www.bsimracing.com/le-mans-ultimate-update-v1-2-full-changelog/),
[community notes on LMU_Data](https://github.com/jwh3times/RaceEngineerOverlays/issues/22))

**F1 25.** This is UDP telemetry, packet format 2025, default port 20777. We use the Session, Lap Data, Event,
Participants, Car Telemetry, Car Status and Car Damage packets. F1 gives the pit window (ideal and latest lap)
and a rain forecast, so the engineer uses both.
([EA F1 25 UDP spec](https://forums.ea.com/blog/f1-games-game-info-hub-en/f1%C2%AE-25-udp-specification/12187347),
[F1Game.UDP parser](https://github.com/Addzyyy/open-f1-parser), [F1Laps setup guide](https://www.f1laps.com/faqs/f1-25-udp-telemetry-settings/))

**iRacing.** The iRacing SDK memory map, read through pyirsdk. Tyre temperatures and wear are only
updated in the pit box, so live tyre calls are limited. ([pyirsdk](https://pypi.org/project/pyirsdk/))

## 4. Voice stack

- **Speech recognition:** faster-whisper running locally (`small.en` on an RTX GPU transcribes in a few hundred
  milliseconds), with a racing-vocabulary prompt. Push-to-talk works on a keyboard key or any wheel button.
  ([faster-whisper comparison](https://dev.to/jovan_chan_9500711396d4e6/faster-whisper-vs-whispercpp-vs-whisperx-2026-o29))
- **Speech:** Microsoft neural voices through edge-tts (natural, online, about 1–3 s to synthesise, so calls are
  prefetched while they wait for a straight). Windows SAPI is the offline fallback. Kokoro and Piper were
  considered, but Kokoro's runtime has no build for Python 3.15 yet, and Piper's repository was archived in
  October 2025. ([local voice stack notes](https://d-central.tech/local-voice-ai-models/))
- **Thinking:** most driver questions are answered locally from telemetry, instantly. Only open-ended or
  strategic questions go to Claude, at low effort to keep it fast.

## 5. Prior art

[Crew Chief](https://github.com/Sparten/CrewChiefV4) is the established free spotter and engineer app, with
scripted voice lines and voice commands that start with "Chief". This project differs in three ways: corner-level
coaching from your own best lap, an LLM for open questions, and synthesized speech rather than recorded clips.

## 6. Known limits / next steps

- The LMU and F1 adapters are written against the published layouts but haven't been tested in a live session
  yet. Run `--diagnose` in game first.
- Corners are numbered automatically, which may not match official turn numbers. Corner names per track would fix
  this (`Coach(corner_names=...)`).
- Spotter calls (car alongside left/right) are not implemented. Crew Chief's spotter can run alongside.
- Strategy (`strategy.py`) covers stops, the window, rejoin, undercut/overcut, safety-car stops and pit fill. It
  doesn't yet compare tyre compounds, or weigh a two-stop sprint against a one-stop on degradation.
  Opponents' strategies are only inferred from when they pit.
