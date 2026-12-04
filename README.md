# AI Race Engineer

A voice race engineer for **Le Mans Ultimate**, **F1 25** and **iRacing**. It reads live telemetry and talks to you
over a team-radio voice every lap: lap times, gaps and trends, fuel and virtual energy, tyres, flags, box calls, and
corner-by-corner coaching against your best lap. Hold push-to-talk to ask it anything.

See [docs/RESEARCH.md](docs/RESEARCH.md) for what real race engineers do and how each behaviour is implemented.

## Strategy

In races it runs a live strategy model and calls it on the radio:

- **The plan:** how many stops, and the pit window (earliest lap that still reaches the flag, latest lap fuel,
  energy or tyres allow).
- **Rejoin prediction:** "Box now and you rejoin P6, 1.2 behind Okafor", or "you'd come out in traffic, stay out".
- **Undercut / overcut:** it estimates tyre degradation from your lap times. If fresh tyres beat the gap ahead,
  it calls "Undercut's on, box this lap". It warns you about the undercut threat from behind, covers a rival
  who pits behind you, and tells you to push when the car ahead pits.
- **Safety car / FCY stops:** "Take the stop under the safety car" when the caution falls in the window.
- **Pit menu:** the energy or fuel to set for the stop, and the last-stint briefing.
- **Pit loss:** starts from a default for each sim, then switches to what your own stops actually cost.

Ask "what's the plan?", "where would I come out?" or "when do we box?". Set `auto_strategy = false` if you'd
rather make the calls yourself.

## Spotter and corner names

**Spotter:** "Car left", "Car right", "Two cars left", "Three wide, you're in the middle", "Still there", "Clear left",
"Clear all round", "Car close behind". It cuts in over the engineer the moment a car is alongside, and the engineer
holds anything non-urgent until you're clear (important calls it was cut off from are repeated). Turn off the in-game
spotter when using it. Sources: LMU and F1 25 from every car's world position, iRacing from its own `CarLeftRight`.
Toggle with the Spotter checkbox in the app or `spotter = false`.

To confirm left/right in LMU, park next to an AI car and run `python -m engineer --sim lmu --diagnose`: it lists nearby
cars as "3 m behind, 2.1 m to your LEFT".

**Corner names:** coaching says "lost two tenths into Ascari" instead of "turn 6". Names come from
[tracks.toml](tracks.toml) (Monza, Le Mans, Spa, Imola, Bahrain, Fuji, Lusail, COTA, Interlagos, Silverstone, Sebring).
Detected corners are matched to the list in lap order, so positions there only need to be rough. Each session log has a
`corner map` line with the positions the engineer found, to correct entries or add tracks.

## Voice

```powershell
python -m engineer --audition                         # hear the shortlist of voices
python -m engineer --audition en-GB-ThomasNeural --rate +15% --pitch -3Hz --fx 1.4
python -m engineer --audition --save voice-samples    # write WAVs instead of playing
```

Put your favourite in `config.toml` (`edge_voice`, `edge_rate`, `edge_pitch`, `radio_fx_intensity`).

**ElevenLabs (most realistic, paid).** Set your key, then compare its voices against Ryan:

```powershell
setx ELEVENLABS_API_KEY "..."          # then open a new terminal
python -m engineer --eleven-voices british            # voices on your account
python -m engineer --audition eleven:George eleven:Daniel en-GB-RyanNeural
```

Then set `tts = "elevenlabs"` and `eleven_voice = "<name or voice_id>"` in `config.toml`. It uses the
`eleven_flash_v2_5` model by default (low latency, cheapest). Every rendered line is cached in `cache/elevenlabs/`,
so repeated calls cost nothing after the first time. If the key is rejected or you run out of credits, it stops
trying for 10 minutes and the Microsoft voice takes over, so the radio never goes silent. Long
calls are split into sentences, so the first one starts in under a second while the rest are synthesised. If the
online voice service stalls, it retries and then falls back to the offline Windows voice.

## Setup

Windows 10/11, Python 3.12 or newer (developed on 3.15). An NVIDIA GPU makes speech recognition near-instant;
without one Whisper runs on the CPU.

```powershell
git clone https://github.com/julianmackrel/ai-race-engineer.git
cd ai-race-engineer
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install --no-deps faster-whisper
powershell -ExecutionPolicy Bypass -File tools\install_shortcut.ps1   # optional: Desktop + Start menu shortcut
```

`faster-whisper` is installed without dependencies because its PyAV dependency has no wheel for newer Pythons and
isn't needed (audio is passed in memory). The first time you use push-to-talk, the Whisper model (~480 MB) downloads.

Copy `config.example.toml` to `config.toml` and edit it (voice, push-to-talk button, personality). `config.toml` is
git-ignored, so your settings and voice IDs stay local.

For open-ended questions ("should we pit for softs?"), set an Anthropic API key:

```powershell
setx ANTHROPIC_API_KEY "sk-ant-..."
```

Without a key, everything works except free-form questions.

### In-game settings

| Sim | Setting |
|---|---|
| Le Mans Ultimate | Settings > Gameplay > **Enable Plugins: ON** (publishes the `LMU_Data` shared memory) |
| F1 25 | Settings > Telemetry: **UDP ON**, IP 127.0.0.1, port 20777, **UDP Format 2025**, send rate 20 Hz+ |
| iRacing | Nothing to set. The SDK is always on. |

## Run

**Desktop app:** double-click **Race Engineer** on your Desktop or in the Start menu. Pick the sim, press Start.
The window shows connection status, live lap/position/gaps/energy/tyres/strategy tiles, the radio conversation,
and a box to type to the engineer. Radio level, coaching and strategy calls can be changed while driving.
To recreate the shortcuts: `powershell -ExecutionPolicy Bypass -File tools\install_shortcut.ps1`.

Push-to-talk plays a radio chirp when you key the mic and a squelch click when you let go
(`ptt_sounds = false` to turn off). If telemetry goes quiet for 10 s, it tells you you're probably not on track.

**Console:**

```powershell
python -m engineer                    # auto-detects the running sim
python -m engineer --sim lmu --hud    # force a sim, print a telemetry line each second
python -m engineer --sim mock         # demo without a game
python -m engineer --diagnose         # check the connection while in game
python -m engineer --list-buttons     # find your wheel's button number for push-to-talk
python -m engineer --say "Radio check"   # test the radio voice
```

Push-to-talk defaults to **Caps Lock**. To use a wheel button, set `ptt_type = "joystick"`, `ptt_device` and
`ptt_button` in `config.toml`. You can also type into the console.

Things you can say: *"box this lap"*, *"stay out"*, *"how's the fuel?"*, *"gap behind?"*, *"tyres?"*,
*"where am I losing time?"*, *"how many laps left?"*, *"radio silence"*, *"more info"*, *"no coaching"*, plus any
open question for Claude.

The first time push-to-talk is used, Whisper downloads its speech model (`small.en`, about 480 MB).

## Tests

```powershell
python -m pytest -q tests
python tests/simulate.py            # print a full simulated race's radio transcript
python tests/simulate.py --session practice --laps 8
```

## Layout

```
engineer/
  model.py      sim-agnostic Snapshot
  sims/         lmu.py (shared memory), f1_25.py (UDP), iracing.py (pyirsdk), mock.py
  tracker.py    lap history, fuel/energy maths, gap trends, distance traces
  coach.py      corner detection and per-corner comparison against the best lap
  calls.py      the engineer's rules: what to say and when
  radio.py      priority queue, waits for straights, drops stale calls
  brain.py      answers the driver: instant local intents, Claude for the rest
  voice/        tts.py (edge / SAPI + speaker), stt.py (Whisper + push-to-talk), fx.py (radio filter)
```
