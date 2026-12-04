"""Turn numbers into the way an engineer says them on the radio."""
from __future__ import annotations

_DIGITS = "zero one two three four five six seven eight nine".split()


def laptime(t: float | None) -> str:
    """92.345 -> '1 32 point 3'  (TTS reads it as 'one thirty-two point three')."""
    if t is None or t <= 0:
        return "no time"
    m, s = divmod(t, 60)
    tenths = int(round((s - int(s)) * 10))
    whole = int(s)
    if tenths == 10:
        whole, tenths = whole + 1, 0
    if whole == 60:
        m, whole = m + 1, 0
    if m >= 1 and whole == 0:
        return f"{int(m)} minute flat" if tenths == 0 else f"{int(m)} minute point {tenths}"
    if m >= 1:
        return f"{int(m)} {whole:02d} point {tenths}" if whole >= 10 else f"{int(m)} oh {whole} point {tenths}"
    return f"{whole} point {tenths}"


def gap(x: float | None) -> str:
    """Gaps as they're called: 'point eight', 'one point four', '12 seconds'."""
    if x is None:
        return "unknown"
    x = abs(x)
    if x < 0.95:
        d = max(1, int(round(x * 10)))
        return f"point {_DIGITS[d]}" if d < 10 else "one second"
    if x < 10:
        return f"{x:.1f}"
    return f"{x:.0f} seconds"


def delta(x: float) -> str:
    """Lap-time difference: 'two tenths', 'one point two seconds'."""
    from .coach import say_tenths
    return say_tenths(x)


def pct(x: float | None) -> str:
    return "unknown" if x is None else f"{x * 100:.0f} percent"


def litres(x: float) -> str:
    return f"{x:.1f} litres" if abs(x) < 10 else f"{x:.0f} litres"


def laps(x: float) -> str:
    if abs(x) < 0.95:
        return "less than a lap"
    v = round(x, 1)
    if abs(v - round(v)) < 0.05:
        n = int(round(v))
        return f"{n} lap" if n == 1 else f"{n} laps"
    return f"{v} laps"


def ordinal_pos(p: int | None) -> str:
    return "unknown" if not p else f"P{p}"


def sector_name(i: int) -> str:
    return ("sector one", "sector two", "sector three")[i]
