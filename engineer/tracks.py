"""Corner names: match the corners the coach detects to the names in tracks.toml."""
from __future__ import annotations

import tomllib
from pathlib import Path

DB = Path(__file__).resolve().parent.parent / "tracks.toml"
MAX_OFF = 0.05          # a detected corner more than 5 % of a lap from a named one isn't that corner
SKIP_DETECTED = 0.035   # cost of leaving a detected corner unnamed
SKIP_NAMED = 0.02       # cost of a named corner with no detected match (flat-out in this car)


def load(path: Path = DB) -> list[dict]:
    try:
        with open(path, "rb") as f:
            return tomllib.load(f).get("track", [])
    except (OSError, tomllib.TOMLDecodeError):
        return []


def find_track(name: str, length_m: float | None, tracks: list[dict] | None = None) -> dict | None:
    n = (name or "").lower()
    for t in tracks if tracks is not None else load():
        if any(m in n for m in t.get("match", [])):
            if length_m and t.get("length_m") and abs(length_m - t["length_m"]) / t["length_m"] > 0.05:
                continue            # same venue, different layout
            return t
    return None


def _dist(a: float, b: float) -> float:
    d = abs(a - b) % 1.0
    return min(d, 1.0 - d)


def match(detected: list[float], named: list[tuple[float, str]]) -> dict[int, str]:
    """Line up detected apex positions with named corners, keeping both in lap order.
    Returns {index into detected: name}. Dynamic programming over the two ordered lists."""
    named = sorted(named)
    n, m = len(detected), len(named)
    INF = float("inf")
    cost = [[INF] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            c = cost[i][j]
            if c == INF:
                continue
            if i < n and c + SKIP_DETECTED < cost[i + 1][j]:
                cost[i + 1][j], back[i + 1][j] = c + SKIP_DETECTED, (i, j, False)
            if j < m and c + SKIP_NAMED < cost[i][j + 1]:
                cost[i][j + 1], back[i][j + 1] = c + SKIP_NAMED, (i, j, False)
            if i < n and j < m:
                d = _dist(detected[i], named[j][0])
                if d <= MAX_OFF and c + d < cost[i + 1][j + 1]:
                    cost[i + 1][j + 1], back[i + 1][j + 1] = c + d, (i, j, True)
    out: dict[int, str] = {}
    i, j = n, m
    while back[i][j] is not None:
        pi, pj, matched = back[i][j]
        if matched:
            out[pi] = named[pj][1]
        i, j = pi, pj
    return out


def name_corners(detected: list[float], track: str, length_m: float | None) -> dict[int, str]:
    """Names for detected corners (by index). Unmatched corners are named after the previous
    named one ("the corner after Ascari") so we never invent an official-sounding turn number."""
    t = find_track(track, length_m)
    if not t:
        return {}
    named = [(float(c["at"]), str(c["name"])) for c in t.get("corners", [])]
    found = match(detected, named)
    out = dict(found)
    order = sorted(range(len(detected)), key=lambda k: detected[k])
    # corners before the first named one follow the last named corner of the lap
    last = found[max(found, key=lambda k: detected[k])] if found else None
    for k in order:
        if k in found:
            last = found[k]
        elif last:
            out[k] = f"the corner after {last.removeprefix('the ')}"
    return out
