"""Draw the app icon (a radio headset badge) and save assets/engineer.ico. No image libraries needed."""
import struct
import zlib
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "assets" / "engineer.ico"


def draw(n: int) -> np.ndarray:
    y, x = np.mgrid[0:n, 0:n].astype(np.float32) + 0.5
    c = n / 2
    img = np.zeros((n, n, 4), np.float32)

    def paint(mask, rgb, a=1.0):
        m = np.clip(mask, 0, 1)[..., None] * a
        img[..., :3] = img[..., :3] * (1 - m) + np.array(rgb, np.float32) / 255 * m
        img[..., 3:] = img[..., 3:] * (1 - m) + m

    aa = 1.2 * n / 256  # anti-alias width in pixels
    # rounded square background
    r, half = n * 0.22, n * 0.47
    dx, dy = np.maximum(abs(x - c) - (half - r), 0), np.maximum(abs(y - c) - (half - r), 0)
    paint((r - np.hypot(dx, dy)) / aa, (16, 19, 23))
    # headset band (top arc)
    d = np.hypot(x - c, y - c * 1.05)
    ring = (n * 0.055 - abs(d - n * 0.27)) / aa
    paint(ring * (y < c * 1.05), (230, 233, 239))
    # ear cups
    for sx in (-1, 1):
        ex, ey = c + sx * n * 0.27, c * 1.12
        cup = (n * 0.085 - np.maximum(abs(x - ex) - n * 0.0, 0) * 0 - np.hypot((x - ex) * 1.0, (y - ey) * 0.7)) / aa
        paint(cup, (230, 233, 239))
    # boom mic + live dot in the accent colour
    # boom: a curve from the bottom of the left ear cup round to the mic in front of the mouth
    ax, ay = c - n * 0.27, c * 1.12 + n * 0.06          # left cup bottom
    mx, my = c + n * 0.06, c * 1.40                     # mic position
    t = np.clip(((x - ax) * (mx - ax) + (y - ay) * (my - ay)) / ((mx - ax) ** 2 + (my - ay) ** 2), 0, 1)
    sag = np.sin(t * np.pi) * n * 0.07                  # bow the line downwards a little
    dist = np.hypot(x - (ax + t * (mx - ax)), y - (ay + t * (my - ay) + sag))
    paint((n * 0.028 - dist) / aa, (255, 90, 54))
    paint((n * 0.065 - np.hypot(x - mx, y - my)) / aa, (255, 90, 54))
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def png(rgba: np.ndarray) -> bytes:
    h, w, _ = rgba.shape
    raw = b"".join(b"\x00" + rgba[i].tobytes() for i in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def ico(sizes=(16, 24, 32, 48, 64, 128, 256)) -> bytes:
    images = [png(draw(s)) for s in sizes]
    head = struct.pack("<HHH", 0, 1, len(images))
    off = 6 + 16 * len(images)
    entries = b""
    for s, data in zip(sizes, images):
        entries += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(data), off)
        off += len(data)
    return head + entries + b"".join(images)


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_bytes(ico())
    (OUT.with_suffix(".png")).write_bytes(png(draw(256)))
    print("wrote", OUT)
