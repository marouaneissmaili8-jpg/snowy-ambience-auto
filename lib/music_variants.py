"""Generates distinct soft-piano ambient tracks (chord progression + seed vary).

Uses lib/music_engine.py (procedural piano/pad/bell synth, 100% original) and
writes a full 3h AAC track, with a soft limiter (+6 dB, ceiling 0.92) so the
music sits loud and clean under the fire crackle.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from . import music_engine as mm

SR = mm.SR
TOTAL_SECONDS = 10800.0
GAIN_DB = 6.0


def hz(midi: float) -> float:
    return 440.0 * 2.0 ** ((midi - 69) / 12.0)


MAJ9 = [0, 4, 7, 11, 14]
MIN9 = [0, 3, 7, 10, 14]
SIX9 = [0, 4, 7, 9, 14]
MIN7 = [0, 3, 7, 10]

# 11 different progressions, warm register (root 75-150 Hz)
PROGRESSIONS = [
    ("Am9 Fmaj7 Cmaj7 G6/9", [(45, MIN9), (41, MAJ9), (48, MAJ9), (43, SIX9)]),
    ("Dm9 Bbmaj7 Fmaj7 C6/9", [(50, MIN9), (46, MAJ9), (41, MAJ9), (48, SIX9)]),
    ("Em9 Cmaj7 Gmaj7 D6/9", [(40, MIN9), (48, MAJ9), (43, MAJ9), (50, SIX9)]),
    ("Fmaj7 Am9 Dm9 Cmaj7", [(41, MAJ9), (45, MIN9), (50, MIN9), (48, MAJ9)]),
    ("G6/9 Em9 Am9 Dm9", [(43, SIX9), (40, MIN9), (45, MIN9), (50, MIN9)]),
    ("Cmaj7 G6/9 Am7 Fmaj9", [(48, MAJ9), (43, SIX9), (45, MIN7), (41, MAJ9)]),
    ("Bbmaj7 Gm9 Cm9 F6/9", [(46, MAJ9), (43, MIN9), (48, MIN9), (41, SIX9)]),
    ("Am7 Dm9 G6/9 Cmaj9", [(45, MIN7), (50, MIN9), (43, SIX9), (48, MAJ9)]),
    ("Dmaj7 Bm9 Gmaj7 A6/9", [(50, MAJ9), (47, MIN9), (43, MAJ9), (45, SIX9)]),
    ("Fm9 Abmaj7 Ebmaj7 Bb6/9", [(41, MIN9), (44, MAJ9), (39, MAJ9), (46, SIX9)]),
    ("Gmaj7 Em9 Am7 D6/9", [(43, MAJ9), (40, MIN9), (45, MIN7), (50, SIX9)]),
]


def soft_limit(x: np.ndarray, gain_db: float = GAIN_DB) -> np.ndarray:
    """Linear gain up to 0.65, then soft knee -> never above 0.92."""
    g = 10.0 ** (gain_db / 20.0)
    y = x.astype(np.float32) * np.float32(g)
    a = np.abs(y)
    knee = np.float32(0.65)
    ceil = np.float32(0.92)
    over = a > knee
    mapped = knee + (ceil - knee) * np.tanh((a - knee) / (ceil - knee))
    return (np.sign(y) * np.where(over, mapped, a)).astype(np.float32)


def write_aac(loop: np.ndarray, seconds: float, dest: str | Path) -> None:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-f", "s16le", "-ar", str(SR), "-ac", "2", "-i", "pipe:0",
           "-c:a", "aac", "-b:a", "192k", str(dest)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    fo = int(3.0 * SR)
    buf = np.zeros((0, 2), dtype=np.float32)

    def push(arr: np.ndarray) -> None:
        pcm = (np.clip(arr, -1.0, 1.0) * 32767).astype("<i2")
        proc.stdin.write(pcm.tobytes())

    for part in mm.tile(loop, int(seconds * SR), fade_in=0.8, fade_out=3.0):
        if isinstance(part, tuple):
            n = min(fo, len(buf))
            if n:
                ramp = np.linspace(1.0, 0.0, n, dtype=np.float32)[:, None] ** 1.6
                buf[len(buf) - n:] *= ramp
                push(buf)
            break
        buf = np.concatenate([buf, part]) if len(buf) else part
        if len(buf) > fo:
            push(buf[:-fo])
            buf = buf[-fo:].copy()
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed while writing {dest}")


def build_track(dest: str | Path, variant_index: int, seed: int,
                seconds: float = TOTAL_SECONDS, gain_db: float = GAIN_DB) -> dict:
    """Render one full piano track. variant_index selects the chord progression."""
    idx = variant_index % len(PROGRESSIONS)
    name, prog = PROGRESSIONS[idx]
    mm.CHORDS = [(name.split()[0], hz(m), off) for (m, off) in prog]
    loop = soft_limit(mm.render_loop(seed), gain_db)
    write_aac(loop, seconds, dest)
    return {"variant": idx, "name": name, "seed": seed, "path": str(dest)}


if __name__ == "__main__":
    import sys, time
    out = sys.argv[1] if len(sys.argv) > 1 else "music.m4a"
    v = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    s = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    secs = float(sys.argv[4]) if len(sys.argv) > 4 else TOTAL_SECONDS
    t = time.time()
    info = build_track(out, v, s, secs)
    print(f"{out}: {secs:.0f}s variant={info['variant']} [{info['name']}] seed={s} in {time.time()-t:.0f}s")
