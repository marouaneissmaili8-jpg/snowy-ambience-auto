#!/usr/bin/env python3
"""
make_music.py — procedural "study focus" ambient generator (no model, no samples).

Everything is synthesised with numpy/scipy, so the output is 100% original and
free of third-party rights. No Suno, no subscription, no internet.

How it stays fast: only ~3 min of *unique* music is rendered, as a loop whose
length is an exact multiple of the chord progression. It is then tiled (with a
20 ms crossfade to hide the join) up to the requested duration and piped
straight into ffmpeg, so a 40 min track renders in well under a minute and
memory stays under ~100 MB.

    python3 make_music.py --duration 40m  --out 01/track.mp3 --seed 11
    python3 make_music.py --duration 90s  --out demo.mp3
    python3 make_music.py --duration 40m  --out t.mp3 --no-loudnorm
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

SR = 48000
CHORD_SECONDS = 16.0
# Am9 - Fmaj7 - Cmaj7 - G6/9 : warm, non-resolving, never tiring
CHORDS = [
    ("A", 110.00, [0, 3, 7, 10, 14]),
    ("F", 87.31, [0, 4, 7, 11, 14]),
    ("C", 130.81, [0, 4, 7, 11, 14]),
    ("G", 98.00, [0, 4, 7, 9, 14]),
]
CYCLE = CHORD_SECONDS * len(CHORDS)          # 64 s
LOOPS = 3                                    # unique material = 192 s
LOOP_SECONDS = CYCLE * LOOPS
TAIL_SECONDS = 30.0                          # pad/reverb tails wrapped onto the start
XFADE = 0.020                                # 20 ms, hides the tiling join
PENTA = [0, 3, 5, 7, 10]                     # A minor pentatonic


def hz(root: float, semitones: float) -> float:
    return root * 2.0 ** (semitones / 12.0)


def env_ar(t: np.ndarray, attack: float, release: float, total: float) -> np.ndarray:
    """Raised-cosine attack, exponential release, flat in between."""
    a = np.clip(t / max(attack, 1e-6), 0.0, 1.0)
    a = 0.5 - 0.5 * np.cos(np.pi * a)
    tail = np.clip((t - max(total - release, 0.0)) / max(release, 1e-6), 0.0, 1.0)
    return (a * np.exp(-3.0 * tail)).astype(np.float32)


def build_events(duration: float, rng: np.random.Generator) -> list[dict]:
    """Schedule every voice. Register is chosen so the mix reads on laptop
    speakers: bass 45-65 Hz, pad 175-370 Hz, bells 440-1800 Hz."""
    events: list[dict] = []
    t, i = 0.0, 0
    while t < duration:
        _, root, offsets = CHORDS[i % len(CHORDS)]
        # --- sub bass: one octave below the root, short and quiet
        events.append({
            "start": t, "dur": CHORD_SECONDS * 1.25, "f": root * 0.5,
            "amp": 0.105, "attack": 3.0, "release": 7.0,
            "partials": [(1.0, 1.0), (2.0, 0.10)],
            "pan": 0.5, "detune": 0.0,
        })
        # --- pad: root x2, five voices, long overlap into the next chord
        for k, semi in enumerate(offsets):
            events.append({
                "start": t, "dur": CHORD_SECONDS * 1.8,
                "f": hz(root * 2.0, semi),
                "amp": 0.085 / (1.0 + 0.22 * k),
                "attack": 4.5, "release": 9.0,
                "partials": [(1.0, 1.0), (2.0, 0.26), (3.0, 0.12)],
                "pan": rng.uniform(0.25, 0.75), "detune": rng.normal(0, 0.0008),
            })
        # --- bell / music-box melody, root x4, pentatonic
        for _ in range(int(rng.integers(2, 4))):
            start = t + rng.uniform(0.5, CHORD_SECONDS - 2.0)
            semi = int(rng.choice(PENTA)) + int(rng.choice([0, 12, 12, 24]))
            events.append({
                "start": start, "dur": rng.uniform(3.5, 8.0),
                "f": hz(root * 4.0, semi),
                "amp": rng.uniform(0.16, 0.26),
                "attack": 0.015, "release": rng.uniform(2.5, 6.0),
                "partials": [(1.0, 1.0), (2.0, 0.34), (3.0, 0.14), (5.0, 0.05)],
                "pan": rng.uniform(0.2, 0.8), "detune": 0.0,
            })
        t += CHORD_SECONDS
        i += 1
    return events


def synth(duration: float, rng: np.random.Generator) -> np.ndarray:
    n = int(duration * SR)
    events = build_events(duration, rng)
    out = np.zeros((n, 2), dtype=np.float32)

    for ev in events:
        lo = int(ev["start"] * SR)
        hi = min(n, int((ev["start"] + ev["dur"]) * SR))
        if hi <= lo:
            continue
        t = np.arange(lo, hi, dtype=np.float32) / SR - np.float32(ev["start"])
        env = env_ar(t, ev["attack"], ev["release"], ev["dur"])
        # stack partials as a 2-D array so numpy does one sin() per partial
        mults = np.array([p[0] for p in ev["partials"]], dtype=np.float32)
        weights = np.array([p[1] for p in ev["partials"]], dtype=np.float32)
        for ch, sign in ((0, 1.0), (1, -1.0)):
            f = ev["f"] * (1.0 + sign * ev["detune"]) * mults
            f = f[f < SR / 2]
            if not len(f):
                continue
            w = weights[:len(f), None]
            phase = rng.uniform(0, 2 * np.pi, len(f)).astype(np.float32)[:, None]
            sig = np.sin(2 * np.pi * f[:, None] * t[None, :] + phase)
            out[lo:hi, ch] += (sig * w).sum(axis=0) * env * np.float32(ev["amp"])
        del mults, weights, env, t

    # --- air / rain texture: band-limited noise with a slow swell
    noise = rng.standard_normal(n).astype(np.float32)
    sos = butter(2, [700, 9000], btype="bandpass", fs=SR, output="sos")
    air = sosfilt(sos, noise).astype(np.float32)
    breathe = (0.55 + 0.45 * np.sin(2 * np.pi * 0.013 * np.arange(n) / SR)).astype(np.float32)
    out[:, 0] += air * breathe * 0.030
    out[:, 1] += np.roll(air, 911) * breathe * 0.030
    return out


def make_ir(seconds: float = 2.8, seed: int = 3) -> np.ndarray:
    """Stereo impulse response: dense decaying noise, low-passed, short
    pre-delay. Cheap to build once and convolve with."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    env = np.exp(-t * (6.5 / seconds)).astype(np.float32)
    env[: int(0.018 * SR)] = 0.0                       # pre-delay
    ir = np.stack([rng.standard_normal(n), rng.standard_normal(n)], axis=1)
    ir = ir.astype(np.float32) * env[:, None]
    sos = butter(2, 5200, btype="low", fs=SR, output="sos")
    for ch in range(2):
        ir[:, ch] = sosfilt(sos, ir[:, ch])
    ir /= np.sqrt((ir ** 2).sum(axis=0, keepdims=True))   # unit energy
    return ir


def reverb(x: np.ndarray, ir: np.ndarray, wet: float = 0.30) -> np.ndarray:
    out = np.empty_like(x)
    for ch in range(2):
        wet_ch = fftconvolve(x[:, ch], ir[:, ch], mode="full")[: len(x)]
        out[:, ch] = x[:, ch] * (1.0 - wet) + wet_ch.astype(np.float32) * wet
    return out


def render_loop(seed: int) -> np.ndarray:
    """Render LOOP_SECONDS of unique, seamlessly tileable music."""
    rng = np.random.default_rng(seed)
    total = LOOP_SECONDS + TAIL_SECONDS
    dry = synth(total, rng)
    wet = reverb(dry, make_ir(seed=seed))
    del dry
    wrap = int(TAIL_SECONDS * SR)
    loop = wet[: int(LOOP_SECONDS * SR)].copy()
    loop[:wrap] += wet[int(LOOP_SECONDS * SR):]        # tails bleed into the start
    peak = float(np.max(np.abs(loop))) or 1.0
    return (loop * (0.9 / peak)).astype(np.float32)


def tile(loop: np.ndarray, total_samples: int, fade_in: float, fade_out: float):
    """Yield successive PCM chunks of the looped track (never holds it all)."""
    xf = int(XFADE * SR)
    body = loop[:-xf] if xf else loop
    f = np.linspace(0.0, 1.0, xf, dtype=np.float32)[:, None]
    cross = loop[-xf:] * np.cos(0.5 * np.pi * f) + loop[:xf] * np.sin(0.5 * np.pi * f)

    fi = int(fade_in * SR)
    fo = int(fade_out * SR)
    pos = 0
    first = True
    while pos < total_samples:
        chunk = body
        if first and fi:
            chunk = chunk.copy()
            ramp = np.linspace(0.0, 1.0, min(fi, len(chunk)), dtype=np.float32)[:, None]
            chunk[: len(ramp)] *= ramp
            first = False
        take = min(len(chunk), total_samples - pos)
        yield chunk[:take]
        pos += take
        if pos >= total_samples:
            break
        take = min(len(cross), total_samples - pos)
        yield cross[:take]
        pos += take

    # fade the very end: re-issue the last samples with a ramp
    if fo:
        yield ("FADE_OUT", fo)


def write_mp3(loop: np.ndarray, seconds: float, dest: Path, bitrate: str) -> None:
    total = int(seconds * SR)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-f", "s16le", "-ar", str(SR), "-ac", "2", "-i", "pipe:0",
           "-c:a", "libmp3lame", "-b:a", bitrate, str(dest)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    fo = int(3.0 * SR)          # 3 s fade out at the very end
    buf = np.zeros((0, 2), dtype=np.float32)

    def push(arr: np.ndarray) -> None:
        pcm = (np.clip(arr, -1.0, 1.0) * 32767).astype("<i2")
        proc.stdin.write(pcm.tobytes())

    for part in tile(loop, total, fade_in=0.8, fade_out=3.0):
        if isinstance(part, tuple):        # end of stream: fade and flush
            n = min(fo, len(buf))
            ramp = np.linspace(1.0, 0.0, n, dtype=np.float32)[:, None] ** 1.6
            buf[len(buf) - n:] *= ramp
            if len(buf):
                push(buf)
            break
        buf = np.concatenate([buf, part]) if len(buf) else part
        if len(buf) > fo:                  # always keep the last fo samples back
            push(buf[:-fo])
            buf = buf[-fo:].copy()
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit("ffmpeg failed while writing mp3")


def loudnorm(src: Path, dest: Path, target_i: float = -14.0,
             target_tp: float = -1.0) -> None:
    """Two-pass linear loudnorm -> predictable, non-pumping level."""
    probe = ["ffmpeg", "-hide_banner", "-nostats", "-i", str(src), "-af",
             f"loudnorm=I={target_i}:TP={target_tp}:print_format=json",
             "-f", "null", "-"]
    res = subprocess.run(probe, capture_output=True, text=True)
    blob = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", res.stderr, re.S)
    if not blob:
        print("  loudnorm: mesure impossible, niveau laisse tel quel", flush=True)
        src.replace(dest)
        return
    m = json.loads(blob.group(0))
    af = (f"loudnorm=I={target_i}:TP={target_tp}:LRA=11"
          f":measured_I={m['input_i']}:measured_TP={m['input_tp']}"
          f":measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}"
          f":offset={m['target_offset']}:linear=true")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
           "-af", af, "-c:a", "libmp3lame", "-b:a", "192k", str(dest)]
    subprocess.run(cmd, check=True)
    print(f"  loudness: {m['input_i']} -> {target_i:.0f} LUFS", flush=True)
    src.unlink(missing_ok=True)


def parse_duration(text: str) -> float:
    text = text.strip().lower()
    if text[-1].isalpha():
        value, mult = float(text[:-1]), {"s": 1, "m": 60, "h": 3600}[text[-1]]
        return value * mult
    return float(text)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", default="40m")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--bitrate", default="192k")
    ap.add_argument("--no-loudnorm", action="store_true")
    args = ap.parse_args()

    seconds = parse_duration(args.duration)
    dest = Path(args.out)
    started = time.time()
    print(f"seeding {args.seed}: {LOOP_SECONDS:.0f}s unique -> {seconds / 60:.1f} min",
          flush=True)
    loop = render_loop(args.seed)
    print(f"  music rendered ({time.time() - started:.0f}s), writing ...", flush=True)

    tmp = dest.with_name(dest.stem + ".tmp.mp3")
    write_mp3(loop, seconds, tmp, args.bitrate)
    del loop
    if args.no_loudnorm:
        tmp.replace(dest)
    else:
        loudnorm(tmp, dest)
    size = dest.stat().st_size / 1e6
    print(f"  {dest}  {size:.1f} MB  ({time.time() - started:.0f}s total)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
