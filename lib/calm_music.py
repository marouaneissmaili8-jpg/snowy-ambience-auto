"""Very calm ambient pad music (100% original, numpy synthesis).

No busy melody, no hiss: just slow warm pad chords (extended maj7/9 voicings),
a quiet sub root and a few very soft sparse piano-like notes drowned in reverb.
Returns a seamlessly tileable 192 s loop (chords + wrapped reverb tails).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

SR = 48000
CHORD_SECONDS = 24.0          # slow harmonic movement
LOOPS = 2                     # unique material = 192 s
LOOP_SECONDS = CHORD_SECONDS * 4 * LOOPS
TAIL_SECONDS = 32.0
XFADE = 0.045                 # 45 ms tiling crossfade

# calm progressions (root midi, chord intervals)
MAJ9 = [0, 4, 7, 11, 14]
MIN9 = [0, 3, 7, 10, 14]
SIX9 = [0, 4, 7, 9, 14]
MAJ7 = [0, 4, 7, 11]
MIN7 = [0, 3, 7, 10]

PROGRESSIONS = [
    ("Cmaj9 Am9 Fmaj9 G6/9", [(48, MAJ9), (45, MIN9), (41, MAJ9), (43, SIX9)]),
    ("Fmaj9 Dm9 Bbmaj9 Gm9", [(41, MAJ9), (50, MIN9), (46, MAJ9), (43, MIN9)]),
    ("Gmaj9 Em9 Cmaj9 D6/9", [(43, MAJ9), (40, MIN9), (48, MAJ9), (50, SIX9)]),
    ("Am9 Fmaj7 Cmaj7 G6/9", [(45, MIN9), (41, MAJ7), (48, MAJ7), (43, SIX9)]),
    ("Bbmaj9 Gm9 Ebmaj9 F6/9", [(46, MAJ9), (43, MIN9), (39, MAJ9), (41, SIX9)]),
    ("Dmaj9 Bm9 Gmaj9 A6/9", [(50, MAJ9), (47, MIN9), (43, MAJ9), (45, SIX9)]),
    ("Ebmaj9 Cm9 Abmaj9 Bb6/9", [(51, MAJ9), (48, MIN9), (44, MAJ9), (46, SIX9)]),
    ("Am9 Dm9 Fmaj9 G6/9", [(45, MIN9), (50, MIN9), (41, MAJ9), (43, SIX9)]),
    ("Cmaj7 Asus Fmaj9 Dm9", [(48, MAJ7), (45, MIN7), (41, MAJ9), (50, MIN9)]),
    ("Gm9 Ebmaj9 Bbmaj9 F6/9", [(43, MIN9), (39, MAJ9), (46, MAJ9), (41, SIX9)]),
    ("Dm9 Bbmaj7 Fmaj7 C6/9", [(50, MIN9), (46, MAJ7), (41, MAJ7), (48, SIX9)]),
]


def hz(midi: float) -> float:
    return 440.0 * 2.0 ** ((midi - 69) / 12.0)


def _env(t: np.ndarray, attack: float, release: float, total: float) -> np.ndarray:
    a = np.clip(t / max(attack, 1e-6), 0.0, 1.0)
    a = 0.5 - 0.5 * np.cos(np.pi * a)
    tail = np.clip((t - max(total - release, 0.0)) / max(release, 1e-6), 0.0, 1.0)
    return (a * np.exp(-2.4 * tail)).astype(np.float32)


def _make_ir(seconds: float = 3.5, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    env = np.exp(-t * (5.0 / seconds)).astype(np.float32)
    env[: int(0.03 * SR)] = 0.0
    ir = np.stack([rng.standard_normal(n), rng.standard_normal(n)], axis=1).astype(np.float32) * env[:, None]
    sos = butter(2, 3200, btype="low", fs=SR, output="sos")
    for ch in range(2):
        ir[:, ch] = sosfilt(sos, ir[:, ch])
    ir /= np.sqrt((ir ** 2).sum(axis=0, keepdims=True))
    return ir


def _reverb(x: np.ndarray, ir: np.ndarray, wet: float = 0.38) -> np.ndarray:
    out = np.empty_like(x)
    for ch in range(2):
        w = fftconvolve(x[:, ch], ir[:, ch], mode="full")[: len(x)]
        out[:, ch] = x[:, ch] * (1.0 - wet) + w.astype(np.float32) * wet
    return out


def synth(duration: float, rng: np.random.Generator, prog: list) -> np.ndarray:
    n = int(duration * SR)
    out = np.zeros((n, 2), dtype=np.float32)
    t_pos = 0.0
    i = 0
    soft_notes_at = []
    while t_pos < duration:
        midi_root, offsets = prog[i % len(prog)]
        root = hz(midi_root)

        # --- gentle sub root (warm, barely there)
        f0 = root * 0.5
        lo, hi = int(t_pos * SR), min(n, int((t_pos + CHORD_SECONDS * 1.6) * SR))
        if hi > lo:
            tt = np.arange(lo, hi, dtype=np.float32) / SR - np.float32(t_pos)
            env = _env(tt, 7.0, 10.0, CHORD_SECONDS * 1.6) * 0.055
            sig = np.sin(2 * np.pi * f0 * tt).astype(np.float32)
            out[lo:hi, 0] += sig * env
            out[lo:hi, 1] += sig * env

        # --- warm pad chord: very slow attack/release, no highs
        for k, semi in enumerate(offsets):
            f = root * 2.0 * 2.0 ** (semi / 12.0)
            dur = CHORD_SECONDS * 1.9
            lo, hi = int(t_pos * SR), min(n, int((t_pos + dur) * SR))
            if hi <= lo:
                continue
            tt = np.arange(lo, hi, dtype=np.float32) / SR - np.float32(t_pos)
            env = _env(tt, 8.0, 12.0, dur)
            amp = 0.052 / (1.0 + 0.28 * k)
            det = float(rng.normal(0, 0.0006))
            ph = float(rng.uniform(0, 6.283))
            for ch, sign in ((0, 1.0), (1, -1.0)):
                ff = f * (1.0 + sign * det)
                sig = (np.sin(2 * np.pi * ff * tt + ph)
                       + 0.16 * np.sin(2 * np.pi * 2 * ff * tt + ph * 1.3)).astype(np.float32)
                out[lo:hi, ch] += sig * env * np.float32(amp)

        # --- schedule 1-2 very soft sparse piano notes per chord
        for _ in range(int(rng.integers(1, 3))):
            soft_notes_at.append((t_pos + float(rng.uniform(1.5, CHORD_SECONDS - 3.0)), midi_root, offsets))
        t_pos += CHORD_SECONDS
        i += 1

    # --- soft distant notes (like a music box far in another room)
    for start, midi_root, offsets in soft_notes_at:
        if start >= duration - 5:
            continue
        semi = int(rng.choice(offsets)) + 12
        f = hz(midi_root + semi)
        dur = float(rng.uniform(5.0, 8.0))
        lo, hi = int(start * SR), min(n, int((start + dur) * SR))
        if hi <= lo:
            continue
        tt = np.arange(lo, hi, dtype=np.float32) / SR - np.float32(start)
        env = _env(tt, 0.06, dur * 0.8, dur)
        amp = float(rng.uniform(0.055, 0.085))
        pan = float(rng.uniform(0.25, 0.75))
        for ch, g in ((0, np.sqrt(1 - pan)), (1, np.sqrt(pan))):
            sig = (np.sin(2 * np.pi * f * tt)
                   + 0.22 * np.sin(2 * np.pi * 2 * f * tt + 0.4)
                   + 0.06 * np.sin(2 * np.pi * 3 * f * tt + 0.9)).astype(np.float32)
            out[lo:hi, ch] += sig * env * np.float32(amp * g)

    # gentle low-pass on the whole dry mix: 4200 Hz (very soft, never harsh)
    sos = butter(2, 4200, btype="low", fs=SR, output="sos")
    for ch in range(2):
        out[:, ch] = sosfilt(sos, out[:, ch]).astype(np.float32)
    return out


def render_loop(variant_index: int = 0, seed: int = 1) -> np.ndarray:
    """192 s seamless loop of very calm pad music, normalised quiet."""
    idx = variant_index % len(PROGRESSIONS)
    _, prog = PROGRESSIONS[idx]
    rng = np.random.default_rng(seed)
    total = LOOP_SECONDS + TAIL_SECONDS
    dry = synth(total, rng, prog)
    wet = _reverb(dry, _make_ir(seed=seed + 17))
    del dry
    wrap = int(TAIL_SECONDS * SR)
    loop = wet[: int(LOOP_SECONDS * SR)].copy()
    loop[:wrap] += wet[int(LOOP_SECONDS * SR):]      # tails bleed into the start
    # gentle tanh headroom + RMS target: quiet bed (~ -31 dBFS)
    loop -= loop.mean(axis=0, keepdims=True)
    rms = float(np.sqrt(np.mean(loop ** 2))) or 1.0
    loop *= (10 ** (-31.0 / 20.0)) / rms
    peak = float(np.max(np.abs(loop)))
    if peak > 0.35:
        loop *= 0.35 / peak
    return loop.astype(np.float32)


if __name__ == "__main__":
    import time
    t = time.time()
    loop = render_loop(0, 111)
    print(f"calm loop: shape={loop.shape} rms={20*np.log10(np.sqrt(np.mean(loop**2))):.1f}dB peak={20*np.log10(np.max(np.abs(loop))):.1f}dB in {time.time()-t:.1f}s")
