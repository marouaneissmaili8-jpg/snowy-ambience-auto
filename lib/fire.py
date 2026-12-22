"""Synthetic CALM fireplace crackle loop (100% original, no samples).

Soft, warm, relaxing fire — no harsh snaps. Low warm rumble + quiet warm hiss
+ sparse gentle crackles, all low-passed at ~3.8 kHz. Seamless circular loop.
Calibrated quiet (mean ~ -33 dBFS, peaks ~ -11 dBFS) so the final mix stays
soft and calm while still audible.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

SR = 48000
LOWPASS_HZ = 3800.0


def _band_noise(rng: np.random.Generator, n: int, lo: float, hi: float) -> np.ndarray:
    w = rng.standard_normal(n).astype(np.float32)
    sos = butter(2, [lo, hi], btype="bandpass", fs=SR, output="sos")
    return sosfilt(sos, w).astype(np.float32)


def _add_circular(buf: np.ndarray, start: int, click: np.ndarray, pan: float) -> None:
    n = len(buf)
    m = len(click)
    idx = (start + np.arange(m)) % n
    l = np.sqrt(0.5 * (1.0 - pan))
    r = np.sqrt(0.5 * (1.0 + pan))
    buf[idx, 0] += click * l
    buf[idx, 1] += click * r


def render_fire_loop(seconds: float = 180.0, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n, dtype=np.float32) / SR
    buf = np.zeros((n, 2), dtype=np.float32)

    # 1) warm low rumble (slow, cozy)
    for ch in range(2):
        rumble = _band_noise(rng, n, 30, 190)
        rumble /= (np.std(rumble) + 1e-9)
        lfo = 0.72 + 0.28 * np.sin(2 * np.pi * (0.05 + 0.03 * ch) * t + rng.uniform(0, 6.28))
        buf[:, ch] += rumble * lfo.astype(np.float32) * 0.0085

    # 2) soft warm hiss (very quiet, low band)
    for ch in range(2):
        hiss = _band_noise(rng, n, 350, 2200)
        hiss /= (np.std(hiss) + 1e-9)
        buf[:, ch] += hiss * 0.0040

    def burst(dur_s: float, lo: float, hi: float, decay: float) -> np.ndarray:
        m = max(8, int(dur_s * SR))
        tt = np.arange(m, dtype=np.float32) / SR
        w = rng.standard_normal(m).astype(np.float32)
        sos = butter(2, [lo, hi], btype="bandpass", fs=SR, output="sos")
        w = sosfilt(sos, w).astype(np.float32)
        # smooth 1.5 ms attack to avoid clicky harshness, then exponential decay
        att = np.minimum(tt / 0.0015, 1.0)
        env = (att * np.exp(-tt / decay)).astype(np.float32)
        return w * env

    # 3) gentle crackles: sparse, quiet, warm band
    n_small = int(seconds * 3.2 * rng.uniform(0.85, 1.15))
    for _ in range(n_small):
        amp = float(np.exp(rng.normal(-5.6, 0.5)))
        amp = min(amp, 0.13)
        f0 = rng.uniform(450, 2200)
        click = burst(rng.uniform(0.004, 0.014), f0 * 0.55, min(f0 * 1.6, 3600), rng.uniform(0.002, 0.007))
        click *= amp / (np.max(np.abs(click)) + 1e-9)
        _add_circular(buf, int(rng.integers(0, n)), click.astype(np.float32), rng.uniform(-0.6, 0.6))

    # 4) soft pops: rare, rounded
    n_med = int(seconds * 0.45 * rng.uniform(0.8, 1.2))
    for _ in range(n_med):
        amp = float(np.exp(rng.normal(-3.5, 0.4)))
        amp = min(amp, 0.20)
        f0 = rng.uniform(180, 850)
        click = burst(rng.uniform(0.012, 0.03), f0 * 0.5, min(f0 * 2.0, 2200), rng.uniform(0.006, 0.018))
        click *= amp / (np.max(np.abs(click)) + 1e-9)
        _add_circular(buf, int(rng.integers(0, n)), click.astype(np.float32), rng.uniform(-0.6, 0.6))

    # 5) very rare soft big pop with a gentle low thump
    n_big = max(0, int(seconds / 60 * rng.uniform(0.6, 1.2)))
    for _ in range(n_big):
        start = int(rng.integers(0, n))
        amp = rng.uniform(0.14, 0.22)
        m = int(0.12 * SR)
        tt = np.arange(m, dtype=np.float32) / SR
        click = burst(0.12, 90, 1100, rng.uniform(0.015, 0.035))
        thump = np.sin(2 * np.pi * rng.uniform(55, 90) * tt).astype(np.float32) * np.exp(-tt / 0.045)
        click = click / (np.max(np.abs(click)) + 1e-9) + 0.35 * thump
        click *= amp / (np.max(np.abs(click)) + 1e-9)
        _add_circular(buf, start, click.astype(np.float32), rng.uniform(-0.3, 0.3))

    # low-pass everything: warm, never harsh
    sos = butter(2, LOWPASS_HZ, btype="low", fs=SR, output="sos")
    for ch in range(2):
        buf[:, ch] = sosfilt(sos, buf[:, ch]).astype(np.float32)

    # remove DC, RMS -> ~ -33 dBFS, soft ceiling ~ -11 dBFS
    buf -= buf.mean(axis=0, keepdims=True)
    rms = float(np.sqrt(np.mean(buf ** 2))) + 1e-9
    buf *= (10 ** (-33.0 / 20.0)) / rms
    peak = float(np.max(np.abs(buf)))
    limit = 0.28
    if peak > limit:
        knee = 0.16
        a = np.abs(buf)
        over = a > knee
        mapped = knee + (limit - knee) * np.tanh((a - knee) / (limit - knee))
        buf = np.where(over, np.sign(buf) * mapped, buf).astype(np.float32)
    return buf.astype(np.float32)


def write_aac(loop: np.ndarray, dest: str | Path, bitrate: str = "192k") -> None:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-f", "s16le", "-ar", str(SR), "-ac", "2", "-i", "pipe:0",
           "-c:a", "aac", "-b:a", bitrate, str(dest)]
    pcm = (np.clip(loop, -1.0, 1.0) * 32767).astype("<i2")
    subprocess.run(cmd, input=pcm.tobytes(), check=True)


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "fire_loop.m4a"
    secs = float(sys.argv[2]) if len(sys.argv) > 2 else 180.0
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    loop = render_fire_loop(secs, seed)
    write_aac(loop, out)
    print(f"{out}: {secs:.0f}s seed={seed} rms={20*np.log10(np.sqrt(np.mean(loop**2))+1e-9):.1f}dB peak={20*np.log10(np.max(np.abs(loop))+1e-9):.1f}dB")
