"""Builds the full 3h soundtrack: VERY CALM soft fire + quiet ambient pad.

Two gentle layers only:
  * fire crackle: soft warm low-passed crackles (lib/fire.py), never harsh
  * calm pad music: slow warm chords + a few very soft distant notes (lib/calm_music.py)
Mixed quiet and smooth (target ~ -19 dBFS mean, ~ -4 dBFS max, no clipping).

One-pass design: the tiled pad PCM is streamed straight into ffmpeg where it
is mixed with the looping fire bed and encoded to AAC once.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from . import calm_music, fire
from . import music_engine as mm

FFMPEG = "ffmpeg"
SR = mm.SR

# master mix settings (calibrated on 30s samples): fire in front, pad barely under
FIRE_GAIN = 2.4
PAD_GAIN = 0.55
MIX_GAIN_DB = 7.0
MIX_LIMIT = 0.58


def _pcm_chunks(loop: np.ndarray, seconds: float, fade_in: float = 1.0, fade_out: float = 3.0):
    """Yield PCM s16le byte chunks of the loop tiled to `seconds` (with crossfade joins)."""
    total = int(seconds * SR)
    fo = int(fade_out * SR)
    buf = np.zeros((0, 2), dtype=np.float32)

    def to_bytes(arr: np.ndarray) -> bytes:
        return (np.clip(arr, -1.0, 1.0) * 32767).astype("<i2").tobytes()

    for part in mm.tile(loop, total, fade_in=fade_in, fade_out=fade_out):
        if isinstance(part, tuple):          # end of stream: fade the tail
            n = min(fo, len(buf))
            if n:
                ramp = np.linspace(1.0, 0.0, n, dtype=np.float32)[:, None] ** 1.6
                buf[len(buf) - n:] *= ramp
                yield to_bytes(buf)
            break
        buf = np.concatenate([buf, part]) if len(buf) else part
        if len(buf) > fo:
            yield to_bytes(buf[:-fo])
            buf = buf[-fo:].copy()


def build_soundtrack(work_dir: str | Path, variant_index: int, music_seed: int,
                     fire_seed: int, seconds: float = 10800.0,
                     fire_loop_seconds: float = 180.0,
                     gain_db: float = MIX_GAIN_DB) -> dict:
    """Render calm pad + soft fire, mix quietly -> work_dir/soundtrack.m4a."""
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    fire_loop = work / "fire_loop.m4a"
    out = work / "soundtrack.m4a"

    # 1) calm pad loop (192 s unique, tiled to 3h on the fly)
    idx = variant_index % len(calm_music.PROGRESSIONS)
    name, _ = calm_music.PROGRESSIONS[idx]
    print(f"  [audio] calm pad: variant {idx} [{name}] seed {music_seed}", flush=True)
    loop = calm_music.render_loop(idx, music_seed)

    # 2) soft fire crackle loop
    print(f"  [audio] soft fire loop: seed {fire_seed}", flush=True)
    fire_arr = fire.render_fire_loop(fire_loop_seconds, fire_seed)
    fire.write_aac(fire_arr, fire_loop)

    # 3) one-pass mix: pad PCM on pipe:0, fire loop looped on input 1
    print("  [audio] mixing calm (soft fire + quiet pad)...", flush=True)
    fc = (
        f"[1:a]volume={FIRE_GAIN}[f];"
        f"[0:a]volume={PAD_GAIN}[m];"
        f"[f][m]amix=inputs=2:duration=shortest:normalize=0,volume={gain_db}dB,"
        f"alimiter=limit={MIX_LIMIT}:level=false[out]"
    )
    cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
           "-f", "s16le", "-ar", str(SR), "-ac", "2", "-i", "pipe:0",
           "-stream_loop", "-1", "-i", str(fire_loop),
           "-filter_complex", fc, "-map", "[out]", "-t", str(seconds),
           "-c:a", "aac", "-b:a", "192k", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for chunk in _pcm_chunks(loop, seconds):
            proc.stdin.write(chunk)
    except BrokenPipeError:
        pass
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
    err = proc.stderr.read().decode("utf-8", "ignore")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg mix failed ({rc}): {err[-400:]}")

    try:
        fire_loop.unlink(missing_ok=True)
    except OSError:
        pass
    return {"variant": idx, "name": name, "seed": music_seed, "path": str(out)}


def measure_level(path: str | Path, ss: float = 0.0, t: float = 20.0) -> dict:
    """Quick volumedetect on a window -> mean/max dB."""
    res = subprocess.run(
        [FFMPEG, "-hide_banner", "-nostats", "-ss", str(ss), "-t", str(t),
         "-i", str(path), "-vn", "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    out = {}
    for line in res.stderr.splitlines():
        if "mean_volume:" in line:
            out["mean_db"] = float(line.split("mean_volume:")[1].split("dB")[0])
        if "max_volume:" in line:
            out["max_db"] = float(line.split("max_volume:")[1].split("dB")[0])
    return out
