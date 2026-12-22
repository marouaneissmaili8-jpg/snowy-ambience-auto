"""From-scratch scene + seamless animated loop (100% local code, no API/stock).

Every video gets its own procedurally painted cozy winter room (lib/painting.py):
different layout (panoramic / twin windows, mirrored or not), wood & blanket
palettes, decor and weather outside. The still is then brought to life with a
mathematically seamless loop rendered locally (numpy/PIL, piped to ffmpeg):

  * slow breathing zoom + tiny pan (periodic -> invisible seam)
  * live flickering flames inside the fireplace + warm firelight glow
  * tiny embers rising from the hearth
  * gentle falling snow, only inside the window panes
  * twinkling fairy lights / candle flicker, faint golden dust
  * soft cinematic vignette

The room itself is left untouched beyond natural light and motion.
"""
from __future__ import annotations

import math
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, gaussian_filter

from . import painting

W, H = 1920, 1080
FFMPEG = "ffmpeg"


# --------------------------------------------------------------------------- scene
def generate_scene(channel_id: int, run_index: int, seed: int, out_path: str | Path) -> tuple[str, dict]:
    """Paint one unique cozy snowy room from scratch -> JPEG + regions dict."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    spec = painting.make_spec(channel_id, run_index, seed)
    img, regions = painting.paint_scene(spec)
    img.save(out_path, "JPEG", quality=95, subsampling=0)
    print(f"  [scene] painted: palette={spec.palette['name']} layout={spec.layout} "
          f"{spec.window_style}{' mirrored' if spec.mirrored else ''} seed={seed} "
          f"in {time.time() - t0:.1f}s", flush=True)
    return str(out_path), regions


# --------------------------------------------------------------------------- analysis (fallback)
def _masks(img: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Return (window_mask float 0..1, fire_x, fire_y) detected from pixels."""
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    mx = img.max(axis=2)
    fire = (r > 165) & (r - b > 55) & (g > 50) & (g < r * 0.86) & (mx > 180)
    ys, xs = np.nonzero(fire)
    if len(xs) > 250:
        w = (r[ys, xs] - b[ys, xs]).astype(np.float32)
        fx = float(np.average(xs, weights=w))
        fy = float(np.average(ys, weights=w))
    else:
        fx, fy = 0.30 * W, 0.62 * H
    cold = (b > r.astype(np.int16) + 6) & (mx > 95)
    bright_snow = (img.min(axis=2) > 120) & (b.astype(np.int16) >= r.astype(np.int16) - 12)
    win = (cold | bright_snow) & (~binary_dilation(fire, iterations=12))
    win[: int(0.03 * H), :] = False
    win[int(0.90 * H):, :] = False
    win = binary_dilation(win, iterations=5)
    wmask = gaussian_filter(win.astype(np.float32), sigma=7.0)
    wmask = np.clip(wmask * 1.35, 0.0, 1.0).astype(np.float32)
    return wmask, fx, fy


def _region_masks(regions: dict | None, base: np.ndarray) -> tuple[np.ndarray, tuple, float, float]:
    """Window mask + fire rect/centre from generator regions (fallback: detect)."""
    if not regions or not regions.get("panes"):
        wmask, fx, fy = _masks(base)
        return wmask, (fx - 110, fy - 120, fx + 110, fy + 130), fx, fy
    mask = np.zeros((H, W), dtype=np.float32)
    for (x0, y0, x1, y1) in regions["panes"]:
        xa, ya, xb, yb = int(max(0, x0)), int(max(0, y0)), int(min(W, x1)), int(min(H, y1))
        mask[ya:yb, xa:xb] = 1.0
    mask = gaussian_filter(mask, sigma=3.0)
    mask = np.clip(mask * 1.15, 0.0, 1.0).astype(np.float32)
    fr = regions.get("fire_rect")
    if not fr or fr[2] <= fr[0]:
        _, fx, fy = _masks(base)
        fr = (fx - 110, fy - 120, fx + 110, fy + 130)
    fx0, fy0, fx1, fy1 = fr
    return mask, (float(fx0), float(fy0), float(fx1), float(fy1)), (fx0 + fx1) / 2.0, (fy0 + fy1) / 2.0


# --------------------------------------------------------------------------- loop
def render_loop(image_path: str | Path, out_path: str | Path, regions: dict | None = None,
                seconds: float = 16.0, fps: int = 24, seed: int = 1, crf: int = 18,
                maxrate: str = "4000k", bufsize: str = "8000k") -> str:
    """Render a seamlessly looping subtle-motion clip from a painted still."""
    rng = np.random.default_rng(seed)
    src = Image.open(image_path).convert("RGB")
    if src.size != (W, H):
        src = src.resize((W, H), Image.LANCZOS)
    base = np.asarray(src).astype(np.float32) / 255.0
    wmask, fire_rect, fx, fy = _region_masks(regions, base)
    frect_x0, frect_y0, frect_x1, frect_y1 = fire_rect
    n = int(round(seconds * fps))

    # --- static maps
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r2 = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
    vig = (1.0 - 0.20 * np.clip(r2 / 2.0, 0.0, 1.0) ** 1.4).astype(np.float32)[..., None]
    del xx, yy, r2

    # firelight glow maps (wide warm halo + tighter hearth bloom)
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    d2 = (gx - fx) ** 2 + (gy - fy) ** 2
    warm = np.exp(-d2 / (2 * 520.0 ** 2)).astype(np.float32)
    warm_tight = np.exp(-d2 / (2 * 240.0 ** 2)).astype(np.float32)
    glow_col = np.array([1.0, 0.55, 0.22], dtype=np.float32)
    del gx, gy, d2

    # --- flame simulation grid (inside the firebox only)
    pad_x = int((frect_x1 - frect_x0) * 0.10) + 14
    pad_top = int((frect_y1 - frect_y0) * 0.30) + 16
    fl_x0, fl_x1 = max(0, int(frect_x0) - pad_x), min(W, int(frect_x1) + pad_x)
    fl_y0, fl_y1 = max(0, int(frect_y0) - pad_top), min(H, int(frect_y1) + 14)
    fl_X, fl_Y = np.meshgrid(np.arange(fl_x0, fl_x1, dtype=np.float32),
                             np.arange(fl_y0, fl_y1, dtype=np.float32))
    box_w = max(60.0, frect_x1 - frect_x0)
    box_h = max(60.0, frect_y1 - frect_y0)
    flame_base_y = frect_y1 - 0.055 * box_h
    f_center = (frect_x0 + frect_x1) / 2.0
    # (rel_x, rel_w, rel_h, drift, cycles, phase, color_rgb, gain)
    tongues = [
        (0.00, 0.50, 0.62, 0.07, 1, 0.0, (1.00, 0.30, 0.04), 0.50),
        (-0.17, 0.30, 0.48, 0.09, 2, 1.1, (1.00, 0.34, 0.05), 0.48),
        (0.16, 0.28, 0.44, 0.08, 2, 2.3, (1.00, 0.33, 0.05), 0.48),
        (-0.08, 0.30, 0.58, 0.08, 1, 0.9, (1.00, 0.52, 0.10), 0.50),
        (0.07, 0.26, 0.66, 0.10, 2, 3.1, (1.00, 0.50, 0.09), 0.50),
        (0.00, 0.20, 0.46, 0.06, 1, 2.0, (1.00, 0.74, 0.26), 0.55),
        (0.02, 0.12, 0.34, 0.05, 2, 0.4, (1.00, 0.90, 0.62), 0.58),
        (-0.12, 0.16, 0.36, 0.08, 2, 4.0, (1.00, 0.42, 0.06), 0.40),
        (0.15, 0.15, 0.38, 0.07, 1, 5.0, (1.00, 0.40, 0.06), 0.40),
    ]
    v_up = flame_base_y - fl_Y                    # px above the ember bed
    box_mask = ((fl_Y >= fl_y0) & (fl_Y < fl_y1) & (fl_X >= fl_x0) & (fl_X < fl_x1)).astype(np.float32)

    # --- particles
    snow = []
    for i in range(210):
        layer = i % 3
        snow.append({
            "x0": float(rng.uniform(0, W)),
            "y0": float(rng.uniform(0, H * 1.15)),
            "speed": float((0.85, 1.25, 1.85)[layer]),
            "size": float((1.3, 1.9, 2.7)[layer]),
            "op": float((0.32, 0.48, 0.60)[layer]) * float(rng.uniform(0.7, 1.0)),
            "amp": float(rng.uniform(10, 36)),
            "ph": float(rng.uniform(0, 2 * math.pi)),
            "cyc": int(rng.integers(1, 3)),
            "k": int(rng.integers(1, 3)),
        })

    embers = []
    for i in range(30):
        embers.append({
            "cyc": int(rng.choice([2, 3, 4])),
            "ph": float(rng.uniform(0, 1)),
            "dx": float(rng.normal(0, 0.16) * box_w),
            "rise": float(rng.uniform(0.55, 1.25) * box_h),
            "wob": float(rng.uniform(6, 24)),
            "wf": int(rng.integers(2, 5)),
            "size": float(rng.uniform(1.4, 3.0)),
            "op": float(rng.uniform(0.35, 0.85)),
        })

    dust = []
    for i in range(36):
        dust.append({
            "x": float(rng.uniform(0.05, 0.95) * W),
            "y": float(rng.uniform(0.12, 0.85) * H),
            "dx": float(rng.uniform(18, 46)),
            "dy": float(rng.uniform(10, 26)),
            "cyc": int(rng.integers(1, 3)),
            "ph": float(rng.uniform(0, 2 * math.pi)),
            "px": int(rng.integers(1, 4)),
            "op": float(rng.uniform(0.08, 0.20)),
        })

    lights = [(float(x), float(y)) for (x, y) in (regions or {}).get("lights", [])]
    candles = [(float(x), float(y)) for (x, y) in (regions or {}).get("candles", [])]

    def stamp(buf: np.ndarray, cx: float, cy: float, size: float, col: tuple[float, float, float], a: float):
        r = max(1, int(math.ceil(size * 1.8)))
        x0, y0 = int(round(cx)) - r, int(round(cy)) - r
        if x0 + 2 * r < 0 or y0 + 2 * r < 0 or x0 >= W or y0 >= H:
            return
        xs0, ys0 = max(0, x0), max(0, y0)
        xs1, ys1 = min(W, x0 + 2 * r + 1), min(H, y0 + 2 * r + 1)
        gy_, gx_ = np.mgrid[ys0:ys1, xs0:xs1].astype(np.float32)
        d2_ = (gx_ - cx) ** 2 + (gy_ - cy) ** 2
        w = np.exp(-d2_ / (2 * (size * 0.85) ** 2)).astype(np.float32) * a
        buf[ys0:ys1, xs0:xs1, 0] += w * col[0]
        buf[ys0:ys1, xs0:xs1, 1] += w * col[1]
        buf[ys0:ys1, xs0:xs1, 2] += w * col[2]

    cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "pipe:0",
           "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
           "-maxrate", maxrate, "-bufsize", bufsize, "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(out_path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    t_start = time.time()
    W2, H2 = W / 2.0, H / 2.0
    try:
        for f in range(n):
            t = f / n                      # phase 0..1 over the loop (seamless)
            ang = 2 * math.pi * t
            # --- camera: gentle periodic breathing zoom + tiny drift
            z = 1.050 + 0.020 * math.sin(ang) + 0.006 * math.cos(2 * ang)
            px = 14.0 * math.sin(ang + 0.6)
            py = 7.0 * math.sin(2 * ang + 1.1)
            a = 1.0 / z
            coeff = (a, 0.0, W2 - W2 * a + px, 0.0, a, H2 - H2 * a + py)
            frame = src.transform((W, H), Image.Transform.AFFINE, coeff, resample=Image.Resampling.BICUBIC)
            arr = np.asarray(frame).astype(np.float32) / 255.0

            # --- warm firelight flicker (integer harmonics -> seamless)
            fl = (0.52 + 0.20 * math.sin(ang * 5) + 0.13 * math.sin(ang * 11 + 1.3)
                  + 0.09 * math.sin(ang * 17 + 2.6) + 0.05 * math.sin(ang * 23 + 0.4))
            k = 0.085 * fl
            arr += warm[..., None] * glow_col * (k * 0.85)
            arr += warm_tight[..., None] * glow_col * (k * 0.55)

            # --- live flames inside the firebox (shape + brightness pulse periodically)
            fr = np.zeros((fl_y1 - fl_y0, fl_x1 - fl_x0, 3), dtype=np.float32)
            for (rel, rel_w, rel_h, drift, cyc, ph, col, gain) in tongues:
                cx0 = f_center + rel * box_w
                cx = cx0 + drift * box_w * math.sin(ang * cyc + ph)
                hh = rel_h * box_h * (1.02 + 0.20 * math.sin(ang * (cyc + 1) + ph * 1.7)
                                      + 0.08 * math.sin(ang * 3 + ph))
                ww = rel_w * box_w * (0.94 + 0.10 * math.sin(ang * 2 + ph * 2.1))
                # horizontal sway of the tip grows with height
                sway = 0.16 * ww * np.sin(ang * (cyc + 2) + v_up * (8.0 / max(1.0, hh)) + ph * 3.0)
                u = fl_X - (cx + sway * np.clip(v_up / max(1.0, hh), 0, 1))
                vn = np.clip(v_up / max(1.0, hh), 0.0, 1.0)
                half = ww * 0.5 * (1.0 - vn) ** 0.72
                inside = (v_up > 0) & (v_up < hh) & (np.abs(u) < half + 1.0)
                if not inside.any():
                    continue
                edge = np.clip(1.0 - np.abs(u) / np.maximum(half, 1.0), 0.0, 1.0)
                core = (edge ** 1.35) * ((1.0 - vn) ** 0.55) * inside
                fr += core[..., None] * np.array(col, dtype=np.float32) * (gain * (0.9 + 0.1 * fl))
            fr *= box_mask[..., None]
            arr[fl_y0:fl_y1, fl_x0:fl_x1] += fr * 1.25
            # soft warm bloom around the flames
            arr[fl_y0:fl_y1, fl_x0:fl_x1] += (fr.sum(axis=2, keepdims=True) * 0.20) * glow_col

            # --- embers rising from fire
            for e in embers:
                p = ((t * e["cyc"] + e["ph"]) % 1.0)
                ey = flame_base_y - 4 - p * e["rise"]
                ex = fx + e["dx"] * p + math.sin(2 * math.pi * (p * e["wf"]) + e["ph"] * 6.0) * e["wob"] * p
                fade = math.sin(math.pi * p) ** 0.7
                stamp(arr, ex, ey, e["size"] * (1.0 - 0.45 * p), (1.0, 0.55, 0.18), e["op"] * fade * 0.85)

            # --- golden dust motes drifting slowly
            for d in dust:
                aa = 2 * math.pi * (t * d["cyc"]) + d["ph"]
                dx_ = d["x"] + math.cos(aa) * d["dx"]
                dy_ = d["y"] + math.sin(aa * 2) * d["dy"]
                a_op = d["op"] * (0.55 + 0.45 * math.sin(2 * math.pi * t * 3 + d["ph"]))
                stamp(arr, dx_, dy_, d["px"] * 1.5, (1.0, 0.82, 0.45), a_op)

            # --- twinkling fairy lights + candle flicker
            for i, (lx_, ly_) in enumerate(lights):
                tw = 0.55 + 0.45 * math.sin(ang * (2 + i % 3) + i * 1.7)
                stamp(arr, lx_, ly_ + 13, 5.5, (1.0, 0.78, 0.42), 0.16 + 0.16 * tw)
            for i, (cx_, cy_) in enumerate(candles):
                ck = 0.65 + 0.35 * math.sin(ang * (3 + i % 2) + i * 2.3 + 0.5 * math.sin(ang * 5 + i))
                stamp(arr, cx_, cy_, 8.0, (1.0, 0.72, 0.34), 0.12 * ck)

            # --- falling snow, visible only over the window panes
            snow_buf = np.zeros((H, W, 3), dtype=np.float32)
            for s in snow:
                travel = H * 1.12 * s["speed"]
                sy = ((s["y0"] + t * travel) % (H * 1.12)) - 0.06 * H
                sx = (s["x0"] + math.sin(2 * math.pi * t * s["cyc"] + s["ph"]) * s["amp"]
                      + 26.0 * t * s["k"]) % W
                stamp(snow_buf, sx, sy, s["size"] * 1.6, (0.92, 0.96, 1.0), s["op"])
            arr += snow_buf * wmask[..., None] * 0.80
            del snow_buf

            # --- vignette
            arr *= vig
            out = (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
            proc.stdin.write(out.tobytes())
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
    err = proc.stderr.read().decode("utf-8", "ignore")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg scene render failed ({rc}): {err[-400:]}")
    print(f"  [scene] loop rendered: {n} frames {seconds:.0f}s @ {fps}fps in {time.time() - t_start:.0f}s",
          flush=True)
    return str(out_path)


if __name__ == "__main__":
    import sys
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    img_path, regs = generate_scene(1, 0, seed, f"/tmp/opencode/scene_{seed}.jpg")
    print("regions:", {k: (v if not isinstance(v, list) else f"{len(v)} items") for k, v in regs.items()})
    print("loop:", render_loop(img_path, f"/tmp/opencode/scene_{seed}.mp4", regions=regs, seconds=10, seed=seed))
