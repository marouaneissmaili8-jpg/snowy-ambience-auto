"""From-scratch scene generator: AI room image + seamless animated loop.

No stock footage: each video gets its own generated image (Pollinations API,
model zimage) from a channel-specific prompt + seed, then a perfectly looping
subtle-motion clip is rendered locally with numpy/PIL:

  * slow breathing zoom + tiny pan (periodic -> seamless)
  * warm firelight flicker glow centred on the detected fireplace
  * tiny embers rising from the fire
  * gentle falling snow, visible only inside the detected window areas
  * faint floating golden dust, soft cinematic vignette

The picture itself is left untouched (only natural motion/light overlays).
"""
from __future__ import annotations

import math
import os
import subprocess
import time
from pathlib import Path
from urllib.parse import quote

import numpy as np
import requests
from PIL import Image, ImageFilter
from scipy.ndimage import binary_dilation, gaussian_filter

W, H = 1920, 1080
FFMPEG = "ffmpeg"

STYLE = (
    ", ultra-realistic cinematic interior photograph, photorealistic textures, rich natural detail, "
    "warm golden firelight contrasting with cold blue snowy night outside, gentle snowfall visible through "
    "the windows, cozy luxurious winter atmosphere, film-like color grade, deep cinematic shadows, "
    "wide-angle 16:9 composition, no people, no text, no watermark, no logo"
)


# --------------------------------------------------------------------------- image
def _api_key() -> str:
    return os.environ.get("POLLINATIONS_API_KEY", "").strip().strip('"').strip("'")


def generate_image(prompt: str, out_path: str | Path, seed: int,
                   width: int = W, height: int = H, models: tuple[str, ...] = ("zimage", "flux")) -> str:
    """Generate one photorealistic image with Pollinations -> out_path (1920x1080 JPEG)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    key = _api_key()
    headers = {"User-Agent": "Mozilla/5.0"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    errors = []
    for model in models:
        for attempt in (1, 2, 3):
            try:
                url = (f"https://gen.pollinations.ai/image/{quote(prompt, safe='')}"
                       f"?model={model}&width={width}&height={height}&seed={seed}")
                t0 = time.time()
                r = requests.get(url, headers=headers, timeout=180)
                ctype = r.headers.get("content-type", "")
                if r.status_code == 200 and ctype.startswith("image/") and len(r.content) > 40000:
                    tmp = out_path.with_suffix(".raw.jpg")
                    tmp.write_bytes(r.content)
                    img = Image.open(tmp).convert("RGB")
                    if img.size != (width, height):
                        img = img.resize((width, height), Image.LANCZOS)
                        img = img.filter(ImageFilter.UnsharpMask(radius=1.6, percent=55, threshold=2))
                    img.save(out_path, "JPEG", quality=95, subsampling=0)
                    tmp.unlink(missing_ok=True)
                    print(f"  [scene] image ok: model={model} seed={seed} {len(r.content)//1024} KB "
                          f"in {time.time()-t0:.1f}s", flush=True)
                    return str(out_path)
                errors.append(f"{model} http {r.status_code} {r.text[:120]}")
            except Exception as e:  # noqa: BLE001
                errors.append(f"{model} {type(e).__name__}: {str(e)[:120]}")
            time.sleep(3 * attempt)
        print(f"  [scene] model {model} failed, trying next…", flush=True)
    raise RuntimeError("image generation failed: " + " | ".join(errors[-4:]))


# --------------------------------------------------------------------------- analysis
def _masks(img: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Return (window_mask float 0..1, fire_x, fire_y)."""
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    mx = img.max(axis=2)
    # fire: bright orange/yellow pixels
    fire = (r > 165) & (r - b > 55) & (g > 50) & (g < r * 0.86) & (mx > 180)
    ys, xs = np.nonzero(fire)
    if len(xs) > 250:
        w = (r[ys, xs] - b[ys, xs]).astype(np.float32)
        fx = float(np.average(xs, weights=w))
        fy = float(np.average(ys, weights=w))
    else:
        fx, fy = 0.30 * W, 0.62 * H
    # window: cold / bright white-blue areas (avoid bottom bed area being counted: keep all)
    cold = (b > r.astype(np.int16) + 6) & (mx > 95)
    bright_snow = (img.min(axis=2) > 120) & (b.astype(np.int16) >= r.astype(np.int16) - 12)
    win = (cold | bright_snow) & (~binary_dilation(fire, iterations=12))
    win[: int(0.03 * H), :] = False
    win[int(0.90 * H):, :] = False
    win = binary_dilation(win, iterations=5)
    wmask = gaussian_filter(win.astype(np.float32), sigma=7.0)
    wmask = np.clip(wmask * 1.35, 0.0, 1.0).astype(np.float32)
    return wmask, fx, fy


# --------------------------------------------------------------------------- loop
def render_loop(image_path: str | Path, out_path: str | Path, seconds: float = 24.0,
                fps: int = 24, seed: int = 1, crf: int = 18,
                maxrate: str = "4000k", bufsize: str = "8000k") -> float:
    """Render a seamlessly looping subtle-motion clip from a still image."""
    rng = np.random.default_rng(seed)
    src = Image.open(image_path).convert("RGB")
    if src.size != (W, H):
        src = src.resize((W, H), Image.LANCZOS)
    base = np.asarray(src).astype(np.float32) / 255.0
    wmask, fx, fy = _masks(base)
    n = int(round(seconds * fps))

    # --- static maps
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r2 = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
    vig = (1.0 - 0.22 * np.clip(r2 / 2.0, 0.0, 1.0) ** 1.4).astype(np.float32)[..., None]
    del xx, yy, r2

    # fire glow map (gaussian around fire, slightly wide)
    rad = 520.0
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    glow = np.exp(-(((gx - fx) ** 2 + (gy - fy) ** 2) / (2 * rad ** 2))).astype(np.float32)
    glow_col = np.array([1.0, 0.55, 0.22], dtype=np.float32)
    del gx, gy
    warm = np.clip(glow, 0, 1)
    del glow

    # --- particles
    snow = []
    for i in range(170):
        layer = i % 3
        snow.append({
            "x0": float(rng.uniform(0, W)),
            "y0": float(rng.uniform(0, H * 1.15)),
            "speed": float((1.1, 1.7, 2.4)[layer]),
            "size": float((1.3, 1.9, 2.7)[layer]),
            "op": float((0.35, 0.5, 0.62)[layer]) * float(rng.uniform(0.75, 1.0)),
            "amp": float(rng.uniform(12, 38)),
            "ph": float(rng.uniform(0, 2 * math.pi)),
            "cyc": int(rng.integers(1, 3)),
        })

    embers = []
    for i in range(26):
        embers.append({
            "cyc": int(rng.choice([2, 3, 4])),
            "ph": float(rng.uniform(0, 1)),
            "dx": float(rng.normal(0, 70)),
            "rise": float(rng.uniform(130, 330)),
            "wob": float(rng.uniform(8, 28)),
            "wf": int(rng.integers(2, 5)),
            "size": float(rng.uniform(1.6, 3.4)),
            "op": float(rng.uniform(0.35, 0.8)),
        })

    dust = []
    for i in range(34):
        dust.append({
            "x": float(rng.uniform(0.05, 0.95) * W),
            "y": float(rng.uniform(0.12, 0.85) * H),
            "dx": float(rng.uniform(18, 46)),
            "dy": float(rng.uniform(10, 26)),
            "cyc": int(rng.integers(1, 3)),
            "ph": float(rng.uniform(0, 2 * math.pi)),
            "px": int(rng.integers(1, 4)),
            "op": float(rng.uniform(0.10, 0.24)),
        })

    def stamp(buf: np.ndarray, cx: float, cy: float, size: float, col: tuple[float, float, float], a: float):
        r = max(1, int(math.ceil(size * 1.8)))
        x0, y0 = int(round(cx)) - r, int(round(cy)) - r
        if x0 + 2 * r < 0 or y0 + 2 * r < 0 or x0 >= W or y0 >= H:
            return
        xs0, ys0 = max(0, x0), max(0, y0)
        xs1, ys1 = min(W, x0 + 2 * r + 1), min(H, y0 + 2 * r + 1)
        gy_, gx_ = np.mgrid[ys0:ys1, xs0:xs1].astype(np.float32)
        d2 = (gx_ - cx) ** 2 + (gy_ - cy) ** 2
        w = np.exp(-d2 / (2 * (size * 0.85) ** 2)).astype(np.float32) * a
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
            fl = (0.52 + 0.20 * math.sin(ang * 5) + 0.14 * math.sin(ang * 11 + 1.3)
                  + 0.09 * math.sin(ang * 17 + 2.6) + 0.05 * math.sin(ang * 23 + 0.4))
            k = 0.085 * fl
            arr += warm[..., None] * glow_col * (k * 0.9)

            # --- embers rising from fire
            for e in embers:
                p = ((t * e["cyc"] + e["ph"]) % 1.0)
                ey = fy - 10 - p * e["rise"]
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

            # --- falling snow, visible only over windows/outside
            snow_buf = np.zeros((H, W, 3), dtype=np.float32)
            for s in snow:
                travel = H * 1.15 * s["speed"]
                sy = ((s["y0"] + t * travel) % (H * 1.15)) - 0.07 * H
                sx = (s["x0"] + math.sin(2 * math.pi * t * s["cyc"] + s["ph"]) * s["amp"]) % W
                stamp(snow_buf, sx, sy, s["size"] * 1.6, (0.92, 0.96, 1.0), s["op"])
            arr += snow_buf * wmask[..., None] * 0.75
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
    print(f"  [scene] loop rendered: {n} frames {seconds:.0f}s @ {fps}fps in {time.time()-t_start:.0f}s", flush=True)
    return str(out_path)


if __name__ == "__main__":
    import sys
    prompt = sys.argv[1] if len(sys.argv) > 1 else (
        "cozy luxury log cabin bedroom at night, plush bed with soft blankets, stone fireplace with "
        "glowing fire, huge panoramic window showing snowy pine forest and falling snow" + STYLE)
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    img = generate_image(prompt, f"/tmp/opencode/scene_{seed}.jpg", seed)
    print("image:", img)
    print("masks:", _masks(np.asarray(Image.open(img).convert("RGB")).astype(np.float32) / 255.0)[1:])
    print("loop:", render_loop(img, f"/tmp/opencode/scene_{seed}.mp4", seconds=24, seed=seed))
