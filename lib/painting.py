"""Procedural cozy snowy cabin bedroom painter (100% code, no external API, no stock).

Every video gets its own generated scene: different layout (mirrored or not,
panoramic or twin windows), wood/blanket/rug palettes, furniture details,
weather outside (moon, snow density, distant cabin, pines), decorations.
Painted at 2x then downsampled for smooth edges; returns the still image plus
all the regions the animation layer needs (window panes, firebox, lights...).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter

W, H = 1920, 1080
S = 2  # supersampling factor


# --------------------------------------------------------------------------- colours
def hx(s: str) -> tuple[int, int, int, int]:
    s = s.lstrip("#")
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16), 255)


def shade(c, f: float) -> tuple[int, int, int, int]:
    r, g, b, a = c if len(c) == 4 else (*c, 255)
    return (max(0, min(255, int(r * f))), max(0, min(255, int(g * f))),
            max(0, min(255, int(b * f))), a)


def alpha(c, a: int) -> tuple[int, int, int, int]:
    return (c[0], c[1], c[2], a)


def mixc(c1, c2, t: float) -> tuple[int, int, int, int]:
    return (int(c1[0] + (c2[0] - c1[0]) * t), int(c1[1] + (c2[1] - c1[1]) * t),
            int(c1[2] + (c2[2] - c1[2]) * t), 255)


# --------------------------------------------------------------------------- palettes
PALETTES = [
    {"name": "honey",  "wall": "#8a5a2f", "wall_hi": "#a9713e", "floor": "#5a3a20", "beam": "#4a2c17",
     "duvet": "#d2bd9e", "pillow": "#e7d8c0", "throw": "#8f3b2a", "rug": "#7a2e2b", "rug_accent": "#d9b27a",
     "pillow_accent": "#b5503a", "curtain": "#b9a58a"},
    {"name": "walnut", "wall": "#5e3c24", "wall_hi": "#7b5232", "floor": "#3e2716", "beam": "#2f1d10",
     "duvet": "#9fae97", "pillow": "#ddd6c4", "throw": "#5d6b4c", "rug": "#3f4a3a", "rug_accent": "#c9a86a",
     "pillow_accent": "#8c5a3c", "curtain": "#a89a84"},
    {"name": "cedar",  "wall": "#7a3f26", "wall_hi": "#96553a", "floor": "#4c2a1a", "beam": "#3a1f13",
     "duvet": "#d3c8bb", "pillow": "#ece2d2", "throw": "#9c2f2f", "rug": "#5b2a2a", "rug_accent": "#e0c08a",
     "pillow_accent": "#2f4a5a", "curtain": "#c2b29c"},
    {"name": "pine",   "wall": "#9c7546", "wall_hi": "#b98f5c", "floor": "#6a4a2a", "beam": "#4f331c",
     "duvet": "#b9c4d0", "pillow": "#e3e7ec", "throw": "#3f5a78", "rug": "#36495e", "rug_accent": "#d8c39a",
     "pillow_accent": "#c9824a", "curtain": "#d8cfc0"},
    {"name": "dark oak", "wall": "#4b3222", "wall_hi": "#634430", "floor": "#32200f", "beam": "#24160b",
     "duvet": "#c4ae8b", "pillow": "#e0d4be", "throw": "#7a4a22", "rug": "#5a2f22", "rug_accent": "#c8a468",
     "pillow_accent": "#4a6a52", "curtain": "#9c8e7a"},
    {"name": "cinnamon", "wall": "#8c4d2a", "wall_hi": "#a8633c", "floor": "#59301a", "beam": "#432211",
     "duvet": "#d9c6ab", "pillow": "#eee0cb", "throw": "#b3542e", "rug": "#6e3a26", "rug_accent": "#e8c890",
     "pillow_accent": "#d99a5c", "curtain": "#c9b6a0"},
    {"name": "blush", "wall": "#8a5a4a", "wall_hi": "#a66f5c", "floor": "#5c382b", "beam": "#46291e",
     "duvet": "#e0c8bf", "pillow": "#f0e2d8", "throw": "#a84a5a", "rug": "#7a3a44", "rug_accent": "#e9c4aa",
     "pillow_accent": "#c96a7a", "curtain": "#d8c0b2"},
]

# which palettes each channel prefers (keeps a distinct identity per channel)
CHANNEL_PALETTES = {
    1: ["honey", "walnut", "cedar", "pine", "dark oak", "cinnamon"],   # snowy hearth bedroom
    2: ["pine", "walnut", "dark oak", "honey", "cedar"],             # cabin living room
    3: ["blush", "honey", "cedar", "cinnamon", "blush"],             # blush & hearth
}


# --------------------------------------------------------------------------- geometry helpers
def R(d, x0, y0, x1, y1, fill):
    d.rectangle([x0 * S, y0 * S, x1 * S, y1 * S], fill=fill)


def P(d, pts, fill):
    d.polygon([(x * S, y * S) for x, y in pts], fill=fill)


def E(d, x0, y0, x1, y1, fill, outline=None, width=1):
    d.ellipse([x0 * S, y0 * S, x1 * S, y1 * S], fill=fill, outline=outline, width=int(width * S))


def RR(d, x0, y0, x1, y1, r, fill, outline=None, width=1):
    d.rounded_rectangle([x0 * S, y0 * S, x1 * S, y1 * S], radius=r * S, fill=fill,
                        outline=outline, width=int(width * S))


def L(d, pts, fill, width):
    d.line([(x * S, y * S) for x, y in pts], fill=fill, width=max(1, int(width * S)), joint="curve")


def curve_pts(p0, p1, sag=0.0, n=16):
    """Points of a sagging (or arched) cable between p0 and p1."""
    x0, y0 = p0
    x1, y1 = p1
    out = []
    for i in range(n + 1):
        s = i / n
        out.append((x0 + (x1 - x0) * s, y0 + (y1 - y0) * s + sag * math.sin(math.pi * s)))
    return out


# --------------------------------------------------------------------------- spec
@dataclass
class Spec:
    seed: int
    channel_id: int
    run_index: int
    palette: dict
    layout: int
    mirrored: bool
    window_style: str
    has_curtains: bool
    has_wreath: bool
    has_shelf: bool
    has_art: bool
    has_stockings: bool
    has_cat: bool
    pine_count: int
    has_cabin: bool
    has_moon: bool
    moon_x: float
    snow_density: float
    window_x0: float = 0.0
    window_y0: float = 0.0
    window_x1: float = 0.0
    window_y1: float = 0.0
    panes: list = field(default_factory=list)
    fire_rect: tuple = (0, 0, 0, 0)
    light_points: list = field(default_factory=list)
    lamp: tuple = (0, 0, 0)


def make_spec(channel_id: int, run_index: int, seed: int) -> Spec:
    rng = np.random.default_rng(seed)
    names = CHANNEL_PALETTES.get(int(channel_id), [p["name"] for p in PALETTES])
    wanted = set(names)
    pool = [p for p in PALETTES if p["name"] in wanted] or PALETTES
    pal = pool[int(rng.integers(0, len(pool)))]
    layout = int((run_index + channel_id * 2 + int(rng.integers(0, 2))) % 4)
    mirrored = bool(layout % 2 == 1)
    window_style = "panoramic" if layout < 2 else "twin"
    spec = Spec(
        seed=seed, channel_id=channel_id, run_index=run_index, palette=pal,
        layout=layout, mirrored=mirrored, window_style=window_style,
        has_curtains=bool(rng.random() < 0.75),
        has_wreath=bool(rng.random() < 0.8),
        has_shelf=bool(window_style == "twin" and rng.random() < 0.85),
        has_art=bool(window_style == "twin"),
        has_stockings=bool(window_style == "panoramic" and rng.random() < 0.6),
        has_cat=bool(rng.random() < 0.45),
        pine_count=int(rng.integers(4, 8)),
        has_cabin=bool(rng.random() < 0.55),
        has_moon=bool(rng.random() < 0.85),
        moon_x=float(rng.uniform(0.12, 0.88)),
        snow_density=float(rng.uniform(0.75, 1.25)),
    )
    if window_style == "panoramic":
        spec.window_x0, spec.window_y0, spec.window_x1, spec.window_y1 = 430, 96, 1790, 588
        # 3 panes separated by mullions
        xs = [430, 874, 1346, 1790]
        for i in range(3):
            spec.panes.append((xs[i] + 22, 122, xs[i + 1] - 22, 566))
    else:
        spec.window_x0, spec.window_y0, spec.window_x1, spec.window_y1 = 420, 110, 1190, 610
        spec.panes.append((446, 136, 774, 584))
        spec.panes.append((830, 136, 1164, 584))
    spec.fire_rect = (152, 548, 368, 792)   # firebox opening (unmirrored)
    return spec


# --------------------------------------------------------------------------- outside view
def _draw_pine(img: Image.Image, d: ImageDraw.ImageDraw, x: float, base_y: float, h: float,
               color, snow_col, rng, snow_amt: float = 0.7):
    """A layered snowy pine silhouette (coords in image px, 1x)."""
    w = h * 0.42
    tiers = max(4, int(h / 34))
    trunk_w = max(4.0, w * 0.07)
    d.rectangle([x - trunk_w / 2, base_y - h * 0.12, x + trunk_w / 2, base_y], fill=shade(color, 0.6))
    for t in range(tiers):
        v0 = t / tiers
        v1 = (t + 1.35) / tiers
        y_top = base_y - h * (0.12 + 0.88 * (1 - v0))
        y_bot = base_y - h * (0.12 + 0.88 * (1 - min(1.0, v1)))
        hw = w * (0.18 + 0.82 * min(1.0, v1)) * 0.5
        jitter = rng.uniform(-0.08, 0.08) * hw
        pts = [(x + jitter, y_top), (x - hw, y_bot), (x + hw, y_bot)]
        d.polygon(pts, fill=color)
        # snow dusting on the left/upper part of the tier
        if snow_amt > 0:
            sp = [(x + jitter, y_top), (x - hw, y_bot), (x - hw * 0.15, y_bot),
                  (x - hw * 0.05, y_top + (y_bot - y_top) * 0.35)]
            d.polygon(sp, fill=alpha(snow_col, int(150 * snow_amt)))


def render_outside(w: int, h: int, spec: Spec, rng: np.random.Generator) -> Image.Image:
    """Snowy winter night panorama (no falling flakes — those are animated)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    vy = yy / max(1.0, h - 1)
    # sky gradient: deep indigo top -> blue dusk near horizon
    top = np.array([6, 13, 32], dtype=np.float32)
    mid = np.array([20, 40, 76], dtype=np.float32)
    hor = np.array([62, 90, 130], dtype=np.float32)
    sky = np.where(vy[..., None] < 0.55,
                   top + (mid - top) * (vy[..., None] / 0.55),
                   mid + (hor - mid) * ((vy[..., None] - 0.55) / 0.45))
    img = Image.fromarray(np.clip(sky, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    d = ImageDraw.Draw(img, "RGBA")

    # stars
    for _ in range(int(70 * w * h / (1140 * 490))):
        sx = float(rng.uniform(0, w))
        sy = float(rng.uniform(0, h * 0.5))
        r = float(rng.uniform(0.6, 1.7))
        a = int(rng.uniform(70, 190))
        d.ellipse([sx - r, sy - r, sx + r, sy + r], fill=(235, 240, 255, a))

    # moon
    if spec.has_moon:
        mx = spec.moon_x * w
        my = h * float(rng.uniform(0.12, 0.26))
        mr = h * 0.052
        halo = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        hd = ImageDraw.Draw(halo)
        hd.ellipse([mx - mr * 4.0, my - mr * 4.0, mx + mr * 4.0, my + mr * 4.0], fill=(150, 178, 226, 26))
        halo = halo.filter(ImageFilter.GaussianBlur(mr * 1.6))
        img.alpha_composite(halo)
        d = ImageDraw.Draw(img, "RGBA")
        d.ellipse([mx - mr * 1.8, my - mr * 1.8, mx + mr * 1.8, my + mr * 1.8], fill=(190, 205, 235, 26))
        d.ellipse([mx - mr, my - mr, mx + mr, my + mr], fill=(236, 233, 214, 255))
        d.ellipse([mx - mr * 0.55, my - mr * 0.5, mx + mr * 0.05, my + mr * 0.1], fill=(216, 214, 196, 255))

    # distant mountains (two ridges)
    for layer, (base_v, amp, col) in enumerate([(0.50, 0.15, (40, 62, 98, 255)),
                                                (0.58, 0.11, (28, 46, 76, 255))]):
        pts = [(0, h)]
        n = 9
        prev = None
        peaks = []
        for i in range(n + 1):
            px = i / n * w
            py = h * (base_v - amp * (0.35 + 0.65 * abs(math.sin(i * 2.1 + layer * 1.7 + spec.seed % 7))))
            pts.append((px, py))
            if prev is not None and py < prev[1]:
                peaks.append((px, py))
            prev = (px, py)
        pts += [(w, h)]
        d.polygon(pts, fill=col)
        # snow caps just under the ridge line
        for i in range(n):
            px0, py0 = pts[i + 1]
            px1, py1 = pts[i + 2]
            if py0 < h * base_v - amp * h * 0.35 or py1 < h * base_v - amp * h * 0.35:
                cap = [(px0, py0), (px1, py1), ((px0 + px1) / 2, max(py0, py1) + h * 0.030)]
                d.polygon(cap, fill=(176, 194, 224, 120))

    # snowy ground
    gy = int(h * 0.60)
    gcol_top = np.array([134, 158, 196], dtype=np.float32)
    gcol_bot = np.array([88, 110, 150], dtype=np.float32)
    gmask = np.zeros((h, w), dtype=np.float32)
    gmask[gy:] = 1.0
    gv = np.clip((yy - gy) / max(1.0, h - gy), 0, 1)
    gcol = gcol_top + (gcol_bot - gcol_top) * gv[..., None]
    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    arr = arr * (1 - gmask[..., None]) + gcol * gmask[..., None]
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    d = ImageDraw.Draw(img, "RGBA")
    # soft snow drifts
    for _ in range(7):
        cx = float(rng.uniform(0, w))
        cy = float(rng.uniform(gy + 10, h * 0.95))
        rw = float(rng.uniform(w * 0.08, w * 0.26))
        rh = float(rng.uniform(4, 12))
        d.ellipse([cx - rw, cy - rh, cx + rw, cy + rh], fill=(150, 174, 212, 70))
    # far tree line
    for tx in np.arange(-20, w + 20, float(rng.uniform(34, 58))):
        th = float(rng.uniform(h * 0.06, h * 0.15))
        _draw_pine(img, d, float(tx + rng.uniform(-10, 10)), gy + h * 0.04 + rng.uniform(-3, 3), th,
                   (18, 34, 48, 255), (170, 190, 218), rng, snow_amt=0.45)

    # distant cabin with glowing windows
    if spec.has_cabin:
        cx = float(rng.uniform(w * 0.15, w * 0.85))
        cy = gy + h * 0.06
        cw, ch = w * 0.065, h * 0.085
        d.rectangle([cx - cw / 2, cy - ch, cx + cw / 2, cy], fill=(28, 30, 44, 255))
        d.polygon([(cx - cw * 0.62, cy - ch), (cx, cy - ch * 1.62), (cx + cw * 0.62, cy - ch)],
                  fill=(222, 232, 248, 255))
        d.polygon([(cx - cw * 0.62, cy - ch), (cx, cy - ch * 1.62), (cx + cw * 0.62, cy - ch),
                   (cx + cw * 0.4, cy - ch + ch * 0.1), (cx, cy - ch * 1.42), (cx - cw * 0.4, cy - ch + ch * 0.1)],
                  fill=(238, 243, 252, 255))
        for wx in (-0.24, 0.10):
            d.rectangle([cx + cw * wx, cy - ch * 0.68, cx + cw * (wx + 0.16), cy - ch * 0.36],
                        fill=(255, 208, 120, 255))
        # chimney smoke
        for k in range(6):
            sr = 3 + k * 1.8
            d.ellipse([cx + cw * 0.25 - sr + k * 4, cy - ch * 1.75 - k * 9 - sr,
                       cx + cw * 0.25 + sr + k * 4, cy - ch * 1.75 - k * 9 + sr],
                      fill=(180, 195, 220, int(70 - k * 9)))
        # warm glow on snow
        for k in range(4):
            rr = cw * (0.42 + 0.2 * k)
            d.ellipse([cx - rr, cy + h * 0.015 - rr * 0.2, cx + rr, cy + h * 0.015 + rr * 0.2],
                      fill=(255, 190, 110, max(4, 14 - k * 3)))

    # near pines
    rng2 = np.random.default_rng(spec.seed + 99)
    positions = []
    for i in range(spec.pine_count):
        px = float(rng2.uniform(w * 0.02, w * 0.98))
        if any(abs(px - q) < w * 0.10 for q in positions):
            continue
        positions.append(px)
        ph = float(rng2.uniform(h * 0.30, h * 0.62))
        _draw_pine(img, d, px, h + ph * 0.06, ph, (16, 34, 42, 255), (216, 228, 246), rng2,
                   snow_amt=min(1.0, spec.snow_density))

    # subtle blue frost haze at edges
    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    ex = np.minimum(xx, w - 1 - xx) / (w * 0.5)
    ey = np.minimum(yy, h - 1 - yy) / (h * 0.5)
    edge = np.clip(1.0 - (np.minimum(ex, ey) * 2.4), 0, 1) ** 2
    frost = np.array([205, 222, 245], dtype=np.float32)
    arr = arr * (1 - 0.20 * edge[..., None]) + frost * (0.20 * edge[..., None])
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


# --------------------------------------------------------------------------- static interior
def paint_scene(spec: Spec) -> tuple[Image.Image, dict]:
    rng = np.random.default_rng(spec.seed + 1234)
    pal = spec.palette
    cw, ch = W * S, H * S
    im = Image.new("RGBA", (cw, ch), (10, 8, 8, 255))
    d = ImageDraw.Draw(im, "RGBA")
    wall = hx(pal["wall"])
    wall_hi = hx(pal["wall_hi"])
    floor = hx(pal["floor"])
    beam = hx(pal["beam"])
    FLOOR_Y = 772

    # ---------------- wall: horizontal log planks
    plank_h = 56
    y = 56
    row = 0
    while y < FLOOR_Y + 10:
        base = mixc(wall, wall_hi, float(rng.uniform(0.0, 0.55)))
        y1 = min(FLOOR_Y, y + plank_h)
        R(d, 0, y, W, y1, base)
        R(d, 0, y, W, y + 2, shade(base, 1.18))
        R(d, 0, y1 - 3, W, y1, shade(base, 0.55))
        # occasional knots + grain lines
        for _ in range(3):
            kx = float(rng.uniform(0, W))
            ky = float(rng.uniform(y + 10, y1 - 8))
            d.ellipse([(kx - 9) * S, (ky - 3.5) * S, (kx + 9) * S, (ky + 3.5) * S],
                      fill=shade(base, 0.72))
        for _ in range(2):
            gx0 = float(rng.uniform(0, W - 260))
            gy = float(rng.uniform(y + 8, y1 - 8))
            d.line([(gx0 * S, gy * S), ((gx0 + rng.uniform(80, 260)) * S, (gy + rng.uniform(-2, 2)) * S)],
                   fill=alpha(shade(base, 0.8), 90), width=2)
        y += plank_h
        row += 1

    # ceiling band + beams
    R(d, 0, 0, W, 58, beam)
    R(d, 0, 54, W, 62, shade(beam, 0.55))
    for bx in (110, 620, 1130, 1640):
        R(d, bx, 0, bx + 46, 58, shade(beam, 1.12))
        R(d, bx + 40, 0, bx + 46, 58, shade(beam, 0.6))
    # vertical corner posts
    for bx in (0, W - 44):
        R(d, bx, 0, bx + 44, FLOOR_Y, shade(beam, 0.95))
        R(d, bx + 38, 0, bx + 44, FLOOR_Y, shade(beam, 0.55))

    # ---------------- floor: perspective planks
    vx, vy = W * 0.5, 620.0
    bottom = 1120.0
    xs_bot = list(np.arange(-900, W + 900, 168))
    for i in range(len(xs_bot) - 1):
        xa, xb = xs_bot[i], xs_bot[i + 1]
        col = floor if i % 2 == 0 else shade(floor, 0.88)
        col = mixc(col, shade(floor, 1.25), float(rng.uniform(0, 0.35)))
        # project from vanishing point
        def proj(xb_, y_):
            t = (y_ - vy) / (bottom - vy)
            return vx + (xb_ - vx) * t
        pts = [(proj(xa, FLOOR_Y), FLOOR_Y), (proj(xb, FLOOR_Y), FLOOR_Y),
               (proj(xb, bottom), bottom), (proj(xa, bottom), bottom)]
        P(d, pts, col)
        d.line([(proj(xa, FLOOR_Y) * S, FLOOR_Y * S), (proj(xa, bottom) * S, bottom * S)],
               fill=shade(floor, 0.5), width=3)
    for sy in (836, 926, 1040):
        d.line([(0, sy * S), (W * S, sy * S)], fill=alpha(shade(floor, 0.55), 150), width=3)
    # wall/floor junction + baseboard
    R(d, 0, FLOOR_Y - 26, W, FLOOR_Y, shade(beam, 1.05))
    R(d, 0, FLOOR_Y - 4, W, FLOOR_Y + 4, shade(beam, 0.45))

    # ---------------- window outside view
    wx0, wy0, wx1, wy1 = spec.window_x0, spec.window_y0, spec.window_x1, spec.window_y1
    view = render_outside(int((wx1 - wx0) * S), int((wy1 - wy0) * S), spec, np.random.default_rng(spec.seed + 7))
    im.alpha_composite(view.convert("RGBA"), (int(wx0 * S), int(wy0 * S)))
    d = ImageDraw.Draw(im, "RGBA")

    # window frame + mullions
    frame = shade(beam, 1.25)
    frame_hi = shade(frame, 1.28)
    frame_lo = shade(frame, 0.62)
    ft = 26
    R(d, wx0, wy0, wx1, wy0 + ft, frame)            # top
    R(d, wx0, wy1 - ft, wx1, wy1, frame)            # bottom
    R(d, wx0, wy0, wx0 + ft, wy1, frame)            # left
    R(d, wx1 - ft, wy0, wx1, wy1, frame)            # right
    R(d, wx0, wy0, wx1, wy0 + 4, frame_hi)
    R(d, wx0, wy0, wx0 + 4, wy1, frame_hi)
    R(d, wx0, wy1 - 4, wx1, wy1, frame_lo)
    R(d, wx1 - 4, wy0, wx1, wy1, frame_lo)
    if spec.window_style == "panoramic":
        for mx in (874, 1346):
            R(d, mx - 11, wy0, mx + 11, wy1, frame)
            R(d, mx - 11, wy0, mx - 7, wy1, frame_hi)
            R(d, mx + 7, wy0, mx + 11, wy1, frame_lo)
    else:
        # central post + horizontal transom
        R(d, 774 - 10, wy0, 774 + 10, wy1, frame)
        R(d, wx0, 332, wx1, 350, frame)
        R(d, wx0, 332, wx1, 336, frame_hi)
    # sill
    R(d, wx0 - 34, wy1 - 2, wx1 + 34, wy1 + 26, shade(frame, 1.05))
    R(d, wx0 - 34, wy1 - 2, wx1 + 34, wy1 + 4, frame_hi)
    R(d, wx0 - 34, wy1 + 20, wx1 + 34, wy1 + 26, frame_lo)

    # frost / condensation in the corners of the glass
    frost = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    fd = ImageDraw.Draw(frost)
    for (px0, py0, px1, py1) in spec.panes:
        for (cxx, cyy) in ((px0, py0), (px1, py0), (px0, py1), (px1, py1)):
            rr = 46
            fd.ellipse([(cxx - rr) * S, (cyy - rr) * S, (cxx + rr) * S, (cyy + rr) * S],
                       fill=(225, 236, 250, 60))
    frost = frost.filter(ImageFilter.GaussianBlur(22 * S / 2))
    im.alpha_composite(frost)
    d = ImageDraw.Draw(im, "RGBA")

    # ---------------- curtains (optional)
    if spec.has_curtains:
        ccol = hx(pal["curtain"])
        for side in ("left", "right"):
            if side == "left":
                cx0, cx1 = wx0 - 30, wx0 + 74
            else:
                cx0, cx1 = wx1 - 74, wx1 + 30
            R(d, cx0, wy0 - 26, cx1, wy1 + 120, ccol)
            # vertical folds
            nf = 5
            for k in range(nf):
                fx = cx0 + (cx1 - cx0) * (k + 0.5) / nf
                col = shade(ccol, 1.12 if k % 2 == 0 else 0.78)
                d.line([(fx * S, (wy0 - 26) * S), (fx * S, (wy1 + 120) * S)], fill=alpha(col, 150), width=int(13 * S))
            R(d, cx0, wy1 + 112, cx1, wy1 + 126, shade(ccol, 0.7))
        # curtain rod
        R(d, wx0 - 56, wy0 - 34, wx1 + 56, wy0 - 26, shade(beam, 1.35))
        for ex_ in (wx0 - 64, wx1 + 50):
            E(d, ex_, wy0 - 42, ex_ + 16, wy0 - 18, shade(beam, 1.5))

    # ---------------- fireplace (left side; canvas may be mirrored at the end)
    stone_cols = [(120, 112, 104), (102, 94, 88), (134, 124, 112), (90, 84, 80), (112, 98, 86)]
    # chimney breast
    d.rectangle([70 * S, 62 * S, 430 * S, 852 * S], fill=(30, 24, 20, 255))
    sy = 66
    while sy < 848:
        sh_ = int(rng.uniform(44, 58))
        sx = 72
        while sx < 428:
            sw = int(rng.uniform(58, 104))
            x1 = 428 if (428 - sx) < 118 else min(428, sx + sw)
            col = stone_cols[int(rng.integers(0, len(stone_cols)))]
            col = shade((*col, 255), float(rng.uniform(0.85, 1.1)))
            rr = int(min(10, (x1 - sx) * 0.18))
            RR(d, sx + 2, sy + 2, x1 - 2, sy + sh_ - 2, rr, col)
            if x1 - sx > 16:
                R(d, sx + 6, sy + 4, x1 - 6, sy + 7, shade(col, 1.18))
                R(d, sx + 6, sy + sh_ - 8, x1 - 6, sy + sh_ - 4, shade(col, 0.72))
            sx = x1
        sy += sh_
    # mantel shelf
    R(d, 44, 210, 456, 252, shade(beam, 1.22))
    R(d, 44, 210, 456, 218, shade(beam, 1.55))
    R(d, 44, 244, 456, 252, shade(beam, 0.6))
    R(d, 82, 252, 112, 286, shade(beam, 0.9))
    R(d, 388, 252, 418, 286, shade(beam, 0.9))

    # firebox surround arch
    fx0, fy0, fx1, fy1 = spec.fire_rect
    RR(d, fx0 - 26, fy0 - 30, fx1 + 26, fy1 + 14, 46, (58, 40, 30, 255))
    d.rectangle([(fx0 - 22) * S, (fy1 - 40) * S, (fx1 + 22) * S, (fy1 + 12) * S], fill=(58, 40, 30, 255))
    # opening: dark gradient
    RR(d, fx0, fy0, fx1, fy1 + 10, 40, (22, 12, 8, 255))
    d.rectangle([fx0 * S, fy0 + 60 * S, fx1 * S, (fy1 + 10) * S], fill=(22, 12, 8, 255))
    RR(d, fx0 + 8, fy0 + 8, fx1 - 8, fy1 + 2, 34, (10, 6, 5, 255))
    d.rectangle([(fx0 + 8) * S, (fy0 + 60) * S, (fx1 - 8) * S, (fy1 + 2) * S], fill=(10, 6, 5, 255))
    # inner brick arch glow
    for k in range(3):
        RR(d, fx0 - 22 + k * 5, fy0 - 26 + k * 5, fx1 + 22 - k * 5, fy1 + 8 - k * 3, 42 - k * 3,
           shade((92, 52, 34, 255), 0.85 + k * 0.2))
    RR(d, fx0, fy0, fx1, fy1 + 10, 40, (20, 11, 7, 255))
    d.rectangle([fx0 * S, fy0 + 60 * S, fx1 * S, (fy1 + 10) * S], fill=(20, 11, 7, 255))
    RR(d, fx0 + 6, fy0 + 6, fx1 - 6, fy1 + 4, 32, (9, 5, 4, 255))

    # logs + embers
    ember_y = fy1 - 22
    for i in range(5):
        ex_ = fx0 + 40 + i * 30 + rng.uniform(-6, 6)
        E(d, ex_ - 26, ember_y - 12 + rng.uniform(-4, 4), ex_ + 26, ember_y + 12 + rng.uniform(-4, 4),
          (150 + i * 16, 52 + i * 6, 12, 255))
    for (lx0, ly0, lx1, ly1, col) in [
        (fx0 + 26, fy1 - 56, fx1 - 40, fy1 - 26, (74, 44, 26)),
        (fx0 + 44, fy1 - 42, fx1 - 22, fy1 - 14, (58, 34, 20)),
    ]:
        L(d, [(lx0, ly0 + 8), (lx1, ly0 - 2)], (46, 28, 18, 255), 22)
        L(d, [(lx0, ly0 + 4), (lx1, ly0 - 6)], (*col, 255), 12)
        L(d, [(lx0 + 10, ly0 - 2), (lx1 - 10, ly0 - 12)], (132, 74, 38, 255), 3)
    # glowing ember bed
    E(d, fx0 + 26, fy1 - 30, fx1 - 26, fy1 + 6, (210, 88, 22, 210))
    E(d, fx0 + 60, fy1 - 24, fx1 - 60, fy1 + 2, (255, 168, 62, 230))
    for _ in range(18):
        ex_ = float(rng.uniform(fx0 + 34, fx1 - 34))
        ey_ = float(rng.uniform(fy1 - 22, fy1 + 2))
        rr = float(rng.uniform(1.5, 4.0))
        E(d, ex_ - rr, ey_ - rr, ex_ + rr, ey_ + rr, (255, int(rng.uniform(170, 235)), 90, 230))

    # static base of the flames (the animation layer adds live flickering tongues on top)
    def _flame(cx_, by_, w_, h_, col):
        pts = []
        for i in range(15):                       # left side rising to the tip
            s = i / 14.0
            pts.append((cx_ - w_ * 0.5 * (1 - s) ** 0.75 - math.sin(s * math.pi) * w_ * 0.16,
                        by_ - h_ * s))
        for i in range(14, -1, -1):               # right side coming back down
            s = i / 14.0
            pts.append((cx_ + w_ * 0.5 * (1 - s) ** 0.75 + math.sin(s * math.pi) * w_ * 0.16 * 0.4,
                        by_ - h_ * s))
        d.polygon([(x * S, y * S) for x, y in pts], fill=col)

    fxc = (fx0 + fx1) / 2.0
    fby = fy1 - 14
    _flame(fxc, fby, 170, 150, (255, 104, 18, 210))
    _flame(fxc - 42, fby, 92, 104, (255, 128, 26, 220))
    _flame(fxc + 46, fby, 84, 96, (255, 118, 22, 220))
    _flame(fxc - 8, fby, 108, 126, (255, 176, 46, 230))
    _flame(fxc + 10, fby, 74, 146, (255, 158, 36, 230))
    _flame(fxc - 2, fby, 58, 92, (255, 224, 116, 235))
    _flame(fxc + 4, fby, 34, 62, (255, 242, 186, 240))
    for _ in range(14):
        sx_ = fxc + float(rng.uniform(-70, 70))
        sy_ = fby - float(rng.uniform(40, 180))
        rr = float(rng.uniform(0.9, 2.2))
        E(d, sx_ - rr, sy_ - rr, sx_ + rr, sy_ + rr, (255, 196, 92, 220))

    # hearth slab + inner glow spill under mantel
    RR(d, 36, 842, 464, 884, 10, (112, 104, 96, 255))
    R(d, 40, 842, 460, 848, (150, 140, 128, 255))
    R(d, 40, 874, 460, 884, (64, 58, 54, 255))

    # mantel decor: candles, frame, mason jar, tiny stones
    candle_pts = []
    for cx_, chh, cw_ in ((96, 44, 14), (122, 60, 16), (150, 34, 12)):
        R(d, cx_, 210 - chh, cx_ + cw_, 210, (236, 224, 198, 255))
        R(d, cx_ + cw_ - 3, 210 - chh, cx_ + cw_, 210, (196, 184, 160, 255))
        E(d, cx_ + 2, 202 - chh, cx_ + cw_ - 2, 214 - chh, (255, 196, 98, 255))
        candle_pts.append((cx_ + cw_ / 2, 205 - chh))
    # small framed picture
    R(d, 190, 146, 292, 210, (48, 32, 20, 255))
    R(d, 198, 154, 284, 202, (38, 54, 82, 255))
    P(d, [(198, 202), (226, 166), (252, 190), (268, 174), (284, 202)], (206, 216, 232, 255))
    E(d, 256, 160, 272, 176, (240, 236, 215, 255))
    # mason jar with fairy light
    RR(d, 322, 168, 362, 210, 8, (120, 150, 170, 120))
    R(d, 328, 160, 356, 170, (150, 140, 120, 255))
    E(d, 334, 180, 350, 200, (255, 210, 120, 220))
    candle_pts.append((342, 190))
    # greenery on mantel
    for k in range(10):
        gx_ = 376 + k * 8.5
        gy_ = 204 + float(rng.uniform(-6, 4))
        rr = float(rng.uniform(7, 13))
        E(d, gx_ - rr, gy_ - rr * 0.8, gx_ + rr, gy_ + rr * 0.8,
          (34, 70, 44, 255) if k % 2 == 0 else (46, 88, 54, 255))
    for k in range(5):
        bx_ = 380 + k * 17
        E(d, bx_ - 3, 198 + float(rng.uniform(-4, 4)) - 3, bx_ + 3, 198 + 3, (190, 40, 40, 255))
    # stockings on mantel (optional)
    if spec.has_stockings:
        for sx_ in (176, 236):
            P(d, [(sx_, 252), (sx_ + 34, 252), (sx_ + 38, 300), (sx_ + 20, 312), (sx_ + 2, 304)],
              (168, 52, 46, 255))
            R(d, sx_, 248, sx_ + 34, 262, (238, 232, 220, 255))

    # wreath (optional)
    if spec.has_wreath:
        wx_, wy_ = 250, 122
        for k in range(34):
            ang = 2 * math.pi * k / 34 + float(rng.uniform(-0.05, 0.05))
            rr = 58 + float(rng.uniform(-8, 8))
            px_, py_ = wx_ + math.cos(ang) * rr, wy_ + math.sin(ang) * rr * 0.95
            rr2 = float(rng.uniform(11, 17))
            E(d, px_ - rr2, py_ - rr2 * 0.8, px_ + rr2, py_ + rr2 * 0.8,
              (32, 68, 42, 255) if k % 3 else (48, 92, 56, 255))
        for k in range(9):
            ang = 2 * math.pi * k / 9 + 0.4
            px_, py_ = wx_ + math.cos(ang) * 58, wy_ + math.sin(ang) * 55
            E(d, px_ - 4.5, py_ - 4.5, px_ + 4.5, py_ + 4.5, (196, 42, 42, 255))
            E(d, px_ - 2, py_ - 3, px_ - 0.5, py_ - 1.5, (255, 180, 170, 200))
        # bow
        P(d, [(wx_ - 6, wy_ + 50), (wx_ - 40, wy_ + 30), (wx_ - 34, wy_ + 66)], (168, 38, 38, 255))
        P(d, [(wx_ + 6, wy_ + 50), (wx_ + 40, wy_ + 30), (wx_ + 34, wy_ + 66)], (168, 38, 38, 255))
        E(d, wx_ - 10, wy_ + 42, wx_ + 10, wy_ + 62, (142, 30, 30, 255))

    # ---------------- right wall decor for twin window (shelf + art)
    if spec.window_style == "twin":
        if spec.has_art:
            R(d, 1452, 152, 1768, 408, (46, 30, 18, 255))
            R(d, 1468, 168, 1752, 392, (26, 38, 64, 255))
            P(d, [(1468, 392), (1520, 292), (1580, 352), (1636, 286), (1704, 356), (1752, 320), (1752, 392)],
              (58, 82, 122, 255))
            P(d, [(1468, 392), (1520, 292), (1544, 320), (1520, 352), (1500, 392)], (200, 214, 236, 255))
            P(d, [(1580, 352), (1636, 286), (1668, 322), (1640, 336), (1608, 372)], (200, 214, 236, 255))
            E(d, 1680, 196, 1716, 232, (242, 238, 218, 255))
            R(d, 1468, 386, 1752, 392, (200, 214, 236, 255))
        if spec.has_shelf:
            R(d, 1440, 500, 1800, 520, shade(beam, 1.3))
            R(d, 1440, 500, 1800, 505, shade(beam, 1.6))
            for bx_ in (1470, 1520, 1790):
                pass
            # books
            bx_ = 1470
            for k in range(7):
                bw_ = float(rng.uniform(16, 26))
                bh_ = float(rng.uniform(56, 88))
                col = [(120, 42, 38), (46, 70, 96), (196, 160, 98), (60, 88, 64), (150, 90, 50),
                       (88, 60, 100), (166, 60, 52)][k]
                R(d, bx_, 500 - bh_, bx_ + bw_, 500, (*col, 255))
                R(d, bx_ + 2, 500 - bh_ + 8, bx_ + bw_ - 2, 500 - bh_ + 12, (230, 220, 190, 180))
                bx_ += bw_ + 1
            # small plant pot
            P(d, [(1690, 500), (1730, 500), (1722, 470), (1698, 470)], (150, 86, 54, 255))
            for a in np.linspace(-1.2, 1.2, 7):
                L(d, [(1710, 470), (1710 + math.sin(a) * 30, 470 - math.cos(a) * 42)], (44, 88, 54, 255), 5)
        # candles on shelf right
        candle_pts.append((1690, 470))

    # ---------------- garland / string lights across window top
    gl0 = (wx0 - 6, wy0 - 12)
    gl1 = (wx1 + 6, wy0 - 12)
    gpts = curve_pts(gl0, gl1, sag=34, n=24)
    L(d, gpts, (28, 50, 34, 255), 3)
    lights = []
    nb = 22
    for i in range(nb):
        s_ = (i + 0.5) / nb
        bx_ = gl0[0] + (gl1[0] - gl0[0]) * s_
        by_ = gl0[1] + 34 * math.sin(math.pi * s_) + 10
        lights.append((bx_, by_))
        # little green sprig + wire drop
        d.line([(bx_ * S, by_ * S), (bx_ * S, (by_ + 9) * S)], fill=(30, 48, 34, 255), width=3)
        E(d, bx_ - 4, by_ + 5, bx_ + 4, by_ + 13, (44, 84, 50, 255))
        E(d, bx_ - 3, by_ + 10, bx_ + 3, by_ + 16, (255, 214, 132, 255))

    # ---------------- rug
    rug = hx(pal["rug"])
    acc = hx(pal["rug_accent"])
    rug_pts = [(520, 816), (990, 816), (1160, 1078), (420, 1078)]
    P(d, rug_pts, rug)
    # border
    P(d, [(540, 828), (970, 828), (1122, 1066), (450, 1066)], shade(rug, 0.72))
    P(d, [(560, 842), (950, 842), (1086, 1052), (486, 1052)], shade(rug, 1.08))
    # motifs
    for (mx_, my_, ms_) in ((690, 910, 40), (720, 1000, 46)):
        P(d, [(mx_, my_ - ms_), (mx_ + ms_ * 1.25, my_), (mx_, my_ + ms_), (mx_ - ms_ * 1.25, my_)], acc)
        P(d, [(mx_, my_ - ms_ * 0.5), (mx_ + ms_ * 0.62, my_), (mx_, my_ + ms_ * 0.5), (mx_ - ms_ * 0.62, my_)], shade(rug, 0.8))
    L(d, [(490, 1056), (1082, 1056)], alpha(acc, 130), 4)
    L(d, [(564, 846), (946, 846)], alpha(acc, 130), 4)

    # ---------------- bed (right foreground)
    duvet = hx(pal["duvet"])
    pillow = hx(pal["pillow"])
    throw = hx(pal["throw"])
    pacc = hx(pal["pillow_accent"])
    # floor shadow under bed
    sh = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sh)
    sd.ellipse([(820) * S, (1014) * S, (1990) * S, (1132) * S], fill=(0, 0, 0, 160))
    sh = sh.filter(ImageFilter.GaussianBlur(26 * S / 2))
    im.alpha_composite(sh)
    d = ImageDraw.Draw(im, "RGBA")
    # headboard
    hb = shade(beam, 1.15)
    RR(d, 872, 628, 1940, 812, 18, hb)
    R(d, 872, 628, 1940, 648, shade(hb, 1.35))
    for px_ in range(900, 1940, 116):
        R(d, px_, 652, px_ + 6, 806, shade(hb, 0.8))
    R(d, 872, 796, 1940, 812, shade(hb, 0.62))
    # pillows
    def draw_pillow(x0, y0, x1, y1, col, acc_col=None):
        y1 = int(y1)
        RR(d, x0, y0, x1, y1, 34, col)
        RR(d, x0 + 6, y0 + 6, x1 - 6, y0 + (y1 - y0) * 0.55, 26, shade(col, 1.08))
        RR(d, x0 + 4, y1 - 26, x1 - 4, y1 - 2, 18, shade(col, 0.8))
        # seam lines
        L(d, [(x0 + 20, y1 - 8), (x1 - 20, y1 - 8)], alpha(shade(col, 0.62), 160), 3)
        if acc_col is not None:
            # accent stripe
            sx0, sx1 = x0 + 26, x1 - 26
            for k in range(3):
                yy_ = y0 + 26 + k * 12
                L(d, [(sx0, yy_), (sx1, yy_)], alpha(acc_col, 170), 4)
    draw_pillow(1000, 668, 1284, 800, pillow)
    draw_pillow(1300, 662, 1586, 798, pillow)
    draw_pillow(1136, 716, 1336, 818, pacc)
    # mattress + duvet drape
    duvet_pts = [(882, 802), (1940, 760), (1940, 1120), (768, 1120)]
    P(d, duvet_pts, duvet)
    # quilted stitch texture (faint diamonds) clipped to the duvet
    tex = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    td = ImageDraw.Draw(tex)
    for k in range(-16, 26):
        x0_ = k * 150
        td.line([(x0_ * S, 740 * S), ((x0_ + 360) * S, 1120 * S)], fill=(48, 36, 24, 26), width=int(3 * S))
        td.line([((x0_ + 360) * S, 740 * S), (x0_ * S, 1120 * S)], fill=(48, 36, 24, 26), width=int(3 * S))
    tmask = Image.new("L", (cw, ch), 0)
    ImageDraw.Draw(tmask).polygon([(x * S, y * S) for x, y in duvet_pts], fill=255)
    tex.putalpha(ImageChops.multiply(tex.getchannel("A"), tmask))
    im.alpha_composite(tex)
    d = ImageDraw.Draw(im, "RGBA")
    # rolled top edge of duvet
    top_pts = [(882, 802), (1940, 760), (1940, 812), (894, 854)]
    P(d, top_pts, shade(duvet, 1.10))
    L(d, [(882, 802), (1940, 760)], shade(duvet, 0.68), 4)
    L(d, [(894, 854), (1940, 812)], alpha(shade(duvet, 0.6), 200), 4)
    # soft folds on the duvet (shaded wavy bands)
    fold = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    fd = ImageDraw.Draw(fold)
    for k in range(6):
        fx = 880 + k * 185 + float(rng.uniform(-40, 40))
        top_y = 846 - (fx - 880) * 0.035 + float(rng.uniform(-10, 10))
        pts = [(fx, top_y), (fx + 34, top_y + 130), (fx + 70 + float(rng.uniform(-24, 24)), 1120)]
        fd.line([(x * S, y * S) for x, y in pts], fill=(20, 12, 8, 46), width=int(26 * S))
        fd.line([((x + 26) * S, y * S) for x, y in pts], fill=(255, 250, 238, 36), width=int(16 * S))
    fold = fold.filter(ImageFilter.GaussianBlur(11 * S / 2))
    im.alpha_composite(fold)
    # keep folds inside duvet: repaint nothing needed (close enough, subtle)
    d = ImageDraw.Draw(im, "RGBA")
    # throw blanket across the foot of the bed
    thr = [(1072, 812), (1372, 802), (1410, 1120), (1040, 1120)]
    P(d, thr, throw)
    P(d, [(1072, 812), (1372, 802), (1378, 832), (1076, 844)], shade(throw, 1.18))
    for k in range(5):
        yy_ = 856 + k * 44
        t_ = (yy_ - 806) / 314.0
        L(d, [(1064 + 14 * t_, yy_), (1364 + 38 * t_, yy_ - 6)], alpha(shade(throw, 0.7), 150), 5)
    L(d, [(1072, 812), (1040, 1120)], shade(throw, 0.66), 4)
    L(d, [(1372, 802), (1410, 1120)], shade(throw, 0.66), 4)
    for k in range(17):
        fx = 1046 + k * 21
        L(d, [(fx, 1116), (fx + 3, 1134)], shade(throw, 1.2), 3)

    # sleeper cat (optional)
    if spec.has_cat:
        cx_, cy_ = 1640, 700
        col = (200, 152, 98, 255) if rng.random() < 0.5 else (120, 112, 106, 255)
        E(d, cx_ - 70, cy_ - 34, cx_ + 70, cy_ + 40, col)
        E(d, cx_ - 34, cy_ - 56, cx_ + 34, cy_ + 6, shade(col, 1.12))
        P(d, [(cx_ - 30, cy_ - 42), (cx_ - 22, cy_ - 70), (cx_ - 6, cy_ - 48)], col)
        P(d, [(cx_ + 30, cy_ - 42), (cx_ + 22, cy_ - 70), (cx_ + 6, cy_ - 48)], col)
        L(d, [(cx_ - 70, cy_ + 16), (cx_ - 100, cy_ + 2), (cx_ - 92, cy_ - 24)], col, 16)
        L(d, [(cx_ - 20, cy_ - 30), (cx_ - 6, cy_ - 26)], (60, 44, 34, 255), 3)
        L(d, [(cx_ + 20, cy_ - 30), (cx_ + 6, cy_ - 26)], (60, 44, 34, 255), 3)

    # ---------------- nightstand + lamp
    # nightstand left of the bed, in front of the wall
    ns = shade(beam, 1.05)
    RR(d, 668, 704, 820, 874, 8, ns)
    R(d, 660, 696, 828, 712, shade(ns, 1.3))
    R(d, 668, 704, 820, 710, shade(ns, 0.6))
    R(d, 690, 742, 798, 744, shade(ns, 0.66))
    RR(d, 686, 730, 802, 790, 6, shade(ns, 1.1))
    E(d, 736, 754, 752, 770, (206, 176, 110, 255))
    R(d, 690, 800, 798, 802, shade(ns, 0.66))
    RR(d, 686, 812, 802, 860, 6, shade(ns, 1.05))
    E(d, 736, 830, 752, 846, (206, 176, 110, 255))
    # lamp
    lx = 744
    R(d, lx - 8, 660, lx + 8, 698, (86, 70, 52, 255))
    E(d, lx - 34, 688, lx + 34, 702, (70, 56, 40, 255))
    P(d, [(lx - 40, 660), (lx + 40, 660), (lx + 26, 566), (lx - 26, 566)], (212, 184, 134, 255))
    P(d, [(lx - 26, 660), (lx + 26, 660), (lx + 16, 600), (lx - 16, 600)], (236, 208, 156, 255))
    E(d, lx - 12, 560, lx + 12, 592, (255, 240, 200, 170))
    lamp_xy = (lx, 612)

    # ---------------- downsample and grade
    out = im.resize((W, H), Image.LANCZOS).convert("RGB")
    arr = np.asarray(out).astype(np.float32) / 255.0
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # warm ambient glow from the fireplace (static part; animation adds flicker)
    fcx, fcy = (fx0 + fx1) / 2.0, (fy0 + fy1) / 2.0 - 30.0
    dist2 = (xx - fcx) ** 2 + (yy - fcy) ** 2
    g1 = np.exp(-dist2 / (2 * 380.0 ** 2)) * 0.24
    g2 = np.exp(-dist2 / (2 * 720.0 ** 2)) * 0.10
    glow = (g1 + g2)[..., None] * np.array([1.0, 0.50, 0.19], dtype=np.float32)
    arr = arr + glow * (0.55 + 0.45 * arr)  # screen-ish add
    # lamp warm glow
    lx, ly = lamp_xy
    d2 = (xx - lx) ** 2 + (yy - ly) ** 2
    lglow = np.exp(-d2 / (2 * 105.0 ** 2)) * 0.13 + np.exp(-d2 / (2 * 280.0 ** 2)) * 0.045
    arr = arr + lglow[..., None] * np.array([1.0, 0.74, 0.40], dtype=np.float32)

    # cool window light spill onto floor / bed edge
    spill = np.zeros((H, W), dtype=np.float32)
    spill[int(wy1):int(H), int(wx0 * 0.7):int(wx1 * 1.05)] = 1.0
    spill = np.asarray(Image.fromarray((spill * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(70))).astype(np.float32) / 255.0
    arr = arr + spill[..., None] * np.array([0.28, 0.44, 0.70], dtype=np.float32) * 0.11

    # ambient occlusion: ceiling / floor edges + corners
    top_dark = np.clip((150.0 - yy) / 150.0, 0, 1) ** 1.5 * 0.30
    bot_dark = np.clip((yy - 980.0) / 100.0, 0, 1) * 0.34
    r2 = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
    vig0 = 0.86 + 0.14 * np.clip(1.0 - (r2 / 2.0) * 0.9, 0, 1)
    arr = arr * ((1.0 - top_dark) * (1.0 - bot_dark) * vig0)[..., None]

    # global moody grade: soft contrast + saturation lift, slightly darker
    arr = np.clip(arr * 0.94, 0, 1)
    arr = arr ** 1.10
    mean = arr.mean(axis=2, keepdims=True)
    arr = np.clip(mean + (arr - mean) * 1.16, 0, 1)
    # soft bloom on bright sources (fire, lamps, fairy lights, moon)
    bright = np.clip((arr.max(axis=2) - 0.88) / 0.12, 0, 1)[..., None] * arr
    bloom = np.stack([gaussian_filter(bright[..., c], 14.0) for c in range(3)], axis=-1)
    arr = np.clip(arr + bloom * 0.55, 0, 1)
    # fine film grain for a photographic feel
    grng = np.random.default_rng(spec.seed + 55)
    arr = np.clip(arr + grng.normal(0.0, 0.007, (H, W, 1)).astype(np.float32), 0, 1)
    img_out = Image.fromarray((arr * 255 + 0.5).astype(np.uint8), "RGB")

    # mirror if needed (flip image + all x-coordinates)
    regions = {
        "panes": list(spec.panes),
        "fire_rect": list(spec.fire_rect),
        "lamp": [lx, ly],
        "lights": lights,
        "candles": candle_pts,
    }
    if spec.mirrored:
        img_out = img_out.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        regions["panes"] = [(W - x1, y0, W - x0, y1) for (x0, y0, x1, y1) in regions["panes"]]
        fx0_, fy0_, fx1_, fy1_ = regions["fire_rect"]
        regions["fire_rect"] = [W - fx1_, fy0_, W - fx0_, fy1_]
        regions["lamp"] = [W - lx, ly]
        regions["lights"] = [(W - x, y) for (x, y) in regions["lights"]]
        regions["candles"] = [(W - x, y) for (x, y) in regions["candles"]]
    return img_out, regions


if __name__ == "__main__":
    import sys
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 124993
    spec = make_spec(1, 0, seed)
    print("spec:", spec.palette["name"], spec.window_style, "mirrored" if spec.mirrored else "normal")
    img, regions = paint_scene(spec)
    img.save(f"/tmp/opencode/paint_{seed}.jpg", quality=92)
    print("regions:", regions)
