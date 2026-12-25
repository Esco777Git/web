#!/usr/bin/env python3
"""
black_hole.py - a black hole that swallows its own source code.

Renders a 15-second, perfectly looping vertical video (1440x2560, 60 fps) and
pipes it to ffmpeg as H.264 / yuv420p.

    python black_hole.py                 full render  -> black_hole.mp4
    python black_hole.py --preview       540x960, 15 fps -> black_hole_preview.mp4
    python black_hole.py --no-code       hide the code editor overlay
    python black_hole.py --still 7       save the frame at t = 7 s as a PNG

Needs:  pip install numpy pillow     (plus imageio-ffmpeg if ffmpeg is missing)

How it works
    * Every frame is a pure function of its time t. All randomness comes from
      one fixed seed, so frames can be rendered in any order by any process.
    * Light bending is real: null geodesics around a Schwarzschild black hole
      are integrated once into a table. The glowing gas looks the table up per
      pixel, and every glyph looks it up backwards to find where it appears.
      That is what lifts the far side of the disk up over the top.
    * Colours are added in linear HDR, bloomed, tone-mapped, then dithered
      before going to 8 bits, so dark gradients do not band.
"""

import argparse
import math
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor

# One thread per worker process: the pool already uses every core.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

try:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
except ImportError as exc:
    sys.exit(f"Missing package ({exc.name}). Run:  pip install numpy pillow")


# =============================================================================
# SETTINGS
# =============================================================================

# --- Output ------------------------------------------------------------------
WIDTH, HEIGHT, FPS = 1440, 2560, 60
PREVIEW_WIDTH, PREVIEW_HEIGHT, PREVIEW_FPS = 540, 960, 15
DURATION = 15.0
SEED = 20_15
CRF = 17
OUTPUT = "black_hole.mp4"
PREVIEW_OUTPUT = "black_hole_preview.mp4"

# --- Layout ------------------------------------------------------------------
# All positions and sizes below are in 1080x1920 layout units (the TikTok
# canvas) and are scaled to the output size, so preview and final match.
LAYOUT_WIDTH, LAYOUT_HEIGHT = 1080, 1920
SAFE_RIGHT, SAFE_BOTTOM = 120, 250            # covered by the TikTok interface
CENTER_X, CENTER_Y = 540, 960

HEADER_TEXT = "coded a black hole."
HEADER_HIGHLIGHT = (8, 18)                    # characters drawn in warm orange
HEADER_Y, HEADER_SIZE = 262, 70

PANEL_LEFT, PANEL_RIGHT = 190, 890
PANEL_TOP, PANEL_BOTTOM = 1425, 1665
PANEL_TITLE = "black_hole.py"
PANEL_BAR = 35                                # height of the title bar
CODE_SIZE, CODE_LINE_HEIGHT = 30, 37.5
CODE_X, GUTTER_X = 268, 226                   # first code column, line numbers

# --- Timeline (seconds) ------------------------------------------------------
HEADER_TYPE = (0.05, 0.62)
PANEL_IN = (0.25, 0.70)
STAR_COLLAPSE = (2.00, 2.30)
FLASH_TIME = 2.30
SHAKE_START = 6.0
CODE_RELEASE = (6.55, 9.70)                   # first / last character breaks off
HEADER_RELEASE = (9.15, 9.75)
FLIGHT_TIME = 1.15                            # break-off to event horizon
LAST_LINE = "# no return"
LAST_LINE_TYPE = (11.55, 12.35)
END_COLLAPSE = (14.0, 14.72)

# --- Code overlay: (type start, type end, [(text, colour name), ...]) --------
CODE_LINES = [
    (0.75, 1.50, [("from", "keyword"), (" universe ", "name"),
                  ("import", "keyword"), (" star", "name")]),
    (1.58, 2.00, [("star", "name"), (".", "punct"), ("collapse", "call"),
                  ("()", "punct")]),
    (2.70, 3.50, [("while", "keyword"), (" light", "name"), (": ", "punct"),
                  ("bend", "call"), ("(", "punct"), ("space", "name"),
                  (")", "punct")]),
    (4.00, 4.80, [("hole", "name"), (".", "punct"), ("swallow", "call"),
                  ("(", "punct"), ("everything", "name"), (")", "punct")]),
    (5.15, 5.80, [("hole", "name"), (".", "punct"), ("swallow", "call"),
                  ("(", "punct"), ("self", "self"), (")", "punct")]),
]
SYNTAX = {
    "keyword": (214, 140, 255), "name": (232, 238, 248),
    "call": (116, 178, 255), "punct": (140, 214, 236),
    "self": (255, 178, 84), "comment": (150, 172, 160),
    "number": (104, 118, 150), "title": (150, 162, 190),
    "cursor": (255, 176, 92), "white": (244, 247, 255),
    "warm": (255, 172, 96),
}

# --- Black hole --------------------------------------------------------------
# Radii are in units of the Schwarzschild radius r_s.
SHADOW_B = math.sqrt(27) / 2                  # apparent radius of the shadow
DISK_IN, DISK_OUT = 2.75, 8.6
DISK_SPIN = 1.55                              # rad/s at the inner edge
DISK_ELEVATION = 17.0                         # camera height above disk (deg)
DISK_ROLL = 13.0                              # tilt of the disk on screen (deg)
DISK_LIFE = 9.0                               # seconds to drift from edge to hole

GLYPHS = "01{}<>*+=/"
N_DISK_GLYPHS = 2600
N_STARS = 520

# Disk colour by radius: white-hot inside, orange, deep red outside (linear).
DISK_COLORS = [
    (2.6, (1.00, 0.90, 0.74), 7.0),
    (3.3, (1.00, 0.76, 0.46), 4.6),
    (4.2, (1.00, 0.42, 0.10), 2.7),
    (5.6, (1.00, 0.19, 0.030), 1.45),
    (7.0, (0.85, 0.075, 0.014), 0.80),
    (8.8, (0.55, 0.030, 0.008), 0.34),
]
GAS_LEVEL = 0.34                              # smooth gas under the glyphs
GLYPH_LEVEL = 1.15

# --- Look --------------------------------------------------------------------
BACKGROUND_CENTER = (9, 12, 25)               # sRGB, near black with some blue
BACKGROUND_EDGE = (4, 5, 12)
VIGNETTE = 0.42
DITHER = 0.7                                  # noise strength in 8-bit steps
BLOOM_WEIGHTS = (0.050, 0.050, 0.045, 0.036, 0.028, 0.020)  # fine -> wide

FONT_CANDIDATES = [
    "JetBrainsMono-Bold.ttf", "CascadiaMono.ttf", "CascadiaCode.ttf",
    "consolab.ttf", "consola.ttf",                              # Windows
    "SFNSMono.ttf", "Menlo.ttc", "Monaco.ttf",                  # macOS
    "DejaVuSansMono-Bold.ttf", "DejaVuSansMono.ttf",            # Linux
    "LiberationMono-Bold.ttf", "UbuntuMono-B.ttf", "NotoSansMono-Bold.ttf",
    "FreeMonoBold.ttf", "courbd.ttf", "cour.ttf", "Courier New.ttf",
]


# =============================================================================
# SMALL HELPERS
# =============================================================================

def smooth(a, b, x):
    """Smootherstep: 0 before a, 1 after b, no kink in speed at either end."""
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * u * (u * (u * 6 - 15) + 10)


def bump(x, center, width):
    """Bell curve of height 1."""
    return math.exp(-((x - center) / width) ** 2)


def to_linear(rgb):
    """sRGB 0-255 -> scene light that tone-maps back to exactly that colour."""
    c = np.clip(np.asarray(rgb, np.float32) / 255.0, 0, 0.985) ** 2.2
    return -np.log1p(-c)


def resize(img, width, height, method):
    """Resize an (h, w, 3) float image with Pillow's fast C code."""
    out = np.empty((height, width, 3), np.float32)
    for c in range(3):
        channel = Image.fromarray(np.ascontiguousarray(img[:, :, c]))
        out[:, :, c] = np.asarray(channel.resize((width, height), method))
    return out


def blur5(img):
    """Separable 5-tap binomial blur with clamped edges."""
    p = np.pad(img, ((2, 2), (0, 0), (0, 0)), mode="edge")
    img = (p[:-4] + p[4:] + 4 * (p[1:-3] + p[3:-1]) + 6 * p[2:-2]) / 16
    p = np.pad(img, ((0, 0), (2, 2), (0, 0)), mode="edge")
    return (p[:, :-4] + p[:, 4:] + 4 * (p[:, 1:-3] + p[:, 3:-1])
            + 6 * p[:, 2:-2]) / 16


def bilinear(table, row, col):
    """Sample a 2D table at fractional positions (clamped to its edges)."""
    row = np.clip(row, 0, table.shape[0] - 1.001)
    col = np.clip(col, 0, table.shape[1] - 1.001)
    r0, c0 = row.astype(np.int32), col.astype(np.int32)
    fr, fc = row - r0, col - c0
    flat, i = table.ravel(), r0 * table.shape[1] + c0
    n = table.shape[1]
    top = flat[i] * (1 - fc) + flat[i + 1] * fc
    bottom = flat[i + n] * (1 - fc) + flat[i + n + 1] * fc
    return top * (1 - fr) + bottom * fr


def load_font(size):
    """First available monospace font, on Windows, macOS or Linux."""
    for name in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)   # characters still sit on a fixed grid


# =============================================================================
# TIMELINE FUNCTIONS (all depend only on t)
# =============================================================================

def collapse_progress(t):
    """0 until 14 s, then accelerates to 1 when everything is one point."""
    a, b = END_COLLAPSE
    return min(max((t - a) / (b - a), 0.0), 1.0) ** 2.3


def hole_radius(t):
    """Schwarzschild radius in layout units, before the final collapse."""
    return float(36 * smooth(2.30, 3.90, t) + 5 * smooth(3.6, 6.2, t)
                 + 18 * smooth(6.0, 11.2, t))


def star_state(t):
    """(brightness, size) of the central star. Periodic over the loop."""
    pulse = 1 + 0.20 * math.sin(2 * math.pi * 12 * t / DURATION)
    if t < 8:
        c = float(smooth(*STAR_COLLAPSE, t))
        fade = 1 - float(smooth(FLASH_TIME, FLASH_TIME + 0.22, t))
        return pulse * (1 + 3 * c) * fade, 1 - 0.55 * c
    end = END_COLLAPSE[1]
    on = float(smooth(end - 0.20, end, t))
    return pulse * on * (1 + 2.4 * bump(t, end, 0.10)), 1.0


# =============================================================================
# GLYPH TEXTURES AND STAMPING
# =============================================================================

CURSOR = "\x01"      # special glyph: solid cursor block


class Atlas:
    """Characters rendered once at a given pixel size, one square cell each."""

    def __init__(self, size, chars, centered=False):
        self.size = size
        font = load_font(max(int(round(size)), 4))
        self.cell = int(size * 1.7) + 6
        self.index = {}
        self.reach = size * 0.72 + 1.5        # furthest ink from the centre
        self.advance = font.getlength("0")
        mid = self.cell / 2
        cells = []
        for ch in dict.fromkeys(chars):
            img = Image.new("L", (self.cell, self.cell), 0)
            draw = ImageDraw.Draw(img)
            if ch == CURSOR:
                draw.rectangle((mid - size * 0.26, mid - size * 0.52,
                                mid + size * 0.26, mid + size * 0.50), fill=255)
            elif centered:                    # centre the ink itself
                x0, y0, x1, y1 = draw.textbbox((0, 0), ch, font=font)
                draw.text((mid - (x0 + x1) / 2, mid - (y0 + y1) / 2), ch,
                          font=font, fill=255)
            else:                             # share one baseline
                draw.text((mid, mid + size * 0.35), ch, font=font, fill=255,
                          anchor="ms")
            self.index[ch] = len(cells)
            cells.append(np.asarray(img, np.float32) / 255)
        self.tex = np.stack(cells)

    def ids(self, chars):
        return np.array([self.index[c] for c in chars], np.int32)


class DotAtlas:
    """A single soft round dot, used for stars and light arcs."""

    def __init__(self):
        self.cell, self.sigma = 49, 7.0
        self.reach = 23.0
        ax = np.arange(self.cell) - self.cell / 2 + 0.5
        g = np.exp(-0.5 * (ax / self.sigma) ** 2)
        dot = np.outer(g, g).astype(np.float32)
        self.tex = np.clip(dot - 0.004, 0, None)[None]


class Stamper:
    """Collects transformed sprites, then adds them all to an image at once."""

    def __init__(self, width, height):
        self.w, self.h = width, height
        self.index, self.weight = [], []

    def add(self, atlas, glyph, x, y, matrix, color):
        """
        glyph (n,), x (n,), y (n,): which sprite and where its centre goes.
        matrix (n, 2, 2): sprite pixels -> screen pixels. color (n, 3): light.
        """
        det = matrix[:, 0, 0] * matrix[:, 1, 1] - matrix[:, 0, 1] * matrix[:, 1, 0]
        reach = (np.abs(matrix).sum(axis=2) * atlas.reach).max(axis=1) + 1
        ok = ((np.abs(det) > 1e-5) & (color.max(axis=1) > 1e-4)
              & (x > -reach) & (x < self.w + reach)
              & (y > -reach) & (y < self.h + reach))
        if not ok.any():
            return
        glyph, x, y, matrix, color, det, reach = (
            v[ok] for v in (glyph, x, y, matrix, color, det, reach))
        bucket = (np.ceil(reach / 3) * 3).astype(np.int32)
        for half in np.unique(bucket):        # sprites of similar size together
            sel = np.nonzero(bucket == half)[0]
            step = max(1, 1_500_000 // (2 * half + 1) ** 2)
            for k in range(0, len(sel), step):
                s = sel[k:k + step]
                self._add_batch(atlas, glyph[s], x[s], y[s], matrix[s],
                                color[s], det[s], int(half))

    def _add_batch(self, atlas, glyph, x, y, m, color, det, half):
        off = np.arange(-half, half + 1)
        px = np.rint(x).astype(np.int64)[:, None] + off
        py = np.rint(y).astype(np.int64)[:, None] + off
        dx = (px - x[:, None])[:, None, :]
        dy = (py - y[:, None])[:, :, None]
        d = det[:, None, None]
        mid = atlas.cell / 2 - 0.5
        # Inverse transform: which texture position lands on this pixel?
        tx = (m[:, 1, 1, None, None] * dx - m[:, 0, 1, None, None] * dy) / d + mid
        ty = (m[:, 0, 0, None, None] * dy - m[:, 1, 0, None, None] * dx) / d + mid
        inside = ((tx >= 0) & (tx < atlas.cell - 1.001)
                  & (ty >= 0) & (ty < atlas.cell - 1.001)
                  & ((px >= 0) & (px < self.w))[:, None, :]
                  & ((py >= 0) & (py < self.h))[:, :, None])
        n, r, c = np.nonzero(inside)
        if len(n) == 0:
            return
        tx, ty = tx[n, r, c], ty[n, r, c]
        ix, iy = tx.astype(np.int64), ty.astype(np.int64)
        fx, fy = tx - ix, ty - iy
        tex = atlas.tex.ravel()
        base = (glyph[n] * atlas.cell + iy) * atlas.cell + ix
        value = ((tex[base] * (1 - fx) + tex[base + 1] * fx) * (1 - fy)
                 + (tex[base + atlas.cell] * (1 - fx)
                    + tex[base + atlas.cell + 1] * fx) * fy)
        keep = value > 0.003
        n, value = n[keep], value[keep]
        self.index.append(py[n, r[keep]] * self.w + px[n, c[keep]])
        self.weight.append((value[:, None] * color[n]).astype(np.float32))

    def add_to(self, image):
        if not self.index:
            return
        index = np.concatenate(self.index)
        weight = np.concatenate(self.weight)
        for c in range(3):
            total = np.bincount(index, weight[:, c], self.w * self.h)
            image[:, :, c] += total.reshape(self.h, self.w).astype(np.float32)


def rotation(angle):
    """(n,) angles -> (n, 2, 2) rotation matrices."""
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


def stretch_along(angle, along, across):
    """Stretch by `along` in direction `angle` and by `across` sideways."""
    r = rotation(angle)
    scaled = r * np.stack([along, across], -1)[:, None, :]
    return scaled @ np.swapaxes(r, 1, 2)


# =============================================================================
# LIGHT BENDING
# =============================================================================

class Lensing:
    """
    Paths of light around a Schwarzschild black hole, in units of r_s.

    A ray that reaches the camera with impact parameter b sweeps an angle phi
    around the hole. With u = 1/r it obeys  u'' = 1.5 u^2 - u,  u(0) = 0,
    u'(0) = 1/b. Two tables come out of it:
        u_table[b, phi]   what a pixel sees  (gas, per pixel)
        b_table[r, phi]   where a thing at (r, phi) appears  (glyphs)
    """
    B_MAX, N_B, N_PHI = 60.0, 1500, 420
    R_MIN, R_MAX, N_R = 1.6, 34.0, 90

    def __init__(self):
        # Denser sampling at small b, where the bending is strong.
        self.b = self.B_MAX * np.linspace(0.02, 1, self.N_B) ** 2
        steps = 4
        h = 2 * math.pi / (self.N_PHI - 1) / steps
        u, v = np.zeros(self.N_B), 1 / self.b
        table = [u]
        for _ in range(self.N_PHI - 1):
            for _ in range(steps):            # classic RK4
                k1u, k1v = v, 1.5 * u * u - u
                u2, v2 = u + h / 2 * k1u, v + h / 2 * k1v
                k2u, k2v = v2, 1.5 * u2 * u2 - u2
                u3, v3 = u + h / 2 * k2u, v + h / 2 * k2v
                k3u, k3v = v3, 1.5 * u3 * u3 - u3
                u4, v4 = u + h * k3u, v + h * k3v
                k4u, k4v = v4, 1.5 * u4 * u4 - u4
                u = u + h / 6 * (k1u + 2 * k2u + 2 * k3u + k4u)
                v = v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
                fallen = u > 1.5              # swallowed: freeze it inside
                u, v = np.where(fallen, 1.5, u), np.where(fallen, 0.0, v)
            table.append(u)
        self.u_table = np.stack(table, axis=1).astype(np.float32)
        # Invert column by column: u falls steadily as b grows.
        self.r = np.geomspace(self.R_MIN, self.R_MAX, self.N_R)
        half = self.N_PHI // 2 + 1
        self.b_table = np.empty((self.N_R, half), np.float32)
        for j in range(half):
            column = np.minimum.accumulate(self.u_table[:, j])
            self.b_table[:, j] = np.interp(1 / self.r, column[::-1], self.b[::-1])

    def radius_seen(self, b, phi):
        """1/r of the point a ray with impact parameter b meets at angle phi."""
        row = (np.sqrt(b / self.B_MAX) - 0.02) / 0.98 * (self.N_B - 1)
        return bilinear(self.u_table, row, phi / (2 * math.pi) * (self.N_PHI - 1))

    def apparent_b(self, r, phi):
        """Apparent distance from the hole of a point at (r, phi)."""
        # Far away the exact table meets the weak-field lens equation.
        beta = r * np.sin(phi)
        behind = np.maximum(-r * np.cos(phi), 0)
        weak = 0.5 * (beta + np.sqrt(beta * beta + 8 * behind))
        row = (np.log(np.clip(r, self.R_MIN, self.R_MAX) / self.R_MIN)
               / math.log(self.R_MAX / self.R_MIN) * (self.N_R - 1))
        exact = bilinear(self.b_table, row, phi / (2 * math.pi) * (self.N_PHI - 1))
        w = smooth(15.0, 32.0, r)
        return exact * (1 - w) + weak * w


# =============================================================================
# RENDERER
# =============================================================================

class Renderer:
    """Holds everything that is constant over time; frame(t) does the rest."""

    def __init__(self, width, height, show_code):
        self.w, self.h, self.show_code = width, height, show_code
        self.s = width / LAYOUT_WIDTH                 # layout units -> pixels
        self.cx, self.cy = CENTER_X * self.s, CENTER_Y * self.s
        self.lens = Lensing()
        rng = np.random.default_rng(SEED)
        self._init_background(rng)
        self._init_stars(rng)
        self._init_disk(rng)
        self._init_text(rng)

    # ------------------------------------------------------------ static data

    def _init_background(self, rng):
        x = (np.arange(self.w, dtype=np.float32) + 0.5) / self.w * 2 - 1
        y = (np.arange(self.h, dtype=np.float32) + 0.5) / self.h * 2 - 1
        r2 = np.clip((x[None] ** 2 * 0.8 + y[:, None] ** 2) / 1.8, 0, 1)
        edge = (r2 * r2 * (3 - 2 * r2))[:, :, None]
        self.background = ((1 - edge) * to_linear(BACKGROUND_CENTER)
                           + edge * to_linear(BACKGROUND_EDGE)).astype(np.float32)
        self.vignette = (1 - VIGNETTE * edge).astype(np.float32)
        # Dither: faint noise, below one 8-bit step, that hides banding. Its
        # grain is about 2 px wide and differs per colour channel, so it also
        # survives H.264 and the half-resolution colour of yuv420p. The pattern
        # is the same in every frame, which keeps the file small.
        noise = rng.normal(size=(self.h, self.w, 3)).astype(np.float32)
        noise += np.roll(noise, 1, axis=0)
        noise += np.roll(noise, 1, axis=1)
        self.dither = DITHER * noise / noise.std() + 0.5

    def _init_stars(self, rng):
        n = N_STARS
        self.star_x = rng.uniform(-0.62, 0.62, n) * LAYOUT_WIDTH
        self.star_y = rng.uniform(-0.56, 0.56, n) * LAYOUT_HEIGHT
        # Keep the very centre clear for the main star.
        near = np.hypot(self.star_x, self.star_y) < 70
        self.star_x[near] += np.where(self.star_x[near] < 0, -110, 110)
        power = rng.random(n) ** 5
        self.star_light = 0.10 + 1.9 * power
        self.star_sigma = 0.85 + 1.15 * power
        tint = rng.random((n, 1))
        self.star_color = ((1 - tint) * np.array([0.62, 0.78, 1.0])
                           + tint * np.array([1.0, 0.88, 0.74]))
        # Whole numbers of cycles per loop, so the twinkle loops too.
        self.star_cycles = rng.integers(4, 18, n)
        self.star_phase = rng.uniform(0, 2 * math.pi, n)
        self.star_depth = rng.uniform(0.3, 1.0, n)
        self.dot = DotAtlas()

    def _init_disk(self, rng):
        n = N_DISK_GLYPHS
        # Steady inflow: each glyph drifts from the outer to the inner edge in
        # DISK_LIFE seconds, faded at both ends, then starts again outside.
        self.p_offset = rng.random(n)
        self.p_angle = rng.uniform(0, 2 * math.pi, n)
        self.p_height = rng.normal(0, 0.10, n)
        # Orbit angle along that path (integral of the Kepler speed).
        self.path_p = np.linspace(0, 1, 2000)
        speed = DISK_SPIN * (self._path_radius(self.path_p) / DISK_IN) ** -1.5
        self.path_angle = np.concatenate(
            [[0], np.cumsum((speed[1:] + speed[:-1]) / 2)]) * DISK_LIFE / 1999
        # First arrival: glyphs fall in from all around the sky.
        self.p_birth = 2.25 + 2.15 * rng.random(n) ** 1.2
        self.p_fall = rng.uniform(1.3, 2.1, n)
        self.p_start = rng.uniform(520, 1250, n)
        self.p_lift = rng.uniform(-0.9, 0.9, n)
        self.p_swirl = rng.uniform(1.6, 3.0, n)
        # Look: many small glyphs, some large bright ones.
        big = rng.random(n) ** 3
        self.p_size = 11 + 13 * big
        self.p_light = (0.45 + 0.9 * rng.random(n)) * (0.8 + 0.7 * big)
        self.p_flicker = rng.uniform(0, 2 * math.pi, n)
        self.p_glyph = rng.integers(0, len(GLYPHS), n).astype(np.int32)
        # Glyph textures at a ladder of sizes, so small ones stay clean.
        self.ladder_ratio = 1.13
        self.ladder = []
        size = 4.0
        while size < 27 * self.s * 1.3:
            self.ladder.append(Atlas(round(size), GLYPHS, centered=True))
            size *= self.ladder_ratio
        self.ladder_sizes = np.array([a.size for a in self.ladder], float)
        # Colour lookup over radius.
        radii = [c[0] for c in DISK_COLORS]
        self.lut_r = np.linspace(2.0, 10.0, 512)
        self.lut = np.stack([np.interp(self.lut_r, radii,
                                       [c[1][k] * c[2] for c in DISK_COLORS])
                             for k in range(3)], 1).astype(np.float32)
        # Streaky noise for the gas: long along the orbit, fine across it.
        shape = (256, 1024)
        f_r = np.fft.fftfreq(shape[0])[:, None] * shape[0]
        f_a = np.fft.rfftfreq(shape[1])[None] * shape[1]
        spectrum = np.fft.rfft2(rng.normal(size=shape))
        spectrum *= (np.exp(-(f_r / 26) ** 2 - (f_a / 7) ** 2)
                     * (1 + 0.15 * f_r ** 2 + f_a ** 2) ** -0.25)
        noise = np.fft.irfft2(spectrum, shape)
        noise = noise / noise.std()
        noise = np.concatenate([noise, noise[:, :1]], 1)    # wrap the angle
        self.gas_noise = np.exp(0.55 * noise - 0.15).astype(np.float32)

    def _init_text(self, rng):
        s = self.s
        # ---- header
        self.header_atlas = Atlas(HEADER_SIZE * s, HEADER_TEXT + CURSOR)
        n = len(HEADER_TEXT)
        step = self.header_atlas.advance / s
        start = LAYOUT_WIDTH / 2 - step * (n - 1) / 2
        warm = np.zeros(n, bool)
        warm[slice(*HEADER_HIGHLIGHT)] = True
        self.header = self._make_text(
            rng, HEADER_TEXT, start + step * np.arange(n), np.full(n, HEADER_Y),
            np.where(warm[:, None], to_linear(SYNTAX["warm"]),
                     to_linear(SYNTAX["white"])),
            np.linspace(*HEADER_TYPE, n),
            np.linspace(*HEADER_RELEASE, n)[rng.permutation(n)])
        self.header_step = step

        # ---- code editor
        used = "".join(p[0] for line in CODE_LINES for p in line[2])
        used += LAST_LINE + "0123456789" + CURSOR
        self.code_atlas = Atlas(CODE_SIZE * s, used)
        self.title_atlas = Atlas(20 * s, PANEL_TITLE)
        self.code_step = step = self.code_atlas.advance / s
        chars, xs, ys, colors, born = [], [], [], [], []
        self.type_events = []                         # (time, line, column)
        for row, (t0, t1, parts) in enumerate(CODE_LINES):
            y = self._line_y(row)
            chars.append(str(row + 1))                # line number
            xs.append(GUTTER_X), ys.append(y), born.append(t0 - 0.12)
            colors.append(to_linear(SYNTAX["number"]))
            self.type_events.append((t0 - 0.12, row, 0))
            text = "".join(p[0] for p in parts)
            tint = [c for part, c in parts for _ in part]
            # Slightly uneven rhythm, like a person typing fast.
            when = np.cumsum(rng.uniform(0.6, 1.4, len(text)))
            when = t0 + (t1 - t0) * when / when[-1]
            for col, ch in enumerate(text):
                self.type_events.append((when[col], row, col + 1))
                if ch != " ":
                    chars.append(ch)
                    xs.append(CODE_X + col * step), ys.append(y)
                    born.append(when[col]), colors.append(to_linear(SYNTAX[tint[col]]))
        n = len(chars)
        # Break-off order: mostly random, upper lines (closer to the hole) first.
        order = np.argsort(rng.random(n) + 0.9 * (np.array(ys) - PANEL_TOP)
                           / (PANEL_BOTTOM - PANEL_TOP))
        release = np.empty(n)
        release[order] = (CODE_RELEASE[0] + (CODE_RELEASE[1] - CODE_RELEASE[0])
                          * np.linspace(0, 1, n) ** 0.8)
        self.code = self._make_text(rng, chars, xs, ys, np.array(colors), born,
                                    release)
        # ---- final comment
        n = len(LAST_LINE)
        self.last = self._make_text(
            rng, "1" + LAST_LINE,
            np.concatenate([[GUTTER_X], CODE_X + step * np.arange(n)]),
            np.full(n + 1, self._line_y(0)),
            np.vstack([to_linear(SYNTAX["number"])]
                      + [to_linear(SYNTAX["comment"])] * n),
            np.concatenate([[LAST_LINE_TYPE[0] - 0.25],
                            np.linspace(*LAST_LINE_TYPE, n)]),
            np.full(n + 1, 99.0))
        # Moments at which something falls in: the photon ring glints.
        self.swallow_times = np.concatenate(
            [(self.code["release"] if self.show_code else np.empty(0)),
             self.header["release"]]) + FLIGHT_TIME * 0.97

    @staticmethod
    def _line_y(row):
        return PANEL_TOP + PANEL_BAR + 7 + CODE_LINE_HEIGHT * (row + 0.5)

    @staticmethod
    def _make_text(rng, chars, x, y, color, born, release):
        """Bundle per-character data and drop spaces."""
        keep = np.array([c != " " for c in chars])
        n = int(keep.sum())
        return {
            "chars": [c for c in chars if c != " "],
            "x": np.asarray(x, float)[keep], "y": np.asarray(y, float)[keep],
            "color": np.asarray(color)[keep],
            "born": np.asarray(born, float)[keep],
            "release": np.asarray(release, float)[keep],
            "freq": rng.uniform(5, 9.5, (n, 4)),
            "phase": rng.uniform(0, 2 * math.pi, (n, 4)),
            "spin": rng.uniform(-2.2, 2.2, n),
            "pitch": rng.uniform(1.25, 1.75, n),
        }

    # ------------------------------------------------------- per-frame pieces

    @staticmethod
    def _path_radius(p):
        return DISK_OUT + (DISK_IN - 0.15 - DISK_OUT) * p

    def _camera(self, t):
        """Slowly moving view: (sin, cos of elevation, roll angle)."""
        e = math.radians(DISK_ELEVATION + 2.5 * math.sin(0.45 * (t - 3)))
        roll = math.radians(DISK_ROLL + 3.0 * math.sin(0.35 * (t - 4))
                            ) + 1.6 * collapse_progress(t)
        return math.sin(e), math.cos(e), roll

    def _draw_stars(self, stamper, t, rs):
        """Twinkling stars; near the hole each one is smeared into an arc."""
        a = 2 * math.pi * t / DURATION
        x = self.star_x + 5 * math.cos(a) * self.star_depth
        y = self.star_y + 8 * math.sin(a) * self.star_depth
        twinkle = 1 + 0.55 * np.sin(self.star_cycles * a + self.star_phase)
        beta = np.hypot(x, y)
        angle = np.arctan2(y, x)
        ring = 6.4 * rs                               # Einstein radius
        dist = 0.5 * (beta + np.sqrt(beta ** 2 + 4 * ring ** 2))
        pull = dist / beta - 1                        # 0 = no bending
        half_arc = 0.80 * (1 - np.exp(-0.42 * pull ** 1.6))   # half opening angle
        length = 2 * half_arc * dist * self.s
        sigma = self.star_sigma * max(self.s, 0.62)
        count = np.maximum(1, np.ceil(length / (0.9 * sigma))).astype(int)
        which = np.repeat(np.arange(len(x)), count)
        first = np.repeat(np.cumsum(count) - count, count)
        f = (np.arange(len(which)) - first + 0.5) / count[which] * 2 - 1
        f = np.where(count[which] == 1, 0, f)
        # Dots overlap along the arc, tapering towards both ends.
        light = self.star_light * twinkle * (1 + 1.6 * (1 - np.exp(-pull)))
        light = light / (1 + 0.55 * (count - 1) ** 0.62)
        taper = (1 - f * f) ** 1.2
        theta = angle[which] + f * half_arc[which]
        m = np.zeros((len(which), 2, 2))
        m[:, 0, 0] = m[:, 1, 1] = sigma[which] / self.dot.sigma
        stamper.add(self.dot, np.zeros(len(which), np.int32),
                    self.cx + dist[which] * np.cos(theta) * self.s,
                    self.cy + dist[which] * np.sin(theta) * self.s, m,
                    (light[which] * taper)[:, None] * self.star_color[which])

    def _add_center_star(self, img, t):
        """The bright star with halo and thin spikes, plus the flash."""
        light, size = star_state(t)
        s = self.s
        flash = (float(smooth(FLASH_TIME - 0.10, FLASH_TIME, t))
                 * math.exp(-max(t - FLASH_TIME, 0) / 0.10)
                 * (1 - float(smooth(FLASH_TIME, FLASH_TIME + 0.36, t)))) if t < 6 else 0.0
        end_flash = 0.22 * bump(t, END_COLLAPSE[1], 0.07)
        if light < 1e-3 and flash < 1e-3 and end_flash < 1e-3:
            return
        reach = int((760 if flash + end_flash > 1e-3 else 230) * s)
        x0, x1 = max(int(self.cx) - reach, 0), min(int(self.cx) + reach, self.w)
        y0, y1 = max(int(self.cy) - reach, 0), min(int(self.cy) + reach, self.h)
        x = (np.arange(x0, x1, dtype=np.float32) + 0.5 - self.cx)[None] / s
        y = (np.arange(y0, y1, dtype=np.float32) + 0.5 - self.cy)[:, None] / s
        r2 = x * x + y * y
        edge = np.clip(1 - r2 / (reach / s) ** 2, 0, 1) ** 2    # no cut-off edge
        glow = 0
        if light > 1e-3:
            core = 9.0 * np.exp(-r2 / (2 * (5.2 * size) ** 2))
            halo = 0.42 / (1 + r2 / (13 * size) ** 2) ** 1.6
            ax, ay = np.abs(x), np.abs(y)
            spikes = 0.9 * (np.exp(-ax / (34 * size) - (ay / 1.5) ** 2)
                            + np.exp(-ay / (34 * size) - (ax / 1.5) ** 2))
            glow = light * (core + halo + spikes)
        for f in (flash, end_flash):
            if f > 1e-3:
                glow = glow + f * (9 * np.exp(-r2 / (2 * 40 ** 2))
                                   + 1.5 / (1 + r2 / 75 ** 2) ** 1.5
                                   + 2.0 * np.exp(-np.abs(y) / 5 - np.abs(x) / 210))
        img[y0:y1, x0:x1] += ((glow * edge)[:, :, None]
                              * np.array([0.80, 0.90, 1.0], np.float32))

    def _add_shockwave(self, img, t):
        """A faint ring of light that runs outwards after the flash."""
        q = (t - FLASH_TIME) / 0.95
        if not 0 < q < 1:
            return
        radius = 760 * (1 - (1 - q) ** 2.4)
        width = 2.5 + 16 * q
        x = (np.arange(self.w, dtype=np.float32) + 0.5 - self.cx) / self.s
        y = (np.arange(self.h, dtype=np.float32) + 0.5 - self.cy) / self.s
        r = np.sqrt(x[None] ** 2 + y[:, None] ** 2)
        d = (r - radius) / width
        # Sharp front, soft tail on the inside.
        ring = 0.20 * (1 - q) ** 2 * np.where(d > 0, np.exp(-d * d),
                                              np.exp(-np.abs(d) / 1.6))
        img += ring[:, :, None] * np.array([0.45, 0.68, 1.0], np.float32)

    def _add_gas(self, img, t, rs, level):
        """Glowing gas: every pixel follows its bent light ray to the disk."""
        step = 2                                      # half resolution is enough
        reach = 10.2 * rs * self.s
        x0, x1 = (int(np.clip(self.cx + d * reach, 0, self.w)) // step * step
                  for d in (-1, 1))
        y0, y1 = (int(np.clip(self.cy + d * reach, 0, self.h)) // step * step
                  for d in (-1, 1))
        if x1 - x0 < 4 or y1 - y0 < 4:
            return
        unit = rs * self.s
        gx = ((np.arange(x0, x1, step, dtype=np.float32) + step / 2) - self.cx) / unit
        gy = -((np.arange(y0, y1, step, dtype=np.float32) + step / 2) - self.cy) / unit
        sin_e, cos_e, roll = self._camera(t)
        c, s = math.cos(roll), math.sin(roll)
        x = gx[None] * c + gy[:, None] * s            # undo the camera roll
        y = -gx[None] * s + gy[:, None] * c
        b = np.sqrt(x * x + y * y) + 1e-6
        cos_a, sin_a = x / b, y / b
        phi = np.arctan2(sin_e, -sin_a * cos_e)       # first disk crossing
        cos_p, sin_p = np.cos(phi), np.sin(phi)
        px = sin_p * cos_a                            # direction inside the disk
        py = -cos_p * cos_e + sin_p * sin_a * sin_e
        azimuth = np.arctan2(py, px)
        light = np.zeros(b.shape + (3,), np.float32)
        for crossing, gain in ((0, 1.0), (1, 0.75)):  # direct + looped image
            u = self.lens.radius_seen(b, phi + crossing * math.pi)
            r = 1 / np.maximum(u, 0.02)
            mask = (smooth(DISK_IN - 0.15, DISK_IN + 0.35, r)
                    * (1 - smooth(DISK_OUT - 3.2, DISK_OUT + 0.5, r)))
            sel = np.nonzero(mask > 1e-3)
            if len(sel[0]) == 0:
                continue
            r = r[sel]
            az = azimuth[sel] + crossing * math.pi
            # Two noise layers cross-fade so orbital shear never winds up.
            omega = DISK_SPIN * (r / DISK_IN) ** -1.5
            row = (r - 2.0) / 8.0 * 255
            period, noise = 5.0, 0
            for layer in (0.0, 0.5):
                age = (t / period + layer) % 1.0
                turn = (az - omega * (age - 0.5) * period) / (2 * math.pi) + layer
                noise = noise + ((1 - abs(2 * age - 1))
                                 * bilinear(self.gas_noise, row, (turn % 1.0) * 1024))
            beaming = self._beaming(r, np.cos(az), cos_e)
            color = self.lut[np.clip((r - 2.0) / 8.0 * 511, 0, 511).astype(np.int32)]
            light[sel] += ((gain * mask[sel] * noise * beaming)[:, None] * color)
        light = resize(light, x1 - x0, y1 - y0, Image.Resampling.BILINEAR)
        img[y0:y1, x0:x1] += level * GAS_LEVEL * light

    @staticmethod
    def _beaming(r, cos_azimuth, cos_e):
        """Doppler boost: the side of the disk moving towards us is brighter."""
        toward = -cos_azimuth * cos_e * 0.42 * (r / DISK_IN) ** -0.5
        return (1 + toward) ** 2.4

    def _add_photon_ring(self, img, t, rs, level):
        """Thin bright circle of light that orbited the hole."""
        radius = SHADOW_B * rs
        width = 0.030 * rs + 0.75 / self.s
        reach = int((radius + 12 * width) * self.s) + 2
        x0, y0 = max(int(self.cx) - reach, 0), max(int(self.cy) - reach, 0)
        x = (np.arange(x0, int(self.cx) + reach, dtype=np.float32) + 0.5 - self.cx) / self.s
        y = (np.arange(y0, int(self.cy) + reach, dtype=np.float32) + 0.5 - self.cy) / self.s
        r = np.sqrt(x[None] ** 2 + y[:, None] ** 2) + 1e-6
        _, cos_e, roll = self._camera(t)
        side = (x[None] * math.cos(roll) - y[:, None] * math.sin(roll)) / r
        d = (r - radius * 1.012) / width
        tail = np.clip(1 - np.abs(d) / 11, 0, 1)      # reaches 0 inside the patch
        ring = 4.6 * np.exp(-d * d) + 0.35 * np.exp(-np.abs(d) / 3.2) * tail * (d > -1)
        glint = float(np.exp(-((t - self.swallow_times) / 0.09) ** 2).sum())
        ring = ring * (1 - 0.38 * side) * level * (1 + 0.22 * min(glint, 3.0))
        img[y0:y0 + len(y), x0:x0 + len(x)] += (
            ring[:, :, None] * np.array([1.0, 0.80, 0.56], np.float32))

    def _shadow(self, rs):
        """
        Two masks. Sphere: 1 inside the black disc with a one-pixel edge.
        Quiet zone: also fades out over the dark gap around the photon ring.
        """
        x = (np.arange(self.w, dtype=np.float32) + 0.5 - self.cx)
        y = (np.arange(self.h, dtype=np.float32) + 0.5 - self.cy)
        r = np.sqrt(x[None] ** 2 + y[:, None] ** 2)
        edge = SHADOW_B * rs * self.s
        sphere = np.clip(edge - r + 0.5, 0, 1)
        quiet = 1 - np.clip((r - edge) / (0.75 * edge), 0, 1) ** 1.5
        return sphere[:, :, None], quiet[:, :, None]

    def _draw_disk_glyphs(self, stamper, t, rs, k):
        """Code glyphs: they fall in, join the disk and orbit the hole."""
        age = t - self.p_birth
        alive = age > 0
        if not alive.any() or k <= 0.004:
            return
        idx = np.nonzero(alive)[0]
        life = (t / DISK_LIFE + self.p_offset[idx]) % 1.0
        orbit = self._path_radius(life)
        azimuth = (self.p_angle[idx]
                   + np.interp(life, self.path_p, self.path_angle)
                   + 5 * collapse_progress(t))
        arrive = np.clip(age[idx] / self.p_fall[idx], 0, 1)
        settle = arrive ** 2 * (3 - 2 * arrive)
        settle = settle * (0.55 + 0.45 * settle)
        # 3D position around the hole, in r_s (rs * k is the current scale).
        size_now = rs * k
        r = ((1 - settle) * self.p_start[idx] * k + settle * orbit * size_now)
        r = np.maximum(r / size_now, 1.7)
        azimuth = azimuth - (1 - settle) * self.p_swirl[idx]
        lift = self.p_lift[idx] * (1 - settle) + self.p_height[idx] / orbit * settle

        def project(r, az, lift):
            """3D point -> bent screen position in r_s (x right, y up)."""
            px = r * np.cos(lift) * np.cos(az)
            py = r * np.cos(lift) * np.sin(az)
            pz = r * np.sin(lift)
            sx = px
            sy = py * sin_e + pz * cos_e
            toward = -py * cos_e + pz * sin_e
            flat = np.hypot(sx, sy) + 1e-9
            b = self.lens.apparent_b(r, np.arctan2(flat, toward))
            x, y = sx / flat * b, sy / flat * b
            return x * c - y * s, x * s + y * c

        sin_e, cos_e, roll = self._camera(t)
        c, s = math.cos(roll), math.sin(roll)
        x, y = project(r, azimuth, lift)
        x2, y2 = project(r, azimuth + 0.01, lift)     # direction of travel
        heading = np.arctan2(-(y2 - y), x2 - x)
        # Inside the disk colour follows radius; falling glyphs glow blue-white
        # like the star they came from and heat up on the way in.
        slot = np.clip((orbit - 2.0) / 8.0 * 511, 0, 511).astype(np.int32)
        color = self.lut[slot] * self._beaming(orbit, np.cos(azimuth), cos_e)[:, None]
        cold = np.array([0.50, 0.70, 1.0]) * 0.9
        warmth = smooth(0.35, 0.95, settle)[:, None]
        color = color * warmth + cold * (1 - warmth)
        light = (GLYPH_LEVEL * self.p_light[idx]
                 * (1 + 0.25 * np.sin(5.0 * t + self.p_flicker[idx]))
                 * smooth(0, 0.35, age[idx])
                 * (1 - settle * (1 - smooth(0, 0.10, life)))
                 * (1 - settle * smooth(0.93, 1.0, life)))
        size = self.p_size[idx] * (0.80 + 0.20 * rs / 41) * self.s * k ** 0.7
        level = np.rint(np.log(np.maximum(size, 4) / 4) / math.log(self.ladder_ratio))
        level = np.clip(level, 0, len(self.ladder) - 1).astype(int)
        falling = 4 * arrive * (1 - arrive)
        scale = size / self.ladder_sizes[level]
        m = (stretch_along(heading, 1 + 0.9 * falling, 1 - 0.25 * falling)
             @ rotation(heading)) * scale[:, None, None]
        sx, sy = self.cx + x * size_now * self.s, self.cy - y * size_now * self.s
        for lv in np.unique(level):
            j = np.nonzero(level == lv)[0]
            stamper.add(self.ladder[lv], self.p_glyph[idx[j]], sx[j], sy[j], m[j],
                        light[j, None] * color[j])

    # ------------------------------------------------------------------- text

    def _collapse_transform(self, t):
        """Final collapse: shrink and turn everything around the centre."""
        q = collapse_progress(t)
        return 1 - q, -1.3 * q

    def _panel_shake(self, t):
        """Small offset (layout units) and rotation of the whole editor."""
        a = float(smooth(SHAKE_START, 8.0, t) * (1 - smooth(9.6, 10.9, t)))
        return (a * 3.0 * math.sin(2 * math.pi * 6.1 * t),
                a * 2.4 * math.sin(2 * math.pi * 7.3 * t + 1),
                a * 0.006 * math.sin(2 * math.pi * 4.7 * t + 2))

    def _place(self, x, y, t, shake=(0, 0, 0)):
        """Layout position -> screen pixels plus the transform of the glyphs."""
        dx, dy, turn = shake
        px, py = (PANEL_LEFT + PANEL_RIGHT) / 2, (PANEL_TOP + PANEL_BOTTOM) / 2
        c, s = math.cos(turn), math.sin(turn)
        x, y = (px + (x - px) * c - (y - py) * s + dx,
                py + (x - px) * s + (y - py) * c + dy)
        k, spin = self._collapse_transform(t)
        c, s = math.cos(spin) * k, math.sin(spin) * k
        x, y = x - CENTER_X, y - CENTER_Y
        angle = spin + turn
        m = k * np.array([[math.cos(angle), -math.sin(angle)],
                          [math.sin(angle), math.cos(angle)]])
        return (self.cx + (x * c - y * s) * self.s,
                self.cy + (x * s + y * c) * self.s, m)

    def _draw_text(self, stamper, atlas, text, t, shake=(0, 0, 0), shake_at=None):
        """Typed characters that can shake, break off and spiral into the hole."""
        ids = atlas.ids(text["chars"])
        fresh = t - text["born"]
        loose = t - text["release"]
        x, y, base = self._place(text["x"], text["y"], t, shake)
        # --- still attached
        sel = np.nonzero((fresh >= 0) & (loose < 0))[0]
        if len(sel):
            jx = jy = tilt = 0
            if shake_at is not None:
                w = np.sin(2 * math.pi * text["freq"][sel] * t + text["phase"][sel])
                near = smooth(-0.7, 0.0, loose[sel])  # rattles before it breaks
                amp = smooth(shake_at, shake_at + 2.6, t) * 2.2 + near * 3.2
                amp = amp * self.s * (t > shake_at)
                jx, jy = amp * (w[:, 0] + w[:, 1]) / 2, amp * (w[:, 2] + w[:, 3]) / 2
                tilt = 0.035 * amp / self.s * w[:, 1]
            m = base[None] @ rotation(np.zeros(len(sel)) + tilt)
            glow = 1 + 1.4 * np.exp(-fresh[sel] / 0.09)    # flash when typed
            alpha = smooth(-0.02, 0.05, fresh[sel])
            stamper.add(atlas, ids[sel], x[sel] + jx, y[sel] + jy, m,
                        (glow * alpha)[:, None] * text["color"][sel])
        # --- falling: the real glyph plus a motion smear behind it
        radius_end = SHADOW_B * hole_radius(t) * 0.86
        for step in range(9):
            echo = 0.0055 * step
            strength = 1.0 if step == 0 else 0.26 * (1 - step / 9)
            u = (loose - echo) / FLIGHT_TIME
            sel = np.nonzero((u > 0) & (u < 1))[0]
            if len(sel) == 0:
                continue
            u = u[sel]
            hx, hy = text["x"][sel] - CENTER_X, text["y"][sel] - CENTER_Y
            start = np.hypot(hx, hy)
            fall = u ** 2.3

            def spiral(fall):
                rad = start + (radius_end - start) * fall
                ang = np.arctan2(hy, hx) - text["pitch"][sel] * np.log(start / rad)
                return rad * np.cos(ang), rad * np.sin(ang)

            fx, fy = spiral(fall)
            gx, gy = spiral(np.minimum(fall + 0.01, 1.01))
            heading = np.arctan2(gy - fy, gx - fx)
            long = 1 + 2.6 * u ** 2.6
            m = (stretch_along(heading, long, long ** -0.5)
                 @ rotation(text["spin"][sel] * u ** 2))
            m = m * (1 - 0.35 * u ** 4)[:, None, None]
            heat = smooth(0.25, 0.80, u)[:, None]
            color = (text["color"][sel] * (1 - heat)
                     + np.array([2.6, 1.05, 0.26]) * heat)
            alpha = strength * (1 - smooth(0.84, 1.0, u))
            if echo:
                alpha = alpha * smooth(0.40, 0.75, u)
            stamper.add(atlas, ids[sel], self.cx + fx * self.s,
                        self.cy + fy * self.s, m, alpha[:, None] * color)

    def _draw_cursor(self, stamper, atlas, x, y, t, level, shake=(0, 0, 0)):
        """One block cursor at a layout position."""
        if level <= 0.01:
            return
        sx, sy, m = self._place(np.array([x]), np.array([y]), t, shake)
        stamper.add(atlas, atlas.ids(CURSOR), sx, sy, m[None],
                    level * to_linear(SYNTAX["cursor"])[None])

    @staticmethod
    def _blink(t, last_key):
        """Solid while typing, then a soft blink."""
        idle = t - last_key
        if idle < 0.35:
            return 1.0
        return float(smooth(-0.25, 0.25, math.cos(2 * math.pi * (idle - 0.35) / 0.9)))

    def _draw_header(self, stamper, t):
        self._draw_text(stamper, self.header_atlas, self.header, t,
                        shake_at=HEADER_RELEASE[0] - 1.2)
        typed = int(np.searchsorted(np.linspace(*HEADER_TYPE, len(HEADER_TEXT)), t,
                                    side="right"))
        if typed < len(HEADER_TEXT):                  # cursor only while typing
            x = (LAYOUT_WIDTH / 2
                 + self.header_step * (typed - (len(HEADER_TEXT) - 1) / 2))
            self._draw_cursor(stamper, self.header_atlas, x, HEADER_Y, t,
                              0.8 * float(smooth(0.0, 0.05, t)))

    def _dim_behind_header(self, img, t):
        """Keep stars and glyphs from cutting through the headline."""
        level = 0.88 * float(smooth(0.0, 0.5, t)
                             * (1 - smooth(HEADER_RELEASE[0], HEADER_RELEASE[1] + 0.6, t)))
        if level < 1e-3:
            return
        half = 105
        y0, y1 = int((HEADER_Y - half) * self.s), int((HEADER_Y + half) * self.s)
        y = (np.arange(y0, y1, dtype=np.float32) + 0.5) / self.s - HEADER_Y
        x = (np.arange(self.w, dtype=np.float32) + 0.5) / self.s - LAYOUT_WIDTH / 2
        band = (1 - smooth(38, half, np.abs(y)))[:, None, None]
        band = band * (1 - smooth(410, 530, np.abs(x)))[None, :, None]
        view = img[y0:y1]
        base = self.background[y0:y1]
        view += (np.minimum(view, base) - view) * (level * band)

    def _add_panel(self, img, t):
        """Editor window: rounded box, title bar, three dots."""
        level = float(smooth(*PANEL_IN, t))
        k, _ = self._collapse_transform(t)
        if level < 1e-3 or k < 0.004:
            return
        shake = self._panel_shake(t)
        rise = 26 * (1 - level)
        shake = (shake[0], shake[1] + rise, shake[2])
        mid_x, mid_y = (PANEL_LEFT + PANEL_RIGHT) / 2, (PANEL_TOP + PANEL_BOTTOM) / 2
        half_w, half_h = (PANEL_RIGHT - PANEL_LEFT) / 2, (PANEL_BOTTOM - PANEL_TOP) / 2
        sx, sy, m = self._place(mid_x, mid_y, t, shake)
        reach = np.abs(m) @ np.array([half_w + 6, half_h + 6]) * self.s
        x0, x1 = max(int(sx - reach[0]), 0), min(int(sx + reach[0]) + 2, self.w)
        y0, y1 = max(int(sy - reach[1]), 0), min(int(sy + reach[1]) + 2, self.h)
        if x1 <= x0 or y1 <= y0:
            return
        dx = (np.arange(x0, x1, dtype=np.float32) + 0.5 - sx)[None] / self.s
        dy = (np.arange(y0, y1, dtype=np.float32) + 0.5 - sy)[:, None] / self.s
        inv = np.linalg.inv(m).astype(np.float32)
        x = inv[0, 0] * dx + inv[0, 1] * dy           # panel's own coordinates
        y = inv[1, 0] * dx + inv[1, 1] * dy
        pixel = 1 / (self.s * k)                      # one screen pixel in units
        corner = 16
        qx, qy = np.abs(x) - half_w + corner, np.abs(y) - half_h + corner
        dist = (np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
                + np.minimum(np.maximum(qx, qy), 0) - corner)
        cover = np.clip(0.5 - dist / pixel, 0, 1)
        bar = np.clip((PANEL_BAR - half_h - y) / pixel + 0.5, 0, 1)
        border = np.clip(1.0 - np.abs(dist + 1.0) / max(1.3, pixel), 0, 1)
        fill = (to_linear((13, 17, 31)) * (1 - bar[:, :, None])
                + to_linear((24, 30, 50)) * bar[:, :, None])
        fill = fill + border[:, :, None] * to_linear((58, 72, 112))
        for i, color in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
            d = np.hypot(x + half_w - 26 - 23 * i, y + half_h - PANEL_BAR / 2)
            dot = np.clip((6.2 - d) / pixel + 0.5, 0, 1)[:, :, None]
            fill = fill * (1 - dot) + 0.75 * to_linear(color) * dot
        alpha = (level * 0.93 * cover)[:, :, None]
        view = img[y0:y1, x0:x1]
        view += (fill - view) * alpha

    def _draw_code(self, stamper, t):
        """All text inside the editor."""
        shake = self._panel_shake(t)
        level = float(smooth(*PANEL_IN, t))
        if level > 1e-3:                              # file name in the title bar
            step = self.title_atlas.advance / self.s
            n = len(PANEL_TITLE)
            xs = 540 + step * (np.arange(n) - (n - 1) / 2)
            ys = np.full(n, PANEL_TOP + PANEL_BAR / 2 + 0.5)
            lifted = (shake[0], shake[1] + 26 * (1 - level), shake[2])
            x, y, m = self._place(xs, ys, t, lifted)
            stamper.add(self.title_atlas, self.title_atlas.ids(PANEL_TITLE), x, y,
                        np.repeat(m[None], n, 0),
                        np.repeat(level * to_linear(SYNTAX["title"])[None], n, 0))
        self._draw_text(stamper, self.code_atlas, self.code, t, shake, SHAKE_START)
        self._draw_text(stamper, self.code_atlas, self.last, t, shake)
        # Cursor: follows the typing, and returns for the last line.
        if t < CODE_RELEASE[0] + 0.3:
            done = [e for e in self.type_events if e[0] <= t]
            if done:
                when, row, col = done[-1]
                level = self._blink(t, when) * float(
                    1 - smooth(CODE_RELEASE[0] - 0.2, CODE_RELEASE[0] + 0.2, t))
                self._draw_cursor(stamper, self.code_atlas,
                                  CODE_X + col * self.code_step, self._line_y(row),
                                  t, 0.75 * level, shake)
        elif t > LAST_LINE_TYPE[0] - 0.45:
            times = np.linspace(*LAST_LINE_TYPE, len(LAST_LINE))
            col = int(np.searchsorted(times, t, side="right"))
            when = times[col - 1] if col == len(LAST_LINE) else t
            level = (self._blink(t, when)
                     * float(smooth(LAST_LINE_TYPE[0] - 0.45, LAST_LINE_TYPE[0] - 0.2, t)))
            self._draw_cursor(stamper, self.code_atlas, CODE_X + col * self.code_step,
                              self._line_y(0), t, 0.75 * level, shake)

    # ------------------------------------------------------------- finishing

    def _bloom(self, img):
        """Soft glow: blur ever smaller copies and add them back together."""
        levels, small = [], img
        for _ in BLOOM_WEIGHTS:
            w, h = max(small.shape[1] // 2, 2), max(small.shape[0] // 2, 2)
            small = blur5(resize(small, w, h, Image.Resampling.BOX))
            levels.append(small)
        glow = levels[-1] * BLOOM_WEIGHTS[-1]
        for lv, weight in zip(levels[-2::-1], BLOOM_WEIGHTS[-2::-1]):
            glow = resize(glow, lv.shape[1], lv.shape[0], Image.Resampling.BICUBIC)
            glow += lv * weight
        return resize(np.maximum(glow, 0), self.w, self.h, Image.Resampling.BILINEAR)

    def frame(self, t):
        """Render the picture at time t as an (h, w, 3) uint8 array."""
        t = t % DURATION
        k = 1 - collapse_progress(t)
        rs = hole_radius(t)
        rs_now = rs * k                               # current size on screen
        hole_visible = rs_now > 0.15

        # 1. Sky
        img = self.background.copy()
        sky = Stamper(self.w, self.h)
        self._draw_stars(sky, t, rs_now)
        sky.add_to(img)

        # 2. Hole and gas
        quiet = None
        if hole_visible:
            shadow, quiet = self._shadow(rs_now)
            img *= 1 - shadow
            # Growing or shrinking to a point: fade the light with the size.
            level = min(rs_now / 12, 1.0) ** 1.5
            gas = float(smooth(3.1, 5.4, t))
            if gas > 0:
                self._add_gas(img, t, rs_now, gas * level)
            self._add_photon_ring(img, t, rs_now, level)
        self._add_shockwave(img, t)

        # 3. Code glyphs of the disk, behind all readable text
        glyphs = Stamper(self.w, self.h)
        if rs > 0.15:
            self._draw_disk_glyphs(glyphs, t, rs, k)
        glyphs.add_to(img)
        self._dim_behind_header(img, t)

        # 4. Editor window and text
        if self.show_code:
            self._add_panel(img, t)
        glyphs = Stamper(self.w, self.h)
        self._draw_header(glyphs, t)
        if self.show_code:
            self._draw_code(glyphs, t)
        glyphs.add_to(img)
        self._add_center_star(img, t)

        # 5. Bloom (kept out of the hole, which must stay black)
        glow = self._bloom(img)
        if quiet is not None:
            glow *= 1 - quiet
        img += glow

        # 6. Vignette, tone mapping, gamma, dither
        img *= self.vignette
        np.negative(img, out=img)
        np.expm1(img, out=img)
        np.negative(img, out=img)
        np.clip(img, 0, 1, out=img)
        np.power(img, 1 / 2.2, out=img)
        img *= 255
        img += self.dither
        return np.clip(img, 0, 255).astype(np.uint8)


# =============================================================================
# PARALLEL RENDERING AND EXPORT
# =============================================================================

_renderer = None      # one per worker process


def _init_worker(width, height, show_code):
    global _renderer
    _renderer = Renderer(width, height, show_code)


def _render_bytes(t):
    return _renderer.frame(t).tobytes()


def find_ffmpeg():
    """System ffmpeg if there is one, else the binary from imageio-ffmpeg."""
    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("ffmpeg was not found. Install it, or run:  "
                 "pip install imageio-ffmpeg")


def encoder_command(ffmpeg, width, height, fps, path):
    return [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-r", str(fps), "-i", "-", "-an",
        # Convert and label the colours as BT.709, so players agree on them.
        "-vf", "scale=out_color_matrix=bt709:out_range=tv",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(CRF),
        "-preset", "medium",
        # Spend more bits on dark areas and keep the dither noise, otherwise
        # the encoder smooths the background into visible bands.
        "-x264-params", "aq-mode=3:aq-strength=1.0:chroma-qp-offset=-6:"
                        "deadzone-inter=6:deadzone-intra=6:no-dct-decimate=1:"
                        "deblock=-2,-2:psy-rd=1.0,0.2",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-color_range", "tv", "-movflags", "+faststart", path,
    ]


def render_video(width, height, fps, show_code, path, workers):
    total = int(round(DURATION * fps))
    encoder = subprocess.Popen(
        encoder_command(find_ffmpeg(), width, height, fps, path),
        stdin=subprocess.PIPE)
    print(f"Rendering {total} frames, {width}x{height} at {fps} fps, "
          f"{workers} workers -> {path}")
    started = time.time()
    pool = ProcessPoolExecutor(workers, initializer=_init_worker,
                               initargs=(width, height, show_code))
    try:
        # Only a few frames are ever in flight; they are written in order.
        pending, next_frame = deque(), 0
        for done in range(1, total + 1):
            while next_frame < total and len(pending) < workers + 2:
                pending.append(pool.submit(_render_bytes, next_frame / fps))
                next_frame += 1
            encoder.stdin.write(pending.popleft().result())
            if done % max(fps // 4, 1) == 0 or done == total:
                spent = time.time() - started
                left = spent / done * (total - done)
                print(f"\r  {done}/{total}  {100 * done / total:5.1f}%  "
                      f"{done / spent:5.2f} fps  {left:5.0f} s left ",
                      end="", flush=True)
        print()
    except BrokenPipeError:
        sys.exit("\nffmpeg stopped early; see its message above.")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        try:
            encoder.stdin.close()
        except BrokenPipeError:
            pass
        code = encoder.wait()
    if code != 0:
        sys.exit(f"ffmpeg failed with exit code {code}.")
    print(f"Done in {time.time() - started:.0f} s: {os.path.abspath(path)} "
          f"({os.path.getsize(path) / 1e6:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(
        description="A black hole that swallows its own source code.")
    parser.add_argument("--preview", action="store_true",
                        help=f"fast draft: {PREVIEW_WIDTH}x{PREVIEW_HEIGHT}, "
                             f"{PREVIEW_FPS} fps")
    parser.add_argument("--no-code", action="store_true",
                        help="hide the code editor overlay")
    parser.add_argument("--still", type=float, metavar="SECONDS",
                        help="save one frame as PNG instead of a video")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                        help="number of render processes (default: all cores)")
    parser.add_argument("--output", help="output file name")
    args = parser.parse_args()

    width, height, fps = ((PREVIEW_WIDTH, PREVIEW_HEIGHT, PREVIEW_FPS)
                          if args.preview else (WIDTH, HEIGHT, FPS))
    show_code = not args.no_code

    if args.still is not None:
        if not 0 <= args.still <= DURATION:
            parser.error(f"--still must be between 0 and {DURATION:g}")
        path = args.output or f"black_hole_{args.still:05.2f}s.png"
        Image.fromarray(Renderer(width, height, show_code).frame(args.still)).save(path)
        print(f"Saved {os.path.abspath(path)}")
        return

    path = args.output or (PREVIEW_OUTPUT if args.preview else OUTPUT)
    # Windows cannot wait on more than 61 processes at once.
    render_video(width, height, fps, show_code, path, max(1, min(args.workers, 61)))


if __name__ == "__main__":
    main()
