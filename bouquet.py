"""Drawing engine for tulips.py: a glyph bouquet, its paper, bow and falling petals."""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

W, H = 180, 150                 # glyph grid
CW, CH = 4, 6                   # one glyph cell, in pixels
ART_W, ART_H = W * CW, H * CH   # 720 x 900
TAU = 2 * math.pi

X, Y = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))

GLYPH = {
    'a': ("010", "101", "111", "101", "101"),
    'b': ("110", "101", "110", "101", "110"),
    'e': ("111", "100", "110", "100", "111"),
    'f': ("110", "100", "110", "100", "100"),
    'i': ("111", "010", "010", "010", "111"),
    'l': ("100", "100", "100", "100", "111"),
    'm': ("101", "111", "111", "101", "101"),
    'n': ("110", "101", "101", "101", "101"),
    'o': ("010", "101", "101", "101", "010"),
    'p': ("110", "101", "110", "100", "100"),
    'r': ("101", "110", "100", "100", "100"),
    's': ("011", "100", "010", "001", "110"),
    't': ("010", "111", "010", "010", "011"),
    'u': ("101", "101", "101", "101", "111"),
    'w': ("101", "101", "111", "111", "101"),
    'x': ("101", "101", "010", "101", "101"),
}
CHARS = "abefilmnoprstuwx"
ATLAS = np.array([[[int(v) for v in row] for row in GLYPH[c]] for c in CHARS],
                 dtype=np.float32)                       # 16 x 5 x 3
CHAR_ID = {c: i for i, c in enumerate(CHARS)}
WORDS = ['tulip', 'leaf', 'stem', 'paper', 'bow', 'wax', 'rain']
WORD_INDEX = {w: np.array([CHAR_ID[c] for c in w], dtype=np.int16) for w in WORDS}


# ------------------------------------------------------------------ small helpers
def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def noise(ys, xs, seed=0):
    v = np.sin(xs * 12.9898 + ys * 78.233 + seed * 37.719) * 43758.5453
    return (v - np.floor(v)) - 0.5


def colorize(base, b, ys, xs, hi=(255, 244, 220), seed=0):
    """Multiply a base colour by brightness b, then blend bright cells toward hi."""
    base = np.asarray(base, dtype=float)
    b = np.asarray(b, dtype=float) + 0.030 * noise(ys, xs, seed)
    col = base[None, :] * np.clip(b, 0.0, None)[:, None]
    k = (np.clip(b - 1.0, 0.0, 0.55) * 1.55)[:, None]
    col = col * (1 - k) + np.asarray(hi, dtype=float)[None, :] * k
    return np.clip(col, 0, 255)


def ell(u, v, cu, cv, ru, rv, tilt=0.0):
    du, dv = u - cu, v - cv
    if tilt:
        c, s = math.cos(tilt), math.sin(tilt)
        du, dv = c * du + s * dv, -s * du + c * dv
    return (du / ru) ** 2 + (dv / rv) ** 2 <= 1.0


def paint(g, ys, xs, col, word, seed=0):
    ids = WORD_INDEX[word]
    g.rgb[ys, xs] = col
    h = (xs * 7 + ys * 11 + seed * 13 + len(word) * 3 + int(ids[0])) % len(ids)
    g.ch[ys, xs] = ids[h]


def erode(mask):
    out = mask.copy()
    out[1:] &= mask[:-1]
    out[:-1] &= mask[1:]
    out[:, 1:] &= mask[:, :-1]
    out[:, :-1] &= mask[:, 1:]
    return out


# ------------------------------------------------------------------ canvas
class Canvas:
    """A grid of coloured letters plus a background block colour, one per cell."""

    def __init__(self):
        self.W, self.H = W, H
        self.clear()

    def clear(self):
        self.ch = np.full((H, W), -1, dtype=np.int16)
        self.rgb = np.zeros((H, W, 3), dtype=np.float32)
        self.block = np.zeros((H, W, 3), dtype=np.float32)

    def snapshot(self):
        return self.ch.copy(), self.rgb.copy(), self.block.copy()

    def blit(self, layer):
        ch, rgb, block = layer
        m = ch >= 0
        self.ch[m] = ch[m]
        self.rgb[m] = rgb[m]
        self.block[m] = block[m]
        mb = np.abs(block).sum(axis=2) > 0.05
        only = mb & ~m
        if only.any():
            self.ch[only] = -1
            self.rgb[only] = rgb[only]
            self.block[only] = block[only]


# ------------------------------------------------------------------ tulips
# index, x, y, radius (columns), petal colour, lean, seed; listed back to front
HEADS_RAW = [
    (93.0, 12.5, 10.5, (130, 68, 63), 0.04, 0),     # burgundy behind the top row
    (60.5, 29.0, 12.2, (214, 210, 190), -0.10, 1),  # warm ivory, upper left
    (106.0, 26.5, 12.0, (204, 174, 66), 0.08, 2),   # gold, top right
    (126.0, 33.5, 11.4, (139, 109, 171), 0.10, 3),  # lavender, upper right
    (81.0, 20.5, 12.4, (204, 105, 137), -0.04, 4),  # dusty pink, top
    (58.0, 59.0, 10.0, (210, 205, 184), -0.12, 5),  # pale cream at the left edge
    (67.5, 43.5, 12.2, (202, 174, 62), -0.08, 6),   # yellow, left
    (89.0, 45.0, 13.0, (139, 109, 171), 0.03, 7),   # purple, centre left
    (108.5, 45.8, 12.0, (218, 214, 197), 0.05, 8),  # ivory, centre right
    (126.5, 51.5, 12.0, (207, 103, 68), 0.10, 9),   # burnt orange, right
    (140.5, 63.5, 10.8, (165, 85, 113), 0.12, 10),  # raspberry, far right
    (75.5, 66.0, 12.8, (201, 83, 58), -0.08, 11),   # red orange, front left
    (99.0, 67.5, 13.4, (207, 108, 140), 0.02, 12),  # rose, front centre
    (122.5, 70.5, 12.4, (202, 174, 62), 0.07, 13),  # yellow, front right
    (106.5, 85.0, 11.7, (139, 107, 171), -0.03, 14), # purple, lowest bloom
]
HEAD_PLAN = []
for _rank, _h in enumerate(HEADS_RAW):
    _start = 0.05 + _rank * 0.16
    HEAD_PLAN.append(dict(idx=_rank, rank=_rank, x=_h[0], y=_h[1], r=_h[2],
                          base=_h[3], rot=_h[4], seed=_h[5],
                          start=_start, end=_start + 0.55))


def heads(n=15, a=.46, b=2.72, c=.17, d=.35, turn=.5):
    """Return the layout tables used by tulips.py (positions, colours, lean)."""
    raw = HEADS_RAW
    at = np.array([(x, y, r) for x, y, r, *_ in raw], dtype=float)
    face = [col for _, _, _, col, _, _ in raw]
    dirs = np.array([(rot, 1.0 / (0.6 + 0.05 * i)) for i, (_, _, _, _, rot, _) in enumerate(raw)])
    return at, face, dirs


def draw_tulip(g, cx, cy, r, base, rot=0.0, seed=0, open=1.0):
    """One cup-shaped bloom: outer petals, a dark throat and a folded front lip."""
    base = np.asarray(base, dtype=float)
    scale = 0.50 + 0.50 * open

    def local(rx, ry):
        dx = (X - cx) * CW
        dy = (Y - cy) * CH
        c, s = math.cos(rx), math.sin(rx)
        return ((c * dx + s * dy) / (r * CW * ry),
                (-s * dx + c * dy) / (r * CW * ry))

    u, v = local(rot, scale)
    left = ell(u, v, -0.43, 0.02, 0.57, 0.92, -0.10)
    right = ell(u, v, 0.43, 0.02, 0.57, 0.92, 0.10)
    back = ell(u, v, 0.0, -0.05, 0.63, 0.89)
    belly = ell(u, v, 0.0, 0.27, 0.56, 0.72)
    full = left | right | back | belly

    b = (0.86 + 0.27 * (0.42 - 0.50 * v) + 0.11 * (-u)
         + 0.07 * np.exp(-(((u + 0.28) ** 2 + (v + 0.48) ** 2) / 0.12)))
    crease = np.exp(-((np.abs(u) - (0.29 + 0.07 * v)) / 0.060) ** 2) * smoothstep(-0.62, -0.30, v)
    b -= 0.17 * crease
    up = np.roll(full, 1, axis=0)
    down = np.roll(full, -1, axis=0)
    b = np.where(full & ~up, b + 0.15, b)
    b = np.where(full & ~down, b - 0.16, b)

    ys, xs = np.nonzero(full)
    bv = b[ys, xs] + 0.21 * np.exp(-((v[ys, xs] + 0.80) / 0.16) ** 2)
    paint(g, ys, xs, colorize(base * 1.06, bv, ys, xs, seed=seed), 'tulip', seed)

    throat = full & ell(u, v, 0.0, 0.00, 0.26, 0.36)
    ys, xs = np.nonzero(throat)
    ut, vt = u[ys, xs], v[ys, xs]
    deep = base * 0.18 + np.array([34.0, 25.0, 29.0]) * 0.62
    tb = 0.84 + 0.34 * (-vt) + 0.10 * np.abs(ut)
    col = np.clip(deep[None, :] * tb[:, None], 0, 255)
    col += 17.0 * np.exp(-(((ut + 0.15) / 0.075) ** 2 + ((vt + 0.10) / 0.22) ** 2))[:, None]
    paint(g, ys, xs, np.clip(col, 0, 255), 'tulip', seed + 1)

    lip = full & ell(u, v, 0.0, 0.57, 0.50, 0.52)
    ys, xs = np.nonzero(lip)
    uf, vf = u[ys, xs], v[ys, xs]
    edge = np.exp(-((vf - 0.105) / 0.075) ** 2)
    lb = (0.90 + 0.33 * edge + 0.07 * (-uf) - 0.10 * (vf - 0.18)
          - 0.07 * np.exp(-(uf / 0.07) ** 2))
    paint(g, ys, xs, colorize(base, lb, ys, xs, seed=seed + 3), 'tulip', seed + 2)


# ------------------------------------------------------------------ paper, stems, leaves
def poly_mask(points):
    im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).polygon([(float(x), float(y)) for x, y in points], fill=255)
    return np.asarray(im) > 0


def paint_paper(g, mask, base, phase, seed):
    ys, xs = np.nonzero(mask)
    x, y = xs.astype(float), ys.astype(float)
    fold = (0.095 * np.sin((x - 0.55 * y) * 0.48 + phase)
            + 0.060 * np.sin((x * 0.42 + y) * 0.68 + phase * 2.0)
            + 0.035 * np.sin((x + y) * 0.21 + phase))
    b = 0.88 - 0.16 * (y - 25) / 100 + fold + 0.055 * noise(ys, xs, seed)
    edge = mask & ~erode(mask)
    top = mask & ~np.roll(mask, 1, axis=0)
    b = b - 0.11 * edge[ys, xs] + 0.10 * top[ys, xs]
    col = colorize(np.asarray(base, dtype=float), b, ys, xs, hi=(216, 219, 212), seed=seed)
    paint(g, ys, xs, col, 'paper', seed)


def draw_paper(g):
    back = poly_mask([(49, 51), (116, 54), (134, 61), (143, 74), (137, 89),
                      (114, 106), (96, 116), (82, 115), (59, 94), (48, 71)])
    paint_paper(g, back, (84, 94, 108), 0.3, 21)
    left = poly_mask([(41, 35), (53, 26), (57, 54), (69, 88), (86, 115),
                      (79, 116), (58, 93), (46, 68), (40, 48)])
    paint_paper(g, left, (108, 118, 127), 1.4, 22)
    mid_left = poly_mask([(46, 41), (55, 31), (58, 58), (68, 87), (82, 110),
                          (78, 109), (62, 85), (51, 64)])
    paint_paper(g, mid_left, (96, 106, 117), 2.2, 23)
    right = poly_mask([(124, 34), (138, 51), (144, 68), (136, 90), (114, 106),
                       (96, 116), (102, 104), (122, 84), (133, 61), (127, 45)])
    paint_paper(g, right, (99, 109, 121), 3.5, 24)
    mid_right = poly_mask([(127, 44), (135, 58), (138, 73), (129, 89), (109, 104),
                           (104, 103), (122, 86), (131, 66), (130, 52)])
    paint_paper(g, mid_right, (114, 121, 127), 4.1, 25)


def draw_leaf(g, base_xy, tip_xy, width, bend=0.10, color=(68, 112, 56), seed=0):
    x0, y0 = base_xy
    x1, y1 = tip_xy
    ax, ay = (x1 - x0) * CW, (y1 - y0) * CH
    length = math.hypot(ax, ay)
    tx, ty = ax / length, ay / length
    nx, ny = -ty, tx
    rx, ry = (X - x0) * CW, (Y - y0) * CH
    s = (rx * tx + ry * ty) / length
    q = (rx * nx + ry * ny) / length
    sc = np.clip(s, 0, 1)
    centre = bend * np.sin(np.pi * sc)
    half = (width * CW / length) * np.sin(np.pi * sc) ** 0.68 * (0.62 + 0.38 * (1 - sc))
    rel = q - centre
    mask = (s > 0) & (s < 1) & (np.abs(rel) < half)
    ys, xs = np.nonzero(mask)
    ss, rr, hh = s[ys, xs], rel[ys, xs], half[ys, xs]
    side = rr / np.maximum(hh, 1e-7)
    b = 0.78 + 0.28 * (1 - np.abs(side)) - 0.12 * ss + 0.12 * (-side)
    b -= 0.16 * np.exp(-(rr / np.maximum(hh * 0.18, 1e-5)) ** 2)
    paint(g, ys, xs, colorize(np.asarray(color, dtype=float), b, ys, xs,
                              hi=(168, 186, 105), seed=seed), 'leaf', seed)


def draw_stem(g, p0, p1, bend, width, color, seed):
    x0, y0 = p0
    x1, y1 = p1
    ax, ay = (x1 - x0) * CW, (y1 - y0) * CH
    length = math.hypot(ax, ay)
    tx, ty = ax / length, ay / length
    nx, ny = -ty, tx
    rx, ry = (X - x0) * CW, (Y - y0) * CH
    s = (rx * tx + ry * ty) / length
    q = (rx * nx + ry * ny) / length
    centre = bend * np.sin(np.pi * np.clip(s, 0, 1))
    half = width * CW * 0.5 / length
    rel = q - centre
    mask = (s >= 0) & (s <= 1) & (np.abs(rel) < half)
    ys, xs = np.nonzero(mask)
    side = rel[ys, xs] / half
    b = 0.86 + 0.22 * (-side) + 0.07 * noise(ys, xs, seed)
    paint(g, ys, xs, colorize(np.asarray(color, dtype=float), b, ys, xs,
                              hi=(150, 178, 100), seed=seed), 'stem', seed)


def ribbon(g, p0, p1, width, bend, base, seed, tip_r=1.1):
    x0, y0 = p0
    x1, y1 = p1
    ax, ay = (x1 - x0) * CW, (y1 - y0) * CH
    length = math.hypot(ax, ay)
    tx, ty = ax / length, ay / length
    nx, ny = -ty, tx
    rx, ry = (X - x0) * CW, (Y - y0) * CH
    s = (rx * tx + ry * ty) / length
    q = (rx * nx + ry * ny) / length
    centre = bend * np.sin(np.pi * np.clip(s, 0, 1))
    half = width * CW * 0.5 / length
    rel = q - centre
    mask = (s >= 0) & (s <= 1) & (np.abs(rel) < half)
    ex, ey = x1, y1
    m2 = ((X - ex) * CW) ** 2 + ((Y - ey) * CH) ** 2 <= (tip_r * CW) ** 2
    mask = mask | (m2 & (np.abs(s - 1.0) < 0.13))
    ys, xs = np.nonzero(mask)
    side = np.clip(rel[ys, xs] / half, -1.2, 1.2)
    b = 0.84 + 0.24 * (-side) + 0.12 * np.exp(-((side + 0.35) / 0.30) ** 2)
    paint(g, ys, xs, colorize(np.asarray(base, dtype=float), b, ys, xs,
                              hi=(255, 222, 220), seed=seed), 'bow', seed)


def draw_loop(g, cx, cy, rx, ry, rot, base, seed, inner=0.56):
    dx, dy = (X - cx) * CW, (Y - cy) * CH
    c, s = math.cos(rot), math.sin(rot)
    a = (c * dx + s * dy) / rx
    b = (-s * dx + c * dy) / ry
    rr = np.sqrt(a * a + b * b)
    mask = (rr <= 1.0) & (rr >= inner)
    ys, xs = np.nonzero(mask)
    aa, bb, rr2 = a[ys, xs], b[ys, xs], rr[ys, xs]
    rim = np.exp(-((bb + 0.55) / 0.46) ** 2) * np.clip(-aa + 0.35, 0, 1.0)
    sh = 0.80 + 0.34 * rim + 0.12 * (-aa) - 0.10 * np.exp(-((rr2 - inner) / 0.12) ** 2)
    paint(g, ys, xs, colorize(np.asarray(base, dtype=float), sh, ys, xs,
                              hi=(255, 225, 222), seed=seed), 'bow', seed)


def draw_bow(g):
    ribbon(g, (85.8, 110.8), (76.4, 122.4), 2.9, 0.10, (194, 106, 137), 31, tip_r=1.3)
    ribbon(g, (87.2, 110.8), (98.0, 123.0), 2.8, -0.09, (201, 114, 142), 32, tip_r=1.3)
    draw_loop(g, 76.8, 109.5, 31, 19.0, -0.16, (211, 132, 155), 33)
    draw_loop(g, 97.2, 109.3, 29, 18.0, 0.14, (219, 140, 160), 34)
    m = ell((X - 86.8) / 3.6, (Y - 111.3) * CH / CW / 3.0, 0, 0, 1, 1)
    ys, xs = np.nonzero(m)
    bx = np.sqrt(((X[ys, xs] - 86.8) / 3.6) ** 2 + (((Y[ys, xs] - 111.3) * CH / CW) / 3.0) ** 2)
    b = 0.92 + 0.24 * (1 - bx) - 0.10 * (Y[ys, xs] - 109.0) / 6
    paint(g, ys, xs, colorize((162, 76, 108), b, ys, xs, hi=(250, 190, 195), seed=35), 'bow', 35)


# ------------------------------------------------------------------ white waxflowers
def draw_wax(g, cx, cy, radius, seed):
    rng = np.random.default_rng(seed)
    count = max(6, int(radius * 1.40))
    florets = []
    for _ in range(count):
        ang = rng.uniform(0, TAU)
        rad = radius * 0.72 * math.sqrt(rng.uniform(0, 1))
        fx = cx + math.cos(ang) * rad
        fy = cy + math.sin(ang) * rad * CW / CH * 0.82
        florets.append((fx, fy, rng.uniform(0, TAU)))
    florets.sort(key=lambda f: f[1])

    # tiny dark green stalks behind the blossoms
    for k, (fx, fy, _) in enumerate(florets):
        draw_stem(g, (cx, cy + 2.0), (fx, fy), rng.uniform(-0.10, 0.10), 0.42,
                  (65, 104, 58), seed + 40 + k)

    for k, (fx, fy, phase) in enumerate(florets):
        for j in range(5):
            pang = phase + j * TAU / 5
            pcx = fx + math.cos(pang) * 1.52
            pcy = fy + math.sin(pang) * 1.52 * CW / CH
            dx, dy = (X - pcx) * CW, (Y - pcy) * CH
            rpx = 1.66 * CW
            m = dx * dx + dy * dy <= rpx * rpx
            ys, xs = np.nonzero(m)
            u, v = dx[ys, xs] / rpx, dy[ys, xs] / rpx
            b = 0.91 + 0.15 * (-0.4 * u - 0.7 * v) - 0.12 * (u * u + v * v)
            col = colorize((231, 230, 219), b, ys, xs, hi=(255, 253, 240), seed=seed + j + k)
            paint(g, ys, xs, col, 'wax', seed + j + k)
        dx, dy = (X - fx) * CW, (Y - fy) * CH
        rpx = 0.80 * CW
        m = dx * dx + dy * dy <= rpx * rpx
        ys, xs = np.nonzero(m)
        b = 0.92 + 0.20 * (-dy[ys, xs] / rpx)
        col = np.clip(np.asarray((204, 177, 94), float)[None, :] * b[:, None], 0, 255)
        paint(g, ys, xs, col, 'wax', seed + 80 + k)


WAX_CLUSTERS = [
    (52.0, 52.0, 5.8, 201), (55.0, 65.0, 5.2, 202),
    (68.0, 90.0, 6.5, 203), (80.0, 92.0, 5.3, 204),
    (125.5, 88.0, 6.5, 205), (137.0, 90.5, 5.2, 206),
]


# ------------------------------------------------------------------ static layers
def _build_layers():
    back = Canvas()
    for i, (cx, cy, r, base, rot, seed) in enumerate(HEADS_RAW):
        gx = 86.5 + (i % 5 - 2) * 1.25
        draw_stem(back, (cx, cy + r * 0.40), (gx, 111.0), (gx - cx) * 0.008,
                  1.05, (56, 98, 52), i)
    draw_paper(back)
    layers = [back.snapshot()]

    leaves = Canvas()
    draw_leaf(leaves, (70, 95), (48, 82), 3.6, 0.10, (76, 124, 62), 41)
    draw_leaf(leaves, (71, 89), (54, 73), 2.8, 0.11, (84, 131, 66), 42)
    draw_leaf(leaves, (87, 92), (82, 108), 5.0, 0.07, (67, 112, 56), 43)
    draw_leaf(leaves, (118, 91), (145, 81), 2.8, -0.10, (81, 127, 65), 44)
    draw_leaf(leaves, (111, 97), (153, 94), 3.7, 0.15, (72, 119, 60), 45)
    draw_leaf(leaves, (117, 98), (141, 107), 2.4, -0.10, (82, 129, 65), 46)
    layers.append(leaves.snapshot())

    low = Canvas()
    lower = [((84.0, 110.0), (76.8, 121.8), 2.1, (70, 114, 61)),
             ((85.6, 110.6), (82.6, 123.4), 2.2, (94, 112, 67)),
             ((87.1, 110.8), (87.2, 122.6), 2.3, (65, 109, 58)),
             ((88.7, 110.8), (91.8, 123.2), 2.2, (79, 118, 63)),
             ((90.2, 110.6), (96.2, 122.0), 2.1, (99, 113, 70)),
             ((91.8, 110.0), (100.4, 120.8), 2.0, (63, 106, 57))]
    for i, (p0, p1, w, col) in enumerate(lower):
        draw_stem(low, p0, p1, (-0.05 if i % 2 else 0.06), w, col, 50 + i)
        # rounded cut end
        ex, ey = p1
        m = ((X - ex) * CW) ** 2 + ((Y - ey) * CH) ** 2 <= (w * CW * 0.55) ** 2
        ys, xs = np.nonzero(m)
        c = np.asarray(col, float) * 0.72 + np.asarray((178, 130, 109), float) * 0.46
        b = 0.88 + 0.18 * (-((Y[ys, xs] - ey) * CH) / (w * CW)) + 0.05 * noise(ys, xs, i)
        paint(low, ys, xs, np.clip(c[None, :] * b[:, None], 0, 255), 'wax', 70 + i)
    draw_bow(low)
    layers.append(low.snapshot())

    wax = Canvas()
    for cx, cy, rad, seed in WAX_CLUSTERS:
        draw_wax(wax, cx, cy, rad, seed)
    layers.append(wax.snapshot())
    return layers


# Canonical names imported by tulips.py
LAYERS = None
HEAD_LAYERS = []
BOW_LAYER = None
WAX_LAYER = None

# Falling petals: counts hit 3, 10, 11 and 14 at the screenshot times.
DROP_TIMES = [1.7, 2.5, 3.2, 4.0, 4.5, 5.0, 5.5, 6.0, 6.4, 6.9, 7.9, 11.1, 12.2, 13.3]
PETAL_SOURCES = [2, 5, 9, 6, 11, 8, 10, 12, 13, 7, 3, 14, 11, 4]


def _ensure_layers():
    global LAYERS, HEAD_LAYERS, BOW_LAYER, WAX_LAYER
    if LAYERS is None:
        LAYERS = _build_layers()
    if not HEAD_LAYERS:
        HEAD_LAYERS = []
        for h in HEAD_PLAN:
            c = Canvas()
            draw_tulip(c, h['x'], h['y'], h['r'], h['base'], h['rot'], h['seed'], 1.0)
            HEAD_LAYERS.append(c.snapshot())
        BOW_LAYER, WAX_LAYER = LAYERS[2], LAYERS[3]


def __getattr__(name):
    # Build once, lazily, so tulips.py can import the layers by name.
    if name in ("LAYERS", "HEAD_LAYERS", "BOW_LAYER", "WAX_LAYER"):
        _ensure_layers()
        return globals()[name]
    raise AttributeError(name)


# ------------------------------------------------------------------ sun halo and sparkles
def _build_halo():
    yy, xx = np.mgrid[0:ART_H, 0:ART_W].astype(float)
    cx, cy = 360.0, 310.0
    rad = np.hypot(xx - cx, yy - cy)
    ang = np.arctan2(yy - cy, xx - cx)
    ring = np.exp(-((rad - 282.0) / 22.0) ** 2)
    soft = np.exp(-((rad - 258.0) / 105.0) ** 2) * 0.24
    r = 90 + 40 * np.sin(ang + 0.4) + 20 * np.sin(2 * ang - 0.7)
    g = 82 + 34 * np.sin(ang + 1.9) + 18 * np.sin(2 * ang + 1.3)
    b = 74 + 30 * np.sin(ang + 3.3) + 18 * np.sin(2 * ang + 2.5)
    rgb = np.stack([r, g, b], axis=-1)
    halo = rgb * ((ring * 0.72 + soft * 0.20) * 0.37)[..., None]
    # faint warm light inside the ring
    inside = np.exp(-(rad / 260.0) ** 2)
    halo += inside[..., None] * np.array([7.0, 6.0, 4.0])
    return halo.astype(np.float32)


HALO = _build_halo()
SPARKS = [(71, 41, .3, 3.1, 1.0), (126, 43, 1.8, 2.7, 1.0), (95, 68, 2.4, 3.3, .9),
          (123, 60, .9, 4.1, .8), (57, 53, 4.0, 2.9, .8), (138, 75, 2.9, 3.6, .9),
          (107, 26, 5.1, 2.6, .8), (82, 86, 3.6, 3.8, .85)]


def sun_value(t):
    return float(smoothstep(6.5, 8.0, t) * (1.0 - smoothstep(9.5, 11.2, t)))


def sun_image(t):
    s = sun_value(t)
    if s <= 0.0:
        return np.zeros((ART_H, ART_W, 3), dtype=np.float32)
    return HALO * s


def draw_sparkles(pil, t, sunv):
    overlay = Image.new("RGBA", pil.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    for cx, cy, ph, sp, size in SPARKS:
        z = 0.5 + 0.5 * math.sin(t * sp + ph)
        z = float(smoothstep(0.55, 0.95, z))
        if z <= 0.01:
            continue
        px, py = cx * CW, cy * CH
        arm = (3.0 + 11.0 * z) * size
        a = int(235 * min(1.0, z * 1.35) * sunv)
        w = max(1.0, arm * 0.13)
        col = (255, 244, 213, a)
        pts = [(px, py - arm), (px + w, py - w), (px + arm, py), (px + w, py + w),
               (px, py + arm), (px - w, py + w), (px - arm, py), (px - w, py - w)]
        d.polygon(pts, fill=col)
        # small diagonal glints
        diag = arm * 0.36
        d.line((px - diag, py - diag, px + diag, py + diag), fill=(255, 240, 204, a // 2), width=1)
        d.line((px - diag, py + diag, px + diag, py - diag), fill=(255, 240, 204, a // 2), width=1)
        d.ellipse((px - 1.6, py - 1.6, px + 1.6, py + 1.6), fill=(255, 250, 233, a))
    merged = Image.alpha_composite(pil.convert("RGBA"), overlay).convert("RGB")
    pil.paste(merged)


# ------------------------------------------------------------------ petals and composition
def draw_petals(g, t):
    for i, (drop, src) in enumerate(zip(DROP_TIMES, PETAL_SOURCES)):
        age = t - drop
        if age < 0:
            continue
        hx, hy, hr, base, rot, seed = HEADS_RAW[src]
        side = -1.0 if hx < 92 else 1.0
        if 80 <= hx <= 102 and i % 2:
            side = -side
        vx = side * (3.4 + ((i * 29) % 19) / 7.0)
        vy = 1.20 + ((i * 17) % 23) / 26.0
        x = hx + side * hr * 0.55 + vx * age + 1.6 * math.sin(age * 1.7 + i * 0.8)
        y = hy + hr * 0.35 + vy * age + 0.65 * math.sin(age * 2.3 + i * 1.9)
        if x < -5 or x > W + 5 or y > H + 4:
            continue
        ang = 0.7 * age * (1 if i % 2 else -1) + i * 0.9
        dx, dy = (X - x) * CW, (Y - y) * CH
        c, s = math.cos(ang), math.sin(ang)
        a = c * dx + s * dy
        b = -s * dx + c * dy
        ra, rb = 1.50 * CW, 2.15 * CW
        m = (a / ra) ** 2 + (b / rb) ** 2 <= 1.0
        ys, xs = np.nonzero(m)
        if len(ys) == 0:
            continue
        pcol = 0.62 * np.asarray(base, dtype=float) + 0.38 * np.array([233.0, 157.0, 172.0])
        sh = 1.02 + 0.18 * (-b[ys, xs] / rb) + 0.04 * noise(ys, xs, i)
        paint(g, ys, xs, np.clip(pcol[None, :] * sh[:, None], 0, 255), 'tulip', 50 + i)


def compose(g, t=0.0):
    """Turn the glyph grid into a 720 x 900 RGB image, with sun halo and bloom."""
    _ensure_layers()
    sunv = sun_value(t)
    cells = np.zeros((H, W, CH, CW, 3), dtype=np.float32)
    block_mask = np.abs(g.block).sum(axis=2) > 0.05
    if block_mask.any():
        cells[block_mask] = g.block[block_mask][:, None, None, :]
    valid = g.ch >= 0
    ys, xs = np.nonzero(valid)
    bits = ATLAS[g.ch[ys, xs]]                       # N, 5, 3
    colr = np.clip(g.rgb[ys, xs], 0, 255)
    pix = bits[..., None] * colr[:, None, None, :]    # N, 5, 3, 3
    if block_mask.any():
        bm = block_mask[ys, xs]
        if bm.any():
            cells[ys[bm], xs[bm], :5, :3, :] += pix[bm]
        nb = ~bm
        cells[ys[nb], xs[nb], :5, :3, :] = pix[nb]
    else:
        cells[ys, xs, :5, :3, :] = pix
    out = cells.transpose(0, 2, 1, 3, 4).reshape(ART_H, ART_W, 3)
    out *= 1.10
    if sunv > 0.0:
        out *= 1.0 + 0.08 * sunv
    bg = sun_image(t)
    img = np.clip(bg + out, 0, 255).astype(np.uint8)
    pil = Image.fromarray(img, "RGB")
    if sunv > 0.02:
        draw_sparkles(pil, t, sunv)
    # a little glow, so the tiny letters feel lit rather than flat
    glow = pil.filter(ImageFilter.GaussianBlur(1.8))
    arr = np.asarray(pil, dtype=np.float32) + np.asarray(glow, dtype=np.float32) * 0.20
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


# Build the static pieces at import time, so the main loop stays light.
_ensure_layers()
