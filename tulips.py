"""tulips.py - a bouquet that opens, catches the sun, and lets petals go."""
import argparse
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bouquet import (Canvas, HEAD_PLAN, HEAD_LAYERS, BOW_LAYER, WAX_LAYER, LAYERS,
                     W, H, TAU, DROP_TIMES, smoothstep, draw_tulip, draw_petals,
                     compose)

ROOT = Path(__file__).resolve().parent
DURATION = 15.0
FULL_W, FULL_H = 720, 1000          # artwork 720 x 900, status strip 720 x 100
ART_H = 900

N, DONE = 15, 3.0
SUN, NOON, DIM, GONE = 6.5, 8.0, 9.5, 11.2
rgb = lambda r, g, b: np.array([r, g, b]) * 255.0
mix = lambda a, b, t: a + (b - a) * t

# ------------------------------------------------------------------ rain
DROPS, SPEED = 170, 330
rng = np.random.default_rng(9)
FALLS = np.sort(rng.uniform(.01, 2.25, DROPS))
WHERE = rng.uniform(14, 202, DROPS)
GROUND = rng.uniform(112, 121, DROPS)
WATER = rgb(.45, .68, .95)


def rain(g, t):
    # thin streaks come down fast; each ends in a splash
    for t0, c, end in zip(FALLS, WHERE, GROUND):
        r = (t - t0) * SPEED
        if r <= 0:
            continue
        k = np.arange(max(0, int(r) - 13), int(min(r, end)))
        wet(g, k, int(c), (k - r + 14) / 14)
        splash(g, (r - end) / SPEED / .28, end, c)


def splash(g, a, r, c):
    # a: how far through its short life the splash is
    if not 0 < a < 1:
        return
    x = np.array([-1, -.5, .5, 1]) * 7 * a
    y = 5 * a * (1 - a) * np.array([2, 4, 4, 2])
    wet(g, (r - y).astype(int), (c + x).astype(int), 1 - a)


def wet(g, r, c, k):
    # a cell of water: a blue block with a letter of "rain"
    r = np.clip(np.asarray(r, int), 0, H - 1)
    c = np.asarray(c, int) % W
    k = (np.ones(np.shape(r)) * k).reshape(-1, 1)
    g.block[r, c] = mix(g.block[r, c], WATER * .75, .8 * k)
    g.rgb[r, c] = WATER + (.3 + k) * 40
    g.ch[r, c] = 6


# ------------------------------------------------------------------ animation
def open_amount(t, rank):
    a = 0.05 + rank * .16
    return float(smoothstep(a, a + .55, t))


def life(g, t):
    """Draw one frame of the bouquet in back-to-front order."""
    for layer in LAYERS[:2]:
        g.blit(layer)
    for h in HEAD_PLAN:
        if t >= h['end']:
            g.blit(HEAD_LAYERS[h['idx']])
        elif t > h['start']:
            draw_tulip(g, h['x'], h['y'], h['r'], h['base'], h['rot'], h['seed'],
                       open_amount(t, h['rank']))
    g.blit(BOW_LAYER)
    g.blit(WAX_LAYER)
    draw_petals(g, t)
    if t < DONE:
        rain(g, t)
    opens = [open_amount(t, h['rank']) for h in HEAD_PLAN]
    bloomed = sum(o >= .72 for o in opens)
    petals = sum(int(round(o * 6)) for o in opens)
    falling = sum(t >= d for d in DROP_TIMES)
    phase = 'sun' if SUN <= t < GONE else ('in bloom' if t >= DONE else
                                            ('rain' if t < 2.4 else 'opening'))
    return phase, bloomed, petals, falling


# ------------------------------------------------------------------ status strip
_FONT_CACHE = {}
_FONT_FILES = {
    False: ['consola.ttf', 'DejaVuSansMono.ttf', 'Menlo.ttc', 'Courier New.ttf'],
}
_FONT_DIRS = [Path('C:/Windows/Fonts'), Path('/usr/share/fonts/truetype/dejavu'),
              Path('/usr/share/fonts/truetype/liberation'), Path('/System/Library/Fonts')]


def ui_font(size):
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    found = None
    for name in _FONT_FILES[False]:
        for folder in _FONT_DIRS:
            path = folder / name
            if path.exists():
                found = path
                break
        if found:
            break
    f = ImageFont.truetype(str(found), size) if found else ImageFont.load_default(size=size)
    _FONT_CACHE[size] = f
    return f


def status_strip(info, letters):
    """A slim readout under the artwork: handle, phase, counts, letters."""
    phase, bloomed, petals, falling = info
    im = Image.new("RGB", (FULL_W, FULL_H - ART_H), (0, 0, 0))
    d = ImageDraw.Draw(im)
    f_meta = ui_font(20)
    f_info = ui_font(20)
    d.text((14, 2), '@ascthictics', font=f_meta, fill=(156, 162, 171))
    cw = d.textlength('M', font=f_info)
    x = 14.0
    phase_col = (231, 180, 101) if phase == 'sun' else (
        (150, 174, 199) if phase in ('rain', 'opening') else (225, 215, 193))
    d.text((x, 29), phase, font=f_info, fill=phase_col)
    x += d.textlength(phase, font=f_info) + cw * 3
    for field in (f'tulips {bloomed}/{N}', f'petals {petals}', f'falling {falling}'):
        d.text((x, 29), field, font=f_info, fill=(202, 197, 183))
        x += d.textlength(field, font=f_info) + cw * 3
    d.text((14, 56), f'letters {letters:,}', font=f_meta, fill=(163, 164, 162))
    return im


def render_frame(t):
    g = Canvas()
    info = life(g, t)
    letters = int(np.count_nonzero(g.ch >= 0))
    frame = Image.new("RGB", (FULL_W, FULL_H), (0, 0, 0))
    frame.paste(compose(g, t), (0, 0))
    frame.paste(status_strip(info, letters), (0, ART_H))
    return frame


def main():
    parser = argparse.ArgumentParser(description='Render the glyph tulip bouquet.')
    parser.add_argument('--out', default=str(ROOT / 'tulips.mp4'), help='output MP4 path')
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--crf', type=int, default=18)
    parser.add_argument('--still', help='render one PNG instead of the video')
    parser.add_argument('--t', type=float, default=8.0, help='time of the still, in seconds')
    args = parser.parse_args()

    if args.still:
        render_frame(args.t).save(args.still)
        print(f'wrote {args.still}')
        return

    total = int(round(DURATION * args.fps))
    out = Path(args.out)
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-vcodec', 'rawvideo',
           '-pix_fmt', 'rgb24', '-s', f'{FULL_W}x{FULL_H}', '-r', str(args.fps), '-i', '-',
           '-an', '-c:v', 'libx264', '-preset', 'medium', '-crf', str(args.crf),
           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out)]
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    except FileNotFoundError:
        raise SystemExit('ffmpeg was not found. Install ffmpeg, or use --still for a PNG.')
    for i in range(total):
        frame = render_frame(i / args.fps)
        try:
            proc.stdin.write(frame.tobytes())
        except BrokenPipeError:
            break
        if i % args.fps == 0 or i == total - 1:
            print(f'\rframe {i + 1}/{total}', end='', file=sys.stderr, flush=True)
    if proc.stdin:
        proc.stdin.close()
    rc = proc.wait()
    print(file=sys.stderr)
    if rc != 0:
        raise SystemExit(f'ffmpeg failed with exit code {rc}')
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
