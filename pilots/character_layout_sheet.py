"""Build output/concepts/character_layout/sheet.jpg: 3 original characters x (3 poses + 3 faces),
the annotated fixed 9:16 layout template, and the 5-beat strip. Parts saved as separate PNGs.
Run: nice -n 19 /workspace/venv-pilots/bin/python -m pilots.character_layout_sheet
"""
from __future__ import annotations

import os

import skia

from . import characters as C
from . import reel_layout as RL
from . import text as T

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output", "concepts", "character_layout")
GF = "/usr/share/fonts/truetype/sand-box/google/"
BARLOW = skia.Typeface.MakeFromFile(GF + "Barlow Condensed/BarlowCondensed-Bold.ttf")
ANTON = T.typeface("anton")
SW = 2160
INFO_W, CELL_W, CELL_H, FACE_W = 430, 470, 640, 320
ROW_H = CELL_H + 40
SHEET_BG = 0xFF101318

POSES = [
    ("STAND", 0.0, C.GOOD, "neutral", None, 0.0),
    ("BAD FORM", 1.0, C.BAD_ROUND, "shock", "lumbar", 0.0),
    ("GOOD REP", 1.0, C.GOOD, "proud", None, 1.0),
]


def P(c, stroke=None, a=1.0):
    return C.paint(c, stroke, a)


def text(cv, s, x, y, size, color=C.WHITE, face=None, center=False):
    f = skia.Font(face or BARLOW, size)
    if center:
        x -= f.measureText(s) / 2
    cv.drawString(s, x, y, f, P(color))


def wrap(s, size, max_w, face=None):
    f = skia.Font(face or BARLOW, size)
    out, cur = [], ""
    for w in s.split():
        nxt = (cur + " " + w).strip()
        if f.measureText(nxt) > max_w and cur:
            out.append(cur); cur = w
        else:
            cur = nxt
    return out + ([cur] if cur else [])


def char_row(spec) -> skia.Image:
    w = SW; h = ROW_H
    surf = skia.Surface(w, h); cv = surf.getCanvas(); cv.clear(SHEET_BG)
    # info column
    text(cv, spec.name, 30, 120, 120, C.WHITE, ANTON)
    cv.drawRect(skia.Rect.MakeXYWH(32, 145, 120, 10), P(C.ORANGE))
    y = 210
    for ln in wrap(spec.concept, 38, INFO_W - 50):
        text(cv, ln, 30, y, 38, 0xFFD8DCE3); y += 44
    y += 22
    text(cv, "SIGNATURE", 30, y, 30, C.ORANGE); y += 40
    for ln in wrap(spec.signature, 34, INFO_W - 50):
        text(cv, ln, 30, y, 34, 0xFFF0C9B4); y += 40
    # pose cells, one shared scale per character
    Js = [C.pose(spec, ph, fm) for _, ph, fm, *_ in POSES]
    boxes = [C.world_bbox(spec, [J]) for J in Js]
    bw = max(b[2] - b[0] for b in boxes); bh = max(b[3] - b[1] for b in boxes)
    s = min((CELL_W - 50) / bw, (CELL_H - 110) / bh)
    for i, ((lab, ph, fm, ex, rj, o), J, b) in enumerate(zip(POSES, Js, boxes)):
        x0 = INFO_W + i * CELL_W; y0 = 20
        r = skia.Rect.MakeXYWH(x0 + 8, y0, CELL_W - 16, CELL_H)
        cv.drawRoundRect(r, 26, 26, P(C.BG))
        cv.save(); cv.clipRRect(skia.RRect.MakeRectXY(r, 26, 26), doAntiAlias=True)
        cx = x0 + CELL_W / 2
        cv.translate(cx - (b[0] + b[2]) / 2 * s, y0 + CELL_H - 80 - C.FLOOR_Y * s)
        cv.scale(s, s)
        cv.drawLine(b[0] - 200, C.FLOOR_Y + 10, b[2] + 200, C.FLOOR_Y + 10, P(0xFF2C3340, 8))
        C.draw_character(cv, spec, J, expr=ex, red_joint=rj, orange=o, t=0.4)
        cv.restore()
        text(cv, lab, cx, y0 + CELL_H - 26, 40, C.RED if rj else (C.ORANGE if o else 0xFFAEB6C2), center=True)
    # expressions column
    fx = INFO_W + 3 * CELL_W + 10
    r = skia.Rect.MakeXYWH(fx, 20, FACE_W - 20, CELL_H)
    cv.drawRoundRect(r, 26, 26, P(0xFF161A21))
    R0 = spec.head_R * spec.H
    for k, ex in enumerate(("neutral", "shock", "proud")):
        cy = 20 + 112 + k * 206
        cx = fx + (FACE_W - 20) / 2 + (52 if spec.key == "dash" else 0)
        sc = (64 if spec.key == "dash" else 74) / R0
        cv.save(); cv.translate(cx, cy); cv.scale(sc, sc)
        C.draw_head(cv, spec, (0, 0), R0, 0.0, ex, 1.0, 0.4)
        cv.restore()
    text(cv, "FACES", fx + (FACE_W - 20) / 2, CELL_H + 8, 30, 0xFFAEB6C2, center=True)
    return surf.makeImageSnapshot()


def save(img, name):
    p = os.path.join(OUT, name)
    img.save(p, skia.kPNG if name.endswith(".png") else skia.kJPEG, 92)
    return p


def build(layout_char="pip"):
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for k in ("inko", "dash", "pip"):
        im = char_row(C.CHARACTERS[k]); save(im, f"char_{k}.png"); rows.append(im)
    spec = C.CHARACTERS[layout_char]
    tpl = RL.render_template(spec); save(tpl, "template.png")
    beats = []
    for n in range(1, 6):
        im = RL.render_beat(spec, n); save(im, f"beat_{n}.png")
        assert RL.bottom_clear(im), f"beat {n} bottom 15% not empty"
        beats.append(im)
    # compose
    HEAD = 220
    sec2_h = 960
    total = HEAD + len(rows) * ROW_H + 40 + 110 + sec2_h + 30
    surf = skia.Surface(SW, total); cv = surf.getCanvas(); cv.clear(SHEET_BG)
    text(cv, "FORMCHECK.INK", 30, 100, 92, C.WHITE, ANTON)
    text(cv, "CHARACTER OPTIONS + FIXED REEL LAYOUT  v1", 640, 98, 54, C.ORANGE)
    text(cv, "Original designs. From the top 2D accounts: filled body mass + bold outline, one flat body colour,", 30, 150, 32, 0xFF9AA3B0)
    text(cv, "a fixed costume, ONE signature trait, and a head big enough for the face to read on a phone.", 30, 186, 32, 0xFF9AA3B0)
    y = HEAD
    for im in rows:
        cv.drawImage(im, 0, y); y += ROW_H
    y += 40
    cv.drawRect(skia.Rect.MakeXYWH(30, y, SW - 60, 4), P(0xFF2C3340))
    text(cv, "FIXED 9:16 TEMPLATE", 30, y + 76, 64, C.WHITE, ANTON)
    text(cv, "5-BEAT STRUCTURE  (shown with " + spec.name + ")", 640, y + 76, 64, C.WHITE, ANTON)
    y += 110
    ts = 0.5
    cv.save(); cv.translate(30, y); cv.scale(ts, ts); cv.drawImage(tpl, 0, 0); cv.restore()
    cv.drawRect(skia.Rect.MakeXYWH(30, y, 540, 960), P(0xFF3A4252, 3))
    bs = 0.27; bx = 640; bwid = 1080 * bs; gap = (SW - 30 - bx - 5 * bwid) / 4
    for i, (im, b) in enumerate(zip(beats, RL.BEATS)):
        x = bx + i * (bwid + gap)
        cv.save(); cv.translate(x, y + 70); cv.scale(bs, bs); cv.drawImage(im, 0, 0); cv.restore()
        cv.drawRect(skia.Rect.MakeXYWH(x, y + 70, bwid, 1920 * bs), P(0xFF3A4252, 3))
        text(cv, f"{b['n']}  {b['name']}", x, y + 40, 40, C.ORANGE if b['n'] in (4, 5) else (C.RED if b['n'] <= 2 else C.WHITE))
        text(cv, b["t"], x, y + 70 + 1920 * bs + 50, 38, 0xFFAEB6C2)
    ny = y + 70 + 1920 * bs + 110
    notes = [
        "1 FAIL: bad rep first, shock face, red on the failing joint only.",
        "2 ZOOM: inset magnifies that joint; gauge shows load (a number only if sourced).",
        "3 RESET: back to standing, ghost of the bad pose.",
        "4 GOOD REP: slow, proud face, orange working-muscle lines.",
        "5 STAMP: FORM CHECK slam. One label per screen; bottom 15% always empty.",
    ]
    for n_ in notes:
        text(cv, n_, bx, ny, 32, 0xFFC3C9D2); ny += 42
    sheet = surf.makeImageSnapshot()
    return save(sheet, "sheet.jpg")


if __name__ == "__main__":
    print(build())
