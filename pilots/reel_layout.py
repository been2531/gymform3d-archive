"""Fixed @formcheck.ink 9:16 reel layout (1080x1920) + 5-beat structure, character-agnostic.

Zones (px, frame space). Every beat renders inside these; nothing ever draws at y >= SAFE_Y.
  HOOK     top hook, 2-4 words, Anton, white + one orange accent word
  CHAR     full-body character, feet on FEET_Y, standing height CHAR_H (~62% of 1920)
  CALLOUT  circular zoom-in inset of the failing joint only (red ring + leader line)
  GAUGE    small vertical meter; a number appears here ONLY when it is sourced
  STAMP    FORM CHECK stamp centre
  SAFE_Y   bottom 15% (y >= 1632) stays empty for the IG UI
Beats: 1 FAIL 0-1s | 2 ZOOM callout | 3 RESET | 4 SLOW GOOD REP | 5 STAMP
"""
from __future__ import annotations

import math

import skia

from . import characters as C
from . import fx_ink
from . import text as T

W, H = 1080, 1920
SAFE_Y = int(H * 0.85)              # 1632
HOOK = (60, 130, 1020, 330)
CHAR = (60, 360, 1020, 1600)
FEET_Y = 1585.0
CHAR_CX = 500.0
CHAR_H = 1190.0                     # standing figure height incl. head (62% of frame)
CALLOUT_C, CALLOUT_R = (265.0, 610.0), 175.0
CALLOUT_ZOOM = 1.35
GAUGE = (950, 420, 1010, 760)         # x0, y0, x1, y1 (vertical meter)
STAMP_C = (540.0, 1000.0)
STAMP_START = 0                     # beat 5 renders at STAMP_START + 11 (mid-slam, ring visible)

BEATS = [
    {"n": 1, "name": "FAIL", "t": "0-1s", "hook": [("BACK", 0), ("ROUNDING?", 1)]},
    {"n": 2, "name": "ZOOM", "t": "1-3s", "hook": [("WATCH", 0), ("THE", 0), ("BACK", 1)]},
    {"n": 3, "name": "RESET", "t": "3-4s", "hook": [("RESET", 1)]},
    {"n": 4, "name": "SLOW GOOD REP", "t": "4-8s", "hook": [("CHEST", 0), ("UP", 1)]},
    {"n": 5, "name": "STAMP", "t": "8-10s", "hook": []},
]


def _p(c, stroke=None, a=1.0):
    return C.paint(c, stroke, a)


def char_transform(spec):
    """World -> frame transform fixed per character from its standing bbox (same scale all beats)."""
    J0 = C.pose(spec, 0.0, C.GOOD)
    x0, y0, x1, y1 = C.world_bbox(spec, [J0])
    h = C.FLOOR_Y - y0
    s = CHAR_H / h
    return s, (CHAR_CX - C.ANKLE_X * s, FEET_Y - C.FLOOR_Y * s)


def to_frame(tr, p):
    s, (ox, oy) = tr
    return (ox + p[0] * s, oy + p[1] * s)


def draw_bg(cv):
    cv.clear(C.BG)
    # soft floor line (inside CHAR zone only)
    cv.drawLine(CHAR[0] + 40, FEET_Y + 6, CHAR[2] - 40, FEET_Y + 6, _p(0xFF2C3340, 6))


def draw_hook(cv, words, alpha=1.0, cap=120.0):
    if not words:
        return
    font = skia.Font(T.typeface("anton"), cap)
    sp = cap * 0.28
    widths = [font.measureText(w) for w, _ in words]
    total = sum(widths) + sp * (len(words) - 1)
    lines = [words]
    if total > HOOK[2] - HOOK[0]:
        k = math.ceil(len(words) / 2)
        lines = [words[:k], words[k:]]
    y = (HOOK[1] + HOOK[3]) / 2 + (cap * 0.36 if len(lines) == 1 else -cap * 0.2)
    for ln in lines:
        ws = [font.measureText(w) for w, _ in ln]
        x = W / 2 - (sum(ws) + sp * (len(ln) - 1)) / 2
        for (w, acc), ww in zip(ln, ws):
            cv.drawString(w, x + 5, y + 6, font, _p(C.INK, a=0.8 * alpha))
            cv.drawString(w, x, y, font, _p(C.ORANGE if acc else C.WHITE, a=alpha))
            x += ww + sp
        y += cap * 1.05


def draw_char(cv, spec, J, tr, **kw):
    s, (ox, oy) = tr
    cv.save(); cv.translate(ox, oy); cv.scale(s, s)
    C.draw_character(cv, spec, J, **kw)
    cv.restore()


def draw_callout(cv, spec, J, tr, joint="lumbar", t=0.0):
    """Magnified inset of ONLY the failing joint, red ring, leader line to the joint.
    For the back: auto-fits hip->shoulder, red actual curve vs dashed straight neutral line."""
    s, _ = tr
    if joint == "lumbar":
        p0, pm, p1 = C.back_curve_pts(spec, J)
        focus = ((p0[0] + p1[0] + pm[0] * 2) / 4, (p0[1] + p1[1] + pm[1] * 2) / 4)
        z = (CALLOUT_R * 1.5) / max(1.0, math.dist(p0, p1))
    else:
        pm = focus = J[joint]; z = s * CALLOUT_ZOOM
    jp = to_frame(tr, pm)
    cx, cy = CALLOUT_C; r = CALLOUT_R
    ang = math.atan2(jp[1] - cy, jp[0] - cx)
    e = (cx + math.cos(ang) * r, cy + math.sin(ang) * r)
    cv.drawLine(e[0], e[1], jp[0], jp[1], _p(C.INK, 13))
    cv.drawLine(e[0], e[1], jp[0], jp[1], _p(C.RED, 7))
    cv.save()
    clip = skia.Path(); clip.addCircle(cx, cy, r)
    cv.clipPath(clip, doAntiAlias=True)
    cv.drawCircle(cx, cy, r, _p(0xFF252B36))
    cv.translate(cx - focus[0] * z, cy - focus[1] * z); cv.scale(z, z)
    C.draw_character(cv, spec, J, expr="shock", red_joint=joint, t=t, plate=False, burst=False)
    if joint == "lumbar":
        dp = _p(C.WHITE, 5.0 / z); dp.setPathEffect(skia.DashPathEffect.Make([18 / z, 12 / z], 0))
        cv.drawLine(*p0, *p1, dp)
    cv.restore()
    cv.drawCircle(cx, cy, r, _p(C.INK, 18))
    cv.drawCircle(cx, cy, r, _p(C.RED, 10))


def draw_callout_crop(cv, frame: skia.Image, joint_pt, zoom: float = 2.0, focus=None):
    """Character-agnostic callout: magnify a rendered frame (no hook/UI) around the failing joint.
    Works for any renderer (procedural puppet, cutout puppet, 3D) - only needs the joint's frame position."""
    focus = focus or joint_pt
    cx, cy = CALLOUT_C; r = CALLOUT_R
    ang = math.atan2(joint_pt[1] - cy, joint_pt[0] - cx)
    e = (cx + math.cos(ang) * r, cy + math.sin(ang) * r)
    cv.drawLine(e[0], e[1], joint_pt[0], joint_pt[1], _p(C.INK, 13))
    cv.drawLine(e[0], e[1], joint_pt[0], joint_pt[1], _p(C.RED, 7))
    cv.save()
    clip = skia.Path(); clip.addCircle(cx, cy, r)
    cv.clipPath(clip, doAntiAlias=True)
    cv.drawCircle(cx, cy, r, _p(0xFF252B36))
    cv.translate(cx - focus[0] * zoom, cy - focus[1] * zoom); cv.scale(zoom, zoom)
    cv.drawImage(frame, 0, 0, skia.SamplingOptions(skia.FilterMode.kLinear))
    cv.restore()
    cv.drawCircle(cx, cy, r, _p(C.INK, 18))
    cv.drawCircle(cx, cy, r, _p(C.RED, 10))


def draw_gauge(cv, level, color, alpha=1.0, value_text=None):
    x0, y0, x1, y1 = GAUGE
    rr = (x1 - x0) / 2
    cv.drawRoundRect(skia.Rect.MakeLTRB(x0, y0, x1, y1), rr, rr, _p(0xFF252B36, a=alpha))
    fy = y1 - (y1 - y0) * max(0.0, min(1.0, level))
    cv.save(); cv.clipRRect(skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(x0, y0, x1, y1), rr, rr), doAntiAlias=True)
    cv.drawRect(skia.Rect.MakeLTRB(x0, fy, x1, y1), _p(color, a=alpha))
    for i in range(1, 4):
        yy = y0 + (y1 - y0) * i / 4
        cv.drawLine(x0, yy, x0 + 22, yy, _p(C.INK, 4, a=alpha))
    cv.restore()
    cv.drawRoundRect(skia.Rect.MakeLTRB(x0, y0, x1, y1), rr, rr, _p(C.INK, 8, a=alpha))
    cv.drawRoundRect(skia.Rect.MakeLTRB(x0, y0, x1, y1), rr, rr, _p(C.WHITE, 4, a=0.9 * alpha))
    if value_text:  # only for a sourced number (claims.py gate) - never placeholder data
        f = skia.Font(T.typeface("anton"), 64)
        cv.drawString(value_text, x0 - 18 - f.measureText(value_text), fy + 22, f, _p(color, a=alpha))


def render_beat(spec, n: int, t: float = 0.4) -> skia.Image:
    surf = skia.Surface(W, H); cv = surf.getCanvas()
    draw_bg(cv)
    tr = char_transform(spec)
    b = BEATS[n - 1]
    if n == 1:
        J = C.pose(spec, 1.0, C.BAD_ROUND)
        draw_char(cv, spec, J, tr, expr="shock", red_joint="lumbar", t=t)
    elif n == 2:
        J = C.pose(spec, 1.0, C.BAD_ROUND)
        draw_char(cv, spec, J, tr, expr="shock", red_joint="lumbar", t=t)
        draw_gauge(cv, 0.86, C.RED)
        draw_callout(cv, spec, J, tr, "lumbar", t)
    elif n == 3:
        Jb = C.pose(spec, 1.0, C.BAD_ROUND)
        draw_char(cv, spec, Jb, tr, expr="shock", alpha=0.16, t=t)
        J = C.pose(spec, 0.0, C.GOOD)
        draw_char(cv, spec, J, tr, expr="neutral", t=t)
    elif n == 4:
        J = C.pose(spec, 1.0, C.GOOD)
        draw_char(cv, spec, J, tr, expr="proud", orange=1.0, t=t)
        draw_gauge(cv, 0.42, C.ORANGE)
    else:
        J = C.pose(spec, 0.0, C.GOOD)
        draw_char(cv, spec, J, tr, expr="proud", alpha=0.3, t=t)
        fx_ink.draw_form_check_stamp(cv, STAMP_START + 11, STAMP_START, *STAMP_C)
    draw_hook(cv, b["hook"])
    # hard guarantee: bottom 15% stays empty
    cv.drawRect(skia.Rect.MakeLTRB(0, SAFE_Y, W, H), _p(C.BG))
    return surf.makeImageSnapshot()


def _dash_rect(cv, r, color, w=5):
    p = _p(color, w)
    p.setPathEffect(skia.DashPathEffect.Make([26, 16], 0))
    cv.drawRect(skia.Rect.MakeLTRB(*r), p)


def render_template(spec) -> skia.Image:
    """Annotated layout spec: beat-2 frame + zone overlays (annotations are for the sheet, not on-phone)."""
    base = render_beat(spec, 2)
    surf = skia.Surface(W, H); cv = surf.getCanvas()
    cv.drawImage(base, 0, 0)
    cv.drawRect(skia.Rect.MakeLTRB(0, 0, W, H), _p(0xFF000000, a=0.25))
    mono = skia.Font(skia.Typeface.MakeFromFile("/usr/share/fonts/truetype/sand-box/google/Space Mono/SpaceMono-Bold.ttf"), 30)
    def tag(txt, x, y, col):
        w = mono.measureText(txt)
        cv.drawRoundRect(skia.Rect.MakeXYWH(x - 8, y - 32, w + 16, 44), 8, 8, _p(0xEE0B0D10))
        cv.drawString(txt, x, y, mono, _p(col))
    CY = 0xFF38E1FF
    _dash_rect(cv, HOOK, CY); tag("HOOK  2-4 WORDS  ANTON 120", HOOK[0] + 14, HOOK[1] + 40, CY)
    _dash_rect(cv, CHAR, 0xFFB6FF5C); tag("CHARACTER  62% H  FEET y1585", CHAR[0] + 14, CHAR[3] - 16, 0xFFB6FF5C)
    gx0, gy0, gx1, gy1 = GAUGE
    _dash_rect(cv, (gx0 - 200, gy0 - 14, gx1 + 14, gy1 + 14), 0xFFFFD84A)
    tag("GAUGE", gx0 - 185, gy0 + 30, 0xFFFFD84A); tag("SOURCED #", gx0 - 185, gy0 + 80, 0xFFFFD84A); tag("ONLY", gx0 - 185, gy0 + 130, 0xFFFFD84A)
    p = _p(0xFFFF6B76, 5); p.setPathEffect(skia.DashPathEffect.Make([26, 16], 0))
    cv.drawCircle(*CALLOUT_C, CALLOUT_R + 22, p)
    tag("CALLOUT  FAIL JOINT ONLY", 80, CALLOUT_C[1] + CALLOUT_R + 74, 0xFFFF6B76)
    sx, sy = STAMP_C
    _dash_rect(cv, (sx - 350, sy - 135, sx + 350, sy + 135), C.ORANGE)
    tag("FORM CHECK STAMP  (BEAT 5)", sx - 330, sy + 180, C.ORANGE)
    cv.drawRect(skia.Rect.MakeLTRB(0, SAFE_Y, W, H), _p(0xFF3A1016, a=0.85))
    _dash_rect(cv, (6, SAFE_Y, W - 6, H - 6), C.RED)
    tag("BOTTOM 15%  KEEP EMPTY  (IG UI)", 60, SAFE_Y + 150, 0xFFFF6B76)
    tag("1080x1920  30FPS", 60, SAFE_Y + 210, C.WHITE)
    return surf.makeImageSnapshot()


def bottom_clear(img: skia.Image) -> bool:
    import numpy as np
    a = np.asarray(img.toarray())  # BGRA or RGBA depending on platform; compare against pixel at SAFE_Y
    band = a[SAFE_Y:, :, :3]
    return bool((band == band[0, 0]).all())
