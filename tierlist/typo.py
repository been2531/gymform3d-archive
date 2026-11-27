"""typo — 타이포그래피 (레퍼런스 문법: 대문자 헤비 산세리프, 촘촘한 자간, 오렌지 액센트)."""

from __future__ import annotations

import os

import numpy as np
import skia

import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
FONT_DIR = _os.environ.get("TIERLIST_FONT_DIR") or (
    _os.path.join(_HERE, "fonts") if _os.path.isdir(_os.path.join(_HERE, "fonts"))
    else _os.path.normpath(_os.path.join(_HERE, "..", "..", "research", "fonts")))
F2 = _os.path.join(_HERE, "fonts")
FONTS = {
    "display": f"{FONT_DIR}/ArchivoBlack-Regular.ttf",
    "black":   f"{FONT_DIR}/Montserrat-Black.ttf",
    "bold":    f"{FONT_DIR}/Montserrat-Bold.ttf",
    "semi":    f"{FONT_DIR}/Montserrat-SemiBold.ttf",
    "medium":  f"{FONT_DIR}/Montserrat-Medium.ttf",
    "noto":    f"{F2}/NotoSansKR-w700.ttf",
}

WHITE = (245, 245, 246)
DIM = (168, 172, 180)
ORANGE = (255, 106, 26)
HOT = (255, 168, 96)

_cache: dict = {}


def font(name: str, size: float, tracking: float = 0.0) -> skia.Font:
    key = (name, round(size, 2), round(tracking, 3))
    if key in _cache:
        return _cache[key]
    tf = skia.Typeface.MakeFromFile(FONTS[name])
    f = skia.Font(tf, size)
    f.setSubpixel(True)
    f.setLinearMetrics(True)
    f.setEdging(skia.Font.Edging.kAntiAlias)
    if tracking:
        f.setSkewX(0)
    _cache[key] = f
    return f


def measure(name, size, text, tracking=0.0):
    f = font(name, size)
    w = f.measureText(text)
    if tracking:
        w += tracking * (len(text) - 1)
    return w


def draw_text(canvas: skia.Canvas, text: str, x: float, y: float, *, name="bold", size=48,
              color=WHITE, alpha=255, tracking=0.0, align="left", shadow=None, glow=None):
    """y는 베이스라인."""
    f = font(name, size)
    w = measure(name, size, text, tracking)
    if align == "center":
        x -= w / 2
    elif align == "right":
        x -= w
    paint = skia.Paint(AntiAlias=True, Color=skia.Color(*color, int(alpha)))

    if glow:
        gp = skia.Paint(AntiAlias=True, Color=skia.Color(*glow[0], int(glow[1])))
        gp.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, glow[2]))
        _draw_str(canvas, text, x, y, f, gp, tracking)
    if shadow:
        sp = skia.Paint(AntiAlias=True, Color=skia.Color(0, 0, 0, int(shadow[1])))
        sp.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, shadow[0]))
        _draw_str(canvas, text, x, y + (shadow[2] if len(shadow) > 2 else 2), f, sp, tracking)

    _draw_str(canvas, text, x, y, f, paint, tracking)
    return w


def _draw_str(canvas, text, x, y, f: skia.Font, paint: skia.Paint, tracking: float):
    if tracking == 0.0:
        canvas.drawString(text, x, y, f, paint)
        return
    cx = x
    for ch in text:
        canvas.drawString(ch, cx, y, f, paint)
        cx += f.measureText(ch) + tracking


def draw_round_rect(canvas, rect, r, fill=None, stroke=None, stroke_w=3, alpha=255, blur=None):
    p = skia.Paint(AntiAlias=True)
    if fill:
        p.setColor(skia.Color(*fill, alpha))
    if stroke:
        p.setColor(skia.Color(*stroke, alpha))
        p.setStyle(skia.Paint.kStroke_Style)
        p.setStrokeWidth(stroke_w)
    if blur:
        p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, blur))
    canvas.drawRoundRect(rect, r, r, p)


def draw_pill(canvas, cx, cy, text, *, size=40, name="black", pad=34, h=76,
              fill=(255, 106, 26), txt=(12, 12, 14), alpha=255, tracking=1.0, stroke=None):
    w = measure(name, size, text, tracking) + pad * 2
    rect = skia.Rect.MakeXYWH(cx - w / 2, cy - h / 2, w, h)
    draw_round_rect(canvas, rect, h / 2, fill=fill, stroke=stroke, alpha=alpha)
    draw_text(canvas, text, cx, cy + size * 0.36, name=name, size=size, color=txt,
              alpha=alpha, tracking=tracking, align="center")
    return w
