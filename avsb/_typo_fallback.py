"""_typo_fallback — tierlist/typo.py 사본(폴백).

avsb/typo.py 는 `tierlist/typo.py` 가 저장소에 있으면 **그것을 그대로 로드**한다.
`tierlist/` 모듈이 아직 main 에 없는 동안(PR #6 대기)만 이 사본이 쓰인다.
바뀐 것은 폰트 경로뿐이다 — avsb/fonts/ 에 같은 OFL 파일이 있고, 글리프·자간·색 상수는 동일하다.
동기 검사: tests/test_typography.py (같은 문자열의 잉크 폭·색 상수 대조).
"""

from __future__ import annotations

import os

import numpy as np
import skia

_HERE = os.path.dirname(os.path.abspath(__file__))
FONT_DIR = os.environ.get("AVSB_FONT_DIR") or os.environ.get("TIERLIST_FONT_DIR") or (
    os.path.join(_HERE, "fonts") if os.path.isdir(os.path.join(_HERE, "fonts"))
    else os.path.normpath(os.path.join(_HERE, "..", "..", "research", "fonts")))
F2 = os.path.join(_HERE, "fonts")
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
