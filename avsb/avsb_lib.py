"""avsb_lib — A vs B(POSE BANK DUEL) 공용 도화지·타이포·마크.

@formcheck.ink 의 브랜드 타이포는 `tierlist/typo.py`(avsb/typo.py 가 로드)를 그대로 쓴다.
그림(포즈)은 `poses.py`, 타임라인은 `render_duel.py` 가 맡는다.
이미지 생성 AI·3D 없음 — 모든 픽셀은 skia 벡터로 그린다.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import skia

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import typo                                                       # noqa: E402

W, H = 1080, 1920
HANDLE = "@formcheck.ink"

# 인스타 릴스 UI 세이프 (우측 액션 아이콘 열 940, 상단 헤더 250, 하단 캡션 1648)
SAFE_UI = (64, 250, 940, 1648)
# 3:4 피드 커버 중앙 크롭 (1080x1440)
SAFE_34 = (0, 240, W, 1680)

# ---- 브랜드 팔레트 (tierlist/typo.py 값 위에 avsb 확장)
WHITE = typo.WHITE
DIM = typo.DIM
ORANGE = typo.ORANGE
HOT = typo.HOT

INK = (11, 11, 12)
CARD = (23, 24, 27)
CARD2 = (16, 17, 19)
LINE = (44, 46, 51)
RED = (240, 62, 58)
GREEN = (54, 208, 124)
PAPER = (243, 236, 223)          # 포즈 카드 종이색 (레퍼런스: 검정 배경 + 종이 카드)
PAPER_DIM = (60, 56, 50)

# 캐릭터(잉크 스틱맨 — 계정 bio `Stickman Guide`의 주인공)
SKIN = (233, 178, 137)
SKIN_DK = (206, 149, 111)
SKIN_LT = (243, 197, 158)
TANK = (40, 42, 49)
TANK_HI = (62, 65, 73)
SHORTS = (226, 62, 48)
SHOE = (24, 24, 26)
CAP = (22, 23, 26)
INKLINE = (17, 17, 19)


def new_surface(w=W, h=H) -> skia.Surface:
    return skia.Surface(w, h)


def save_png(surface: skia.Surface, path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    surface.makeImageSnapshot().save(path, skia.kPNG)
    return path


# ------------------------------------------------------------------ paint
def _paint(color, alpha=255, style=None, width=1.0, blur=None, cap=None, join=None):
    p = skia.Paint(AntiAlias=True)
    if style is None:
        p.setColor(skia.Color(*color, int(alpha)))
    else:
        p.setColor(skia.Color(*color, int(alpha)))
        p.setStyle(style)
        p.setStrokeWidth(width)
        if cap is not None:
            p.setStrokeCap(cap)
        if join is not None:
            p.setStrokeJoin(join)
    if blur:
        p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, blur))
    return p


def bg(canvas, w=W, h=H, *, color=INK, glow=(28, 29, 33), cx=None, cy=None):
    canvas.clear(skia.Color(*color))
    p = skia.Paint(AntiAlias=True)
    p.setShader(skia.GradientShader.MakeRadial(
        skia.Point(w / 2 if cx is None else cx, h * 0.42 if cy is None else cy), w * 0.78,
        [skia.Color(*glow, 255), skia.Color(*color, 255)], [0.0, 1.0]))
    canvas.drawRect(skia.Rect.MakeWH(w, h), p)


# ------------------------------------------------------------------ text
def fit_size(name, text, max_w, start, min_size=10, tracking=0.0):
    s = float(start)
    while s > min_size and typo.measure(name, s, text, tracking) > max_w:
        s -= 1
    return s


def text_fit(canvas, text, x, y, max_w, *, name="black", size=80, color=WHITE,
             tracking=0.0, align="left", min_size=12, alpha=255):
    s = fit_size(name, text, max_w, size, min_size, tracking)
    typo.draw_text(canvas, text, x, y, name=name, size=s, color=color, tracking=tracking,
                   align=align, alpha=alpha)
    return s


def kicker(canvas, x, y, text, *, color=DIM, size=30, tracking=4.0, align="left"):
    typo.draw_text(canvas, text, x, y, name="semi", size=size, color=color,
                   tracking=tracking, align=align)


def handle(canvas, y=1626, color=(120, 124, 132), text=HANDLE):
    typo.draw_text(canvas, text, (SAFE_UI[0] + SAFE_UI[2]) / 2, y, name="semi", size=32,
                   color=color, tracking=1.2, align="center")


# ------------------------------------------------------------------ shapes
def card(canvas, x, y, w, h, r=28, fill=CARD, stroke=None, sw=2, alpha=255):
    rect = skia.Rect.MakeXYWH(x, y, w, h)
    if fill:
        typo.draw_round_rect(canvas, rect, r, fill=fill, alpha=alpha)
    if stroke:
        typo.draw_round_rect(canvas, rect, r, stroke=stroke, stroke_w=sw, alpha=alpha)


def thick_line(canvas, p0, p1, w, color, alpha=255):
    canvas.drawLine(p0[0], p0[1], p1[0], p1[1],
                    _paint(color, alpha, skia.Paint.kStroke_Style, w,
                           cap=skia.Paint.kRound_Cap))


def poly(canvas, pts, color, alpha=255, stroke=None, sw=5):
    path = skia.Path()
    path.moveTo(*pts[0])
    for q in pts[1:]:
        path.lineTo(*q)
    path.close()
    canvas.drawPath(path, _paint(color, alpha))
    if stroke:
        canvas.drawPath(path, _paint(stroke, alpha, skia.Paint.kStroke_Style, sw,
                                     join=skia.Paint.kRound_Join))


def dot(canvas, x, y, r, color, alpha=255):
    canvas.drawCircle(x, y, r, _paint(color, alpha))


def ring(canvas, x, y, r, color, w=6, alpha=255, blur=None):
    canvas.drawCircle(x, y, r, _paint(color, alpha, skia.Paint.kStroke_Style, w, blur=blur))


def cross_mark(canvas, x, y, r, color=RED, w=11, alpha=255):
    thick_line(canvas, (x - r, y - r), (x + r, y + r), w, color, alpha)
    thick_line(canvas, (x - r, y + r), (x + r, y - r), w, color, alpha)


def check_mark(canvas, x, y, r, color=GREEN, w=11, alpha=255):
    thick_line(canvas, (x - r, y + r * 0.05), (x - r * 0.25, y + r * 0.8), w, color, alpha)
    thick_line(canvas, (x - r * 0.25, y + r * 0.8), (x + r * 1.05, y - r * 0.75), w, color, alpha)


def verdict_badge(canvas, cx, cy, r, kind, *, color=None, alpha=255):
    color = color or (RED if kind == "x" else GREEN)
    canvas.drawCircle(cx, cy, r, _paint(CARD2, alpha))
    ring(canvas, cx, cy, r, color, w=max(4, r * 0.13), alpha=alpha)
    if kind == "x":
        cross_mark(canvas, cx, cy, r * 0.46, color, max(6, r * 0.28), alpha)
    else:
        check_mark(canvas, cx, cy, r * 0.50, color, max(6, r * 0.28), alpha)


def plate(canvas, cx, cy, size, txt, *, fill=WHITE, txt_color=(10, 10, 11), size_px=None,
          r=18, alpha=255, stroke=None):
    rect = skia.Rect.MakeXYWH(cx - size / 2, cy - size / 2, size, size)
    typo.draw_round_rect(canvas, rect, r, fill=fill, stroke=stroke, stroke_w=3, alpha=alpha)
    s = size_px or int(size * 0.58)
    typo.draw_text(canvas, txt, cx, cy + s * 0.36, name="display", size=s,
                   color=txt_color, align="center", alpha=alpha)


# ------------------------------------------------------------------ misc
def ease_out(p):
    p = 0.0 if p < 0 else 1.0 if p > 1 else p
    return 1.0 - (1.0 - p) ** 3


def ease_out_back(p, s=1.7):
    p = 0.0 if p < 0 else 1.0 if p > 1 else p
    p -= 1.0
    return 1.0 + p * p * ((s + 1) * p + s)


def smooth(p):
    p = 0.0 if p < 0 else 1.0 if p > 1 else p
    return p * p * (3 - 2 * p)


def lerp(a, b, p):
    return a + (b - a) * p


def grain_frames(seed=11, n=12):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 1.8, (n, H, W, 1)).astype(np.int16)


def snapshot_rgb(surface):
    arr = np.asarray(surface.makeImageSnapshot().toarray())
    return arr[:, :, 2::-1]


def image_from_rgb(rgb):
    h, w, _ = rgb.shape
    out = np.dstack([rgb, np.full((h, w, 1), 255, np.uint8)])
    s = skia.Surface(w, h)
    s.getCanvas().drawImage(skia.Image.fromarray(np.ascontiguousarray(out)), 0, 0)
    return s.makeImageSnapshot()


def rotation_about(canvas, cx, cy, deg):
    canvas.translate(cx, cy)
    canvas.rotate(deg)
    canvas.translate(-cx, -cy)


def alpha_paint(color, alpha):
    return _paint(color, alpha)


def math_clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def arc_text_progress(a, b, t):
    return math_clamp((t - a) / (b - a), 0.0, 1.0)


# ------------------------------------------------------------------ ink box
def ink_box(text, name, size, tracking=0.0):
    """실제로 래스터화한 글리프의 잉크 박스 (베이스라인 기준 상대 좌표).

    QC 가 `넘침 0 · 겹침 0` 을 판정하는 근거다(advance 폭이 아니라 실제 잉크).
    """
    pad = 24
    adv = typo.measure(name, size, text, tracking)
    w = max(8, int(adv) + pad * 2 + 16)
    h = max(8, int(size * 2.4) + pad * 2)
    surf = skia.Surface(w, h)
    c = surf.getCanvas()
    c.clear(skia.Color(0, 0, 0, 0))
    p = skia.Paint(AntiAlias=True, Color=skia.Color(255, 255, 255, 255))
    base = pad + size * 1.35
    typo._draw_str(c, text, pad, base, typo.font(name, size), p, tracking)
    arr = np.asarray(surf.makeImageSnapshot().toarray())
    alpha = arr[:, :, 3]
    ys, xs = np.nonzero(alpha > 10)
    if len(xs) == 0:
        return (0.0, -size, 0.0, 0.0)
    return (float(xs.min() - pad), float(ys.min() - base),
            float(xs.max() + 1 - pad), float(ys.max() + 1 - base))
