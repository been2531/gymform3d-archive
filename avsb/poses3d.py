"""poses3d — CC0 3D 해부 마네킹 포즈 뱅크 합성기 (`@formcheck.ink` A vs B 카드).

`avsb/assets/poses3d/*.png` 는 Grab3D(Human Muscles · grey clay · CC0 1.0)에서 **같은 인체·같은
카메라·같은 조명**으로 렌더한 투명 PNG 28장(14편 × clean/결함)이다. 결함은 같은 포즈에서
**관절 하나(또는 한 축)만** 바꿔 만든 짝이라 A/B 비교가 공정하다.

저장 단위는 **미터**다: 각 PNG 의 알파 bbox 는 실제 인체 크기(`wm × hm`)이고 `ppm` 은 저장 해상도.
카드에 그릴 때는 두 장을 **하나의 세계 축척 S(px/m)** 로 그리므로 A 는 항상 B 와 같은 크기다.
(절차 스틱맨 `poses.py` 는 폴백으로 남겨 두고, 뱅크에 짝이 있으면 이 모듈이 그린다.)

기구(바벨·덤벨·벤치·풀업바)와 결함 점선 링은 알파 bbox 비율 좌표로 얹는 2D 후처리다.
"""
from __future__ import annotations

import json
import os

import numpy as np
import skia
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
BANK_JSON = os.path.join(HERE, "poses3d.json")

_cache = {}
_meta = None


def meta():
    global _meta
    if _meta is None:
        with open(BANK_JSON, encoding="utf-8") as f:
            _meta = json.load(f)
    return _meta


def pose_count():
    """뱅크에 있는 포즈(=편) 수 — 카드 상단 `POSE BANK · n POSES` 표기용."""
    return len(meta()["poses"])


def _key(pose, variant):
    """뱅크 키 해석 — duels.json 의 결함 이름(heels_lift 등)은 `__defect` 한 장을 공유한다."""
    poses = meta()["poses"]
    k = f"{pose}__{variant}"
    if k in poses:
        return k
    alt = f"{pose}__defect"
    return alt if (variant != "clean" and alt in poses) else k


def has(pose, variant):
    return _key(pose, variant) in meta()["poses"]


def entry(pose, variant):
    return meta()["poses"][_key(pose, variant)]


def _image(bank_key):
    if bank_key not in _cache:
        path = os.path.join(HERE, meta()["poses"][bank_key]["file"])
        im = Image.open(path).convert("RGBA")
        arr = np.ascontiguousarray(np.array(im))
        arr.flags.writeable = True
        _cache[bank_key] = (skia.Image.fromarray(arr, colorType=skia.kRGBA_8888_ColorType), im.width, im.height)
    return _cache[bank_key]


# ------------------------------------------------------------------ 기구 (bbox 비율)
#  kind, fx, fy, scale   — fx/fy 는 알파 bbox 기준 0..1 (좌상단 0,0)
PROPS = {
    "barbell_shin":   dict(kind="barbell", fy=0.79, half=0.52, plate=0.085),
    "barbell_head":   dict(kind="barbell", fy=0.05, half=0.55, plate=0.070),
    "dumbbell":       dict(kind="dumbbell", fy=0.44, half=0.10, plate=0.035),
    "bench":          dict(kind="bench", fy=0.585, x0=0.24, x1=0.99),
    "bench_shoulder": dict(kind="bench", fy=0.545, x0=0.60, x1=1.04),
    "pullup_bar":     dict(kind="bar", fy=0.035, half=0.52),
}


def _prop(c, name, cx, cy, bw, bh, alpha=255):
    p = PROPS[name]
    kind = p["kind"]
    if kind in ("barbell", "bar"):
        half = p["half"] * bw
        col = (168, 172, 180)
        paint = skia.Paint(AntiAlias=True, Color=skia.Color(*col, int(0.92 * alpha)),
                           Style=skia.Paint.kStroke_Style, StrokeWidth=max(3.0, bh * 0.012),
                           StrokeCap=skia.Paint.kRound_Cap)
        c.drawLine(cx - half, cy, cx + half, cy, paint)
        if kind == "barbell":
            r = p["plate"] * bh
            for s in (-1, 1):
                px = cx + s * (half - r * 0.55)
                c.drawCircle(px, cy, r, skia.Paint(AntiAlias=True, Color=skia.Color(38, 40, 46, int(0.96 * alpha))))
                c.drawCircle(px, cy, r, skia.Paint(AntiAlias=True, Color=skia.Color(96, 100, 110, int(0.95 * alpha)),
                                                   Style=skia.Paint.kStroke_Style, StrokeWidth=max(2.0, r * 0.16)))
                c.drawCircle(px, cy, r * 0.30, skia.Paint(AntiAlias=True, Color=skia.Color(150, 154, 162, int(0.9 * alpha))))
    elif kind == "dumbbell":
        half = p["half"] * bw
        paint = skia.Paint(AntiAlias=True, Color=skia.Color(150, 154, 162, int(0.95 * alpha)),
                           Style=skia.Paint.kStroke_Style, StrokeWidth=max(3.0, bh * 0.010),
                           StrokeCap=skia.Paint.kRound_Cap)
        c.drawLine(cx - half, cy, cx + half, cy, paint)
        r = p["plate"] * bh
        for s in (-1, 1):
            c.drawCircle(cx + s * half, cy, r, skia.Paint(AntiAlias=True, Color=skia.Color(40, 42, 48, int(0.96 * alpha))))
            c.drawCircle(cx + s * half, cy, r * 0.55, skia.Paint(AntiAlias=True, Color=skia.Color(88, 92, 100, int(0.9 * alpha))))
    elif kind == "bench":
        left = cx - bw / 2
        x0, x1 = left + p["x0"] * bw, left + p["x1"] * bw
        th = max(7.0, bh * 0.052)
        c.drawRoundRect(skia.Rect.MakeLTRB(x0, cy - th / 2, x1, cy + th / 2), th * 0.30, th * 0.30,
                        skia.Paint(AntiAlias=True, Color=skia.Color(30, 31, 36, int(0.98 * alpha))))
        c.drawRoundRect(skia.Rect.MakeLTRB(x0, cy - th / 2, x1, cy + th / 2), th * 0.30, th * 0.30,
                        skia.Paint(AntiAlias=True, Color=skia.Color(84, 86, 94, int(0.95 * alpha)),
                                   Style=skia.Paint.kStroke_Style, StrokeWidth=2))
        leg = skia.Paint(AntiAlias=True, Color=skia.Color(58, 60, 66, int(0.95 * alpha)),
                         Style=skia.Paint.kStroke_Style, StrokeWidth=max(4.0, th * 0.26),
                         StrokeCap=skia.Paint.kRound_Cap)
        for f in (0.30, 0.86):
            lx = x0 + (x1 - x0) * f
            c.drawLine(lx, cy + th / 2, lx, cy + th / 2 + bh * 0.32, leg)


def _ring(c, cx, cy, r, alpha=255, width=None):
    paint = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style,
                       StrokeWidth=width or max(3.0, r * 0.075),
                       Color=skia.Color(255, 106, 26, int(0.95 * alpha)))
    paint.setPathEffect(skia.DashPathEffect.Make([r * 0.42, r * 0.30], 0))
    c.drawCircle(cx, cy, r, paint)


def _draw_image(c, img, dst_rect, alpha=255):
    paint = skia.Paint(AntiAlias=True)
    if alpha < 255:
        paint.setAlphaf(alpha / 255.0)
    c.drawImageRect(img, dst_rect, skia.SamplingOptions(skia.FilterMode.kLinear), paint)


def _grade(c, rect, alpha=255):
    """밝은 클레이를 다크 카드에 앉히는 톤 조정 — 살짝 어둡게 + 쿨 톤 + 하단 비네트."""
    x0, y0, x1, y1 = rect
    top = skia.Paint(AntiAlias=True)
    top.setShader(skia.GradientShader.MakeLinear(
        [skia.Point(0, y0), skia.Point(0, y1)],
        [skia.Color(14, 15, 18, 0), skia.Color(10, 10, 12, int(0.42 * alpha))], [0.0, 1.0]))
    c.drawRect(skia.Rect.MakeLTRB(x0, y0, x1, y1), top)


def geom(a, b, box, gap, pad, zoom=None, fx=0.5):
    """A·B 두 장을 담는 공통 축척 S(px/m) 와 각 칸의 좌표를 계산한다."""
    x0, y0, w, h = box
    half = (w - gap) / 2
    ea, eb = entry(*a), entry(*b)
    Wm = max(ea["wm"], eb["wm"])
    Hm = max(ea["hm"], eb["hm"])
    aspect = Wm / max(Hm, 1e-3)
    if zoom is None:
        zoom = 1.0 + max(0.0, min(0.42, (aspect - 1.15) * 0.42))      # 수평 자세는 더 크게
    S = min((half - pad * 2) / Wm * zoom, (h - pad * 2) / Hm * zoom)
    v_center = y0 + pad + (h - pad * 2) / 2
    out = []
    for e, side in ((ea, 0), (eb, 1)):
        sx = x0 + side * (half + gap) + half / 2
        if e["align"] == "hands":
            cy = y0 + pad + e["hm"] * S / 2
        elif e["align"] == "back":
            cy = v_center
        else:                                   # feet — bbox 아래(지면)를 카드 아래에 맞춘다
            cy = y0 + h - pad - e["hm"] * S / 2
        out.append((sx, cy))
    return S, out, (half, h)


def draw_pair(canvas, a, b, *, box, gap=18, pad=16, alpha=255, zoom=None, rings=None):
    """a, b = (pose, variant). 두 장을 같은 축척으로 나란히 그린다."""
    S, places, (half, h) = geom(a, b, box, gap, pad, zoom)
    x0, y0, w, _ = box
    canvas.save()
    canvas.clipRect(skia.Rect.MakeXYWH(x0, y0, w, h))
    for key, (sx, cy) in zip((a, b), places):
        e = entry(*key)
        iw, ih = e["wm"] * S, e["hm"] * S
        rect = skia.Rect.MakeXYWH(sx - iw / 2, cy - ih / 2, iw, ih)
        for pr in e.get("props") or []:
            name, fy = (pr, PROPS[pr]["fy"]) if isinstance(pr, str) else (pr[0], pr[1])
            _prop(canvas, name, sx, rect.top() + fy * ih, iw, ih, alpha)
        img, _, _ = _image(_key(*key))
        _draw_image(canvas, img, rect, alpha)
        _grade(canvas, (rect.left(), rect.top(), rect.right(), rect.bottom()), alpha)
        if e.get("ring"):
            rx, ry, rr = e["ring"]
            _ring(canvas, rect.left() + rx * iw, rect.top() + ry * ih, rr * ih, alpha)
    canvas.restore()
    return S
