"""poses3d — CC0 3D 해부 마네킹 포즈 뱅크 합성기 (`@formcheck.ink` A vs B 카드).

`avsb/assets/poses3d/*.png` 는 Grab3D(Human Muscles · grey clay · CC0 1.0)에서 **같은 인체·같은
카메라·같은 조명**으로 렌더한 투명 PNG 28장(14편 × clean/결함)이다. 결함은 같은 포즈에서
**관절 하나(또는 한 축)만** 바꾼 짝이라 A/B 비교가 공정하다.

저장 단위는 **미터**다: 각 PNG 의 알파 bbox 는 실제 인체 크기(`wm × hm`)이고 `ppm` 은 저장 해상도.
카드에 그릴 때는 두 장을 **하나의 세계 축척 S(px/m)** 로 그리므로 A 는 항상 B 와 같은 크기다.

기구(바벨·덤벨·벤치·풀업바)는 `poses3d.json` 의 `anchors`(bbox 비율 좌표 — 같은 세션에서 읽은
관절 NDC)에 **정확히 붙여** 그린다. 결함 점선 링도 같은 앵커에서 나온다. 앵커가 없는 옛 뱅크는
기존 bbox 비율 상수를 폴백으로 쓴다.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import skia
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
BANK_JSON = os.path.join(HERE, "poses3d.json")

_cache = {}
_meta = None

STEEL = (168, 172, 180)
DARK = (30, 32, 38)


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


# ------------------------------------------------------------------ 기구 (미터)
#  world 치수(m) — 카드 축척 S(px/m) 로 그린다.
PROPS = {
    "barbell":  dict(kind="barbell", half=0.46, plate=0.075, grip=0.34),
    "dumbbell": dict(kind="dumbbell", half=0.12, plate=0.040),
    "bar":      dict(kind="bar", half=0.55, drop=0.13),
    "bench":    dict(kind="bench", th=0.115, leg=0.42),
}


def _pen(col, a=255, w=3.0, cap=True):
    p = skia.Paint(AntiAlias=True, Color=skia.Color(*col, int(a)),
                   Style=skia.Paint.kStroke_Style, StrokeWidth=w)
    if cap:
        p.setStrokeCap(skia.Paint.kRound_Cap)
    return p


def _fill(col, a=255):
    return skia.Paint(AntiAlias=True, Color=skia.Color(*col, int(a)))


def _barbell(c, cx, cy, S, alpha=255, half=0.46, plate=0.075, grip=0.34):
    """바벨 — 손 좌표를 축으로 수평. 바(그립 구간) + 양쪽 플레이트."""
    hw, r = half * S, plate * S
    c.drawLine(cx - hw, cy, cx + hw, cy, _pen(DARK, 0.98 * alpha, max(4.0, 0.030 * S)))
    c.drawLine(cx - hw, cy, cx + hw, cy, _pen(STEEL, 0.95 * alpha, max(2.5, 0.017 * S)))
    for s in (-1, 1):
        px = cx + s * (grip * S)
        c.drawCircle(px, cy, r, _fill((38, 40, 46), 0.97 * alpha))
        c.drawCircle(px, cy, r, _pen((96, 100, 110), 0.95 * alpha, max(2.0, r * 0.15)))
        c.drawCircle(px, cy, r * 0.32, _fill((150, 154, 162), 0.9 * alpha))


def _dumbbell(c, cx, cy, S, alpha=255, half=0.12, plate=0.040):
    hw, r = half * S, plate * S
    c.drawLine(cx - hw, cy, cx + hw, cy, _pen((150, 154, 162), 0.95 * alpha, max(3.0, 0.018 * S)))
    for s in (-1, 1):
        c.drawCircle(cx + s * hw, cy, r, _fill((40, 42, 48), 0.96 * alpha))
        c.drawCircle(cx + s * hw, cy, r * 0.55, _fill((88, 92, 100), 0.9 * alpha))


def _bar(c, cx, cy, S, alpha=255, half=0.55, drop=0.13):
    """풀업바 — 손 좌표를 축으로 수평 + 위로 뻗은 지지대."""
    hw = half * S
    c.drawLine(cx - hw, cy, cx + hw, cy, _pen(DARK, 0.98 * alpha, max(4.0, 0.032 * S)))
    c.drawLine(cx - hw, cy, cx + hw, cy, _pen(STEEL, 0.95 * alpha, max(2.5, 0.018 * S)))
    for s in (-1, 1):
        c.drawLine(cx + s * hw, cy, cx + s * hw, cy - drop * S, _pen((70, 74, 84), 0.95 * alpha,
                                                                   max(3.0, 0.022 * S)))


def _bench(c, a, b, S, floor_y, alpha=255, th=0.075, leg=0.42, legs=(0.22, 0.80)):
    """벤치 — 등이 닿는 선 a(머리 쪽) ~ b(엉덩이 쪽) 을 상판으로, 다리는 바닥까지."""
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    L = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / L, dx / L
    if ny < 0:
        nx, ny = -nx, -ny                      # n 은 아래 방향
    t = th * S
    poly = skia.Path()
    poly.moveTo(ax + nx * t / 2, ay + ny * t / 2)
    poly.lineTo(bx + nx * t / 2, by + ny * t / 2)
    poly.lineTo(bx - nx * t / 2, by - ny * t / 2)
    poly.lineTo(ax - nx * t / 2, ay - ny * t / 2)
    poly.close()
    c.drawPath(poly, _fill((40, 42, 50), 0.98 * alpha))
    c.drawPath(poly, _pen((104, 108, 118), 0.95 * alpha, max(2.0, 0.007 * S)))
    c.drawLine(ax - nx * t / 2, ay - ny * t / 2, bx - nx * t / 2, by - ny * t / 2,
               _pen((132, 136, 146), 0.9 * alpha, max(2.0, 0.006 * S)))
    for f in legs:
        lx = ax + dx * f + nx * t / 2
        ly = ay + dy * f + ny * t / 2
        c.drawLine(lx, ly, lx, floor_y, _pen((58, 60, 66), 0.95 * alpha, max(4.0, 0.024 * S)))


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
    """밝은 클레이를 다크 카드에 앉히는 톤 조정 — 살짝 어둡게 + 하단 비네트."""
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
        zoom = 1.0 + max(0.0, min(0.42, (aspect - 1.15) * 0.42))    # 수평 자세는 더 크게
    # 줌은 **카드 폭을 넘지 않는 선**까지만 (예전엔 수평 포즈가 카드 밖으로 잘렸다)
    S = min((half - pad * 2) / Wm * zoom, (h - pad * 2) / Hm * zoom, (half - pad * 2) / Wm)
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


def _anchor_pt(e, key, rect, S):
    """bbox 비율 앵커 → 카드 픽셀."""
    an = (e.get("anchors") or {}).get(key)
    if not an:
        return None
    return (rect.left() + an[0] * rect.width(), rect.top() + an[1] * rect.height())


def draw_props(canvas, e, rect, S, alpha=255, floor_y=None, clip=None):
    """이 포즈에 붙는 기구 — 앵커(관절)에 정확히, 화면 기준으로 단순하게.

    바벨/덤벨/풀업바는 손 좌표의 **수평** 막대(3D 뷰에서 바 축이 화면과 거의 평행),
    벤치는 등 좌표 높이의 **수평 패드** + 바닥까지 다리. (기구가 몸에서 떠 보이던 문제의 원인은
    bbox 비율 상수로 찍던 배치였다 — 이제 같은 세션에서 잰 관절 좌표를 쓴다.)
    """
    names = e.get("props") or []
    if not names:
        return
    hand = _anchor_pt(e, "hand_mid", rect, S) or _anchor_pt(e, "ha", rect, S)
    head = _anchor_pt(e, "he", rect, S)
    hip = _anchor_pt(e, "hips", rect, S)
    sh = _anchor_pt(e, "shoulder_mid", rect, S) or _anchor_pt(e, "sh", rect, S)
    fl = floor_y if floor_y is not None else rect.bottom()
    for name in names:
        p = PROPS.get(name)
        if not p:
            continue
        kind = p["kind"]
        if kind == "barbell" and hand:
            _barbell(canvas, hand[0], hand[1] - 0.01 * S, S, alpha, p["half"], p["plate"], p["grip"])
        elif kind == "dumbbell" and hand:
            _dumbbell(canvas, hand[0], hand[1] - 0.005 * S, S, alpha, p["half"], p["plate"])
        elif kind == "bar" and hand:
            _bar(canvas, hand[0], hand[1] - 0.015 * S, S, alpha, p["half"], p["drop"])
        elif kind == "bench":
            # 등이 닿는 높이 = 어깨·골반 관절 중 **아래쪽**(몸 두께 절반만큼 내림)
            ys = [p_[1] for p_ in (sh, hip) if p_]
            if not ys:
                continue
            top = max(ys) + 0.10 * S
            xs = [p_[0] for p_ in (head, hip, sh) if p_]
            x0, x1 = min(xs) - 0.18 * S, max(xs) + 0.30 * S
            if e.get("align") == "back" and sh and hip and abs(sh[1] - hip[1]) < 0.22 * S:
                # 힙쓰러스트: 어깨만 얹힌다 → 패드를 어깨 뒤(머리 쪽)로 짧게
                x0, x1 = sh[0] - 0.55 * S, sh[0] + 0.12 * S
            if clip is not None:
                x0 = max(x0, clip[0])
                x1 = min(x1, clip[0] + clip[2])
            _bench(canvas, (x0, top), (x1, top), S, fl, alpha, p["th"], p["leg"])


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
        draw_props(canvas, e, rect, S, alpha, floor_y=rect.bottom(),
                   clip=(sx - half / 2, y0, half, h))
        img, _, _ = _image(_key(*key))
        _draw_image(canvas, img, rect, alpha)
        _grade(canvas, (rect.left(), rect.top(), rect.right(), rect.bottom()), alpha)
        if e.get("ring"):
            rx, ry, rr = e["ring"]
            _ring(canvas, rect.left() + rx * iw, rect.top() + ry * ih, rr * ih, alpha)
    canvas.restore()
    return S
