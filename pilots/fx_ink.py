"""Reusable Skia ink & internal-force FX for Evolved Style B2.

All force/muscle effects stay strictly pen-line based (ink bleed hugging
bone lines, multi-pass orange line glow, radial fracture rays, and the
FORM CHECK ink stamp slam) — never filled muscle blobs.
"""
from __future__ import annotations

import math
import skia

from . import text as T
from .style_b import Pen, ease, back_out

DARK_BG = 0xFF0E1013
INK_WHITE = 0xFFF4F1EA
INK_SLATE = 0xFF6E7785
HEAD_FILL = 0xFF161A20
ORANGE = 0xFFFF5A1F
ORANGE_HOT = 0xFFFF934F
CRIMSON = 0xFFFF2A3B
CRIMSON_HOT = 0xFFFF6B76


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _clamp(v: float, a: float = 0.0, b: float = 1.0) -> float:
    return max(a, min(b, v))


def _mulberry32(seed: int):
    state = seed & 0xFFFFFFFF

    def rng():
        nonlocal state
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((state ^ (state >> 15)) * (state | 1)) & 0xFFFFFFFF
        t ^= ((t + ((t ^ (t >> 7)) * (t | 61))) & 0xFFFFFFFF)
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    return rng


def _sample_polyline(pts, frac: float):
    """Return sub-polyline from pts[0] up to fraction frac (0..1) of total length."""
    if frac <= 0.01 or len(pts) < 2:
        return []
    if frac >= 0.999:
        return list(pts)
    segs = [math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1)]
    total = sum(segs) or 1e-6
    target = total * frac
    out = [pts[0]]
    acc = 0.0
    for i, slen in enumerate(segs):
        if acc + slen >= target:
            u = (target - acc) / max(slen, 1e-6)
            out.append((_lerp(pts[i][0], pts[i + 1][0], u), _lerp(pts[i][1], pts[i + 1][1], u)))
            break
        out.append(pts[i + 1])
        acc += slen
    return out


def draw_ink_bleed_line(
    cv: skia.Canvas,
    pts: list[tuple[float, float]],
    t: float,
    color: int,
    base_w: float,
    spread: float = 1.0,
    intensity: float = 1.0,
    seed: int = 10,
) -> None:
    """Ink bleeding outward from pts[0] along pen line segments (lines only, no blobs)."""
    sub = _sample_polyline(pts, _clamp(spread))
    if len(sub) < 2 or intensity <= 0.02:
        return

    # 3 concentric ink-bleed pen passes + crisp core line
    passes = (
        (base_w * 2.9, 0.14 * intensity, 2.2),
        (base_w * 2.0, 0.28 * intensity, 1.4),
        (base_w * 1.35, 0.65 * intensity, 0.9),
        (base_w * 0.85, 0.95 * intensity, 0.4),
    )
    for idx, (w, alpha, amp) in enumerate(passes):
        pen = Pen(t, w, color, amp * (base_w / 14.0))
        cv.drawPath(pen.poly(sub, seed + idx * 7), pen.paint(alpha=alpha))

    # Ink capillary ticks branching tightly along the bleeding line (1.3-2.0x width)
    if intensity > 0.35 and len(sub) >= 2:
        rng = _mulberry32(seed + int(t * 8) * 13)
        tick_pen = Pen(t, max(base_w * 0.28, 2.5), color, 0.4)
        for i in range(len(sub) - 1):
            a, b = sub[i], sub[i + 1]
            dx, dy = b[0] - a[0], b[1] - a[1]
            ln = math.hypot(dx, dy) or 1.0
            nx, ny = -dy / ln, dx / ln
            steps = max(2, int(ln / (base_w * 2.4)))
            for s in range(1, steps):
                u = s / steps
                side = 1.0 if rng() > 0.5 else -1.0
                px, py = _lerp(a[0], b[0], u), _lerp(a[1], b[1], u)
                reach = base_w * (0.9 + 1.1 * rng()) * intensity
                cv.drawLine(
                    px,
                    py,
                    px + nx * side * reach + dx / ln * base_w * 0.4,
                    py + ny * side * reach + dy / ln * base_w * 0.4,
                    tick_pen.paint(alpha=0.55 * intensity),
                )


def draw_muscle_line_glow(
    cv: skia.Canvas,
    pts: list[tuple[float, float]],
    t: float,
    base_w: float,
    pulse: float = 0.0,
    intensity: float = 1.0,
    seed: int = 60,
) -> None:
    """Dramatic glowing orange working-muscle pen lines (strictly lines only, no blobs)."""
    if len(pts) < 2 or intensity <= 0.02:
        return

    wmul = 1.0 + 0.32 * pulse
    layers = (
        (base_w * 3.1 * wmul, ORANGE, 0.14 * intensity, 0.8),
        (base_w * 2.2 * wmul, ORANGE, 0.28 * intensity, 0.6),
        (base_w * 1.45 * wmul, ORANGE, 0.82 * intensity, 0.5),
        (base_w * 0.72 * wmul, ORANGE_HOT, 0.95 * intensity, 0.35),
    )
    for idx, (w, col, alpha, amp) in enumerate(layers):
        pen = Pen(t, w, col, amp * (base_w / 14.0))
        cv.drawPath(pen.poly(pts, seed + idx * 11), pen.paint(alpha=alpha))

    # Crisp parallel tension hash-lines tightly flanking the working segment (pure line aesthetic)
    if intensity > 0.4:
        hp = Pen(t, max(base_w * 0.26, 2.5), ORANGE_HOT, 0.35)
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            dx, dy = b[0] - a[0], b[1] - a[1]
            ln = math.hypot(dx, dy) or 1.0
            ux, uy = dx / ln, dy / ln
            nx, ny = -uy, ux
            for side in (-1.0, 1.0):
                off = base_w * (1.15 + 0.25 * pulse) * side
                p0 = (a[0] + ux * ln * 0.18 + nx * off, a[1] + uy * ln * 0.18 + ny * off)
                p1 = (a[0] + ux * ln * 0.82 + nx * off, a[1] + uy * ln * 0.82 + ny * off)
                cv.drawPath(hp.poly([p0, p1], seed + 90 + i + (0 if side < 0 else 5)), hp.paint(alpha=0.55 * intensity))


def draw_joint_failure_burst(
    cv: skia.Canvas,
    origin: tuple[float, float],
    t_since: float,
    scale_ref: float,
    t: float,
) -> None:
    """Red radial ink burst + pulsing fracture ring at the failing joint."""
    if t_since < 0.0:
        return
    p = _clamp(t_since / 0.55)
    fade = 1.0 - _clamp((t_since - 0.35) / 0.45)
    if fade <= 0.01:
        return

    ox, oy = origin
    # Expanding red overload ring
    r_ring = _lerp(scale_ref * 0.25, scale_ref * 1.45, ease(p))
    rp = Pen(t, max(scale_ref * 0.12 * (1.0 - 0.5 * p), 3.0), CRIMSON, 1.2)
    cv.drawCircle(ox, oy, r_ring, rp.paint(alpha=0.85 * fade))

    # Tight hot overload core at joint (keeps pen-line aesthetic)
    core_r = scale_ref * (0.14 + 0.06 * math.sin(t_since * 28.0))
    cv.drawCircle(ox, oy, core_r, Pen(t, 0, CRIMSON).paint(fill=True, alpha=0.90 * fade))
    cv.drawCircle(ox, oy, core_r * 0.45, Pen(t, 0, CRIMSON_HOT).paint(fill=True, alpha=0.98 * fade))

    # Jagged ink-fracture stress bolts + splatter (organic angles, not a uniform wheel)
    rays = 7
    ray_pen = Pen(t, max(scale_ref * 0.06, 3.0), CRIMSON, 1.0)
    rng = _mulberry32(731)
    for i in range(rays):
        ang = (2.0 * math.pi * i / rays) + (rng() - 0.5) * 0.48
        r0 = scale_ref * (0.18 + 0.18 * p)
        rm = scale_ref * (0.42 + 0.48 * ease(p))
        r1 = scale_ref * (0.68 + 0.85 * ease(p)) * (0.75 + 0.45 * rng())
        ang_j = ang + (0.28 if i % 2 == 0 else -0.28)
        p0 = (ox + math.cos(ang) * r0, oy + math.sin(ang) * r0)
        pm = (ox + math.cos(ang_j) * rm, oy + math.sin(ang_j) * rm)
        p1 = (ox + math.cos(ang) * r1, oy + math.sin(ang) * r1)
        cv.drawPath(ray_pen.poly([p0, pm, p1], 300 + i), ray_pen.paint(alpha=0.92 * fade))
        if p > 0.15:
            dr = scale_ref * (0.04 + 0.03 * rng()) * fade
            dx = ox + math.cos(ang) * (r1 + scale_ref * 0.12)
            dy = oy + math.sin(ang) * (r1 + scale_ref * 0.12)
            cv.drawCircle(dx, dy, dr, Pen(t, 0, CRIMSON).paint(fill=True, alpha=0.82 * fade))


_STAMP_SPECKS = None
_BURST_DOTS = None


def _init_stamp_particles():
    global _STAMP_SPECKS, _BURST_DOTS
    if _STAMP_SPECKS is None:
        rng = _mulberry32(4207)
        _STAMP_SPECKS = [
            ((rng() - 0.5) * 660.0, (rng() - 0.5) * 230.0, 1.2 + rng() * 3.8, rng() < 0.55)
            for _ in range(180)
        ]
    if _BURST_DOTS is None:
        rng = _mulberry32(911)
        _BURST_DOTS = [
            (rng() * math.pi * 2.0, 210.0 + rng() * 240.0, 3.0 + rng() * 6.0)
            for _ in range(28)
        ]


def draw_form_check_stamp(cv: skia.Canvas, f: int, start_frame: int, cx: float = 540.0, cy: float = 860.0) -> None:
    """Reused FORM CHECK ink stamp slam from concept_physics_lab (with overshoot + shockwave)."""
    _init_stamp_particles()
    t = _clamp((f - start_frame) / 14.0)
    if t <= 0.0:
        return

    if t < 0.65:
        u = t / 0.65
        scale = _lerp(2.6, 0.94, 1.0 - (1.0 - u) ** 3)
    else:
        u = (t - 0.65) / 0.35
        scale = _lerp(0.94, 1.0, back_out(u))
    alpha = _clamp(t / 0.25)

    # Expanding shockwave ring + splatter burst on impact
    impact_p = _clamp((f - (start_frame + 9)) / 18.0)
    if 0.0 < impact_p < 1.0:
        e_imp = 1.0 - (1.0 - impact_p) ** 3
        ring_p = skia.Paint(
            AntiAlias=True,
            Color=ORANGE,
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=_lerp(14.0, 2.0, impact_p),
        )
        ring_p.setAlphaf((1.0 - impact_p) * 0.78)
        cv.drawCircle(cx, cy, _lerp(140.0, 520.0, e_imp), ring_p)

        dot_p = skia.Paint(AntiAlias=True, Color=ORANGE)
        dot_p.setAlphaf((1.0 - impact_p) * 0.85)
        for ang, dist, r in _BURST_DOTS:
            d_cur = dist * e_imp
            cv.drawCircle(
                cx + math.cos(ang) * d_cur,
                cy + math.sin(ang) * d_cur * 0.65,
                r * (1.0 - impact_p * 0.5),
                dot_p,
            )

    cv.save()
    cv.translate(cx, cy)
    cv.rotate(-6.0)
    cv.scale(scale, scale)

    # Dark stamp backing plate
    bg_p = skia.Paint(AntiAlias=True, Color=DARK_BG)
    bg_p.setAlphaf(0.96 * alpha)
    cv.drawRoundRect(skia.Rect.MakeXYWH(-340, -125, 680, 250), 18, 18, bg_p)

    # Outer thick orange border
    ob = skia.Paint(AntiAlias=True, Color=ORANGE, Style=skia.Paint.kStroke_Style, StrokeWidth=14)
    ob.setAlphaf(alpha)
    cv.drawRoundRect(skia.Rect.MakeXYWH(-340, -125, 680, 250), 18, 18, ob)

    # Inner crisp orange border
    ib = skia.Paint(AntiAlias=True, Color=ORANGE, Style=skia.Paint.kStroke_Style, StrokeWidth=4)
    ib.setAlphaf(alpha)
    cv.drawRoundRect(skia.Rect.MakeXYWH(-318, -104, 636, 208), 10, 10, ib)

    # Anton bold uppercase "FORM CHECK"
    font = skia.Font(T.typeface("anton"), 124.0)
    font.setEdging(skia.Font.Edging.kAntiAlias)
    tw = font.measureText("FORM CHECK")
    tp = skia.Paint(AntiAlias=True, Color=INK_WHITE)
    tp.setAlphaf(alpha)
    cv.drawString("FORM CHECK", -tw / 2.0, 44.0, font, tp)

    # Distressed ink speckles
    cut_p = skia.Paint(AntiAlias=True, Color=DARK_BG)
    cut_p.setAlphaf(0.68 * alpha)
    ink_p = skia.Paint(AntiAlias=True, Color=ORANGE)
    ink_p.setAlphaf(0.38 * alpha)
    for sx, sy, sr, is_cut in _STAMP_SPECKS:
        cv.drawCircle(sx, sy, sr, cut_p if is_cut else ink_p)

    cv.restore()
