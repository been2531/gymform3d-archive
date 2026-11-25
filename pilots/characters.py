"""Original FormCheck puppet characters (Skia), driven by rig.squat_pose joints.

Each character = filled tapered capsules (mass + dark outline) over the same rig joints,
so any rig pose (squat, hinge, press, row, boxing...) can drive any character.

  INKO  - chunky ink-brush bruiser: big head, heavy brush brows, black ink topknot.
  DASH  - lean ink-line athlete: orange headband with flying tails + orange wraps.
  PIP   - round bean mascot: huge eyes, orange check-mark tuft (the FORM CHECK tick).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import skia

from . import fx_ink
from .rig import Body, squat_pose, two_bone

BG = 0xFF1B2029
INK = 0xFF07090C
WHITE = 0xFFF7F4EC
ORANGE = 0xFFFF5A1F
ORANGE_DK = 0xFFC93F0C
RED = 0xFFFF2A3B
MOUTH = 0xFF4A0D16
SWEAT = 0xFF7CCBFF
BLUSH = 0xFFFF8A8A
PLATE = 0xFF3A4252
PLATE_RIM = 0xFF6E7A8E
FLOOR_Y = 1250.0
ANKLE_X = 520.0


def paint(color, stroke=None, alpha=1.0):
    p = skia.Paint(AntiAlias=True, Color=color)
    if stroke:
        p.setStyle(skia.Paint.kStroke_Style)
        p.setStrokeWidth(stroke)
        p.setStrokeCap(skia.Paint.kRound_Cap)
        p.setStrokeJoin(skia.Paint.kRound_Join)
    p.setAlphaf(alpha)
    return p


def lerp2(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def unit(v):
    n = math.hypot(*v) or 1.0
    return (v[0] / n, v[1] / n)


def capsule(c0, r0, c1, r1):
    """Tapered capsule: two circles joined by their outer tangents."""
    a_ = skia.Path(); a_.addCircle(c0[0], c0[1], r0)
    b_ = skia.Path(); b_.addCircle(c1[0], c1[1], r1)
    out = skia.Op(a_, b_, skia.PathOp.kUnion_PathOp)
    dx, dy = c1[0] - c0[0], c1[1] - c0[1]
    dd = math.hypot(dx, dy)
    if dd > abs(r0 - r1) + 1e-3:
        th = math.atan2(dy, dx)
        al = math.acos(max(-1.0, min(1.0, (r0 - r1) / dd)))
        q = skia.Path()
        q.moveTo(c0[0] + r0 * math.cos(th + al), c0[1] + r0 * math.sin(th + al))
        q.lineTo(c1[0] + r1 * math.cos(th + al), c1[1] + r1 * math.sin(th + al))
        q.lineTo(c1[0] + r1 * math.cos(th - al), c1[1] + r1 * math.sin(th - al))
        q.lineTo(c0[0] + r0 * math.cos(th - al), c0[1] + r0 * math.sin(th - al))
        q.close()
        out = skia.Op(out, q, skia.PathOp.kUnion_PathOp)
    return out


def union(*paths):
    out = paths[0]
    for p in paths[1:]:
        out = skia.Op(out, p, skia.PathOp.kUnion_PathOp)
    return out


def shade(c, k=0.72):
    a = (c >> 24) & 255
    r, g, b = int(((c >> 16) & 255) * k), int(((c >> 8) & 255) * k), int((c & 255) * k)
    return (a << 24) | (r << 16) | (g << 8) | b


@dataclass
class CharSpec:
    key: str
    name: str
    concept: str
    signature: str
    L: dict                 # bone lengths as fraction of H (overrides rig defaults)
    r: dict                 # capsule radii as fraction of H
    head_R: float           # head radius as fraction of H
    head_sq: tuple          # head ellipse (sx, sy)
    skin: int
    shorts: int
    shoe: int
    outline: float          # outline width as fraction of H
    face: str
    H: float = 760.0
    extra: dict = field(default_factory=dict)

    def body(self) -> Body:
        b = Body(H=self.H, foot=self.L.get("foot", 0.14))
        for k, v in self.L.items():
            b.L[k] = v * self.H
        return b


CHARACTERS = {
    "inko": CharSpec(
        key="inko", name="INKO", face="inko",
        concept="Chunky ink-brush bruiser: big round head, thick tapered limbs, heavy brush brows.",
        signature="Black ink-brush topknot + brush brows (one stroke = one emotion)",
        L={"thigh": 0.235, "shin": 0.235, "torso": 0.27, "neck": 0.03, "upper_arm": 0.17, "forearm": 0.15, "foot": 0.13},
        r={"chest": 0.115, "waist": 0.09, "hip": 0.085, "neck": 0.05, "thigh0": 0.072, "thigh1": 0.052,
           "shin0": 0.056, "shin1": 0.034, "ua0": 0.055, "ua1": 0.042, "fa0": 0.044, "fa1": 0.032, "fist": 0.045,
           "shoe": 0.038},
        head_R=0.15, head_sq=(1.05, 0.96), skin=0xFFEFE4CF, shorts=0xFF2B303A, shoe=0xFF0D0F13, outline=0.016,
    ),
    "dash": CharSpec(
        key="dash", name="DASH", face="dash",
        concept="Lean ink-line athlete: long clean limbs, focused almond eyes, sporty and fast.",
        signature="Bold orange headband with flying tails + orange hand/ankle wraps",
        L={"thigh": 0.25, "shin": 0.25, "torso": 0.29, "neck": 0.05, "upper_arm": 0.18, "forearm": 0.155, "foot": 0.14},
        r={"chest": 0.08, "waist": 0.06, "hip": 0.062, "neck": 0.03, "thigh0": 0.05, "thigh1": 0.034,
           "shin0": 0.037, "shin1": 0.022, "ua0": 0.035, "ua1": 0.027, "fa0": 0.028, "fa1": 0.021, "fist": 0.03,
           "shoe": 0.028},
        head_R=0.095, head_sq=(0.92, 1.02), skin=0xFFB9C4D2, shorts=0xFF14171D, shoe=0xFFF4F1EA, outline=0.009,
    ),
    "pip": CharSpec(
        key="pip", name="PIP", face="pip",
        concept="Round bean mascot: soft egg body, stubby limbs, giant expressive eyes.",
        signature="Orange check-mark tuft on the head (the FORM CHECK tick, our logo on legs)",
        L={"thigh": 0.19, "shin": 0.19, "torso": 0.22, "neck": 0.01, "upper_arm": 0.13, "forearm": 0.11, "foot": 0.12},
        r={"chest": 0.135, "waist": 0.14, "hip": 0.125, "neck": 0.08, "thigh0": 0.07, "thigh1": 0.055,
           "shin0": 0.055, "shin1": 0.042, "ua0": 0.045, "ua1": 0.04, "fa0": 0.04, "fa1": 0.036, "fist": 0.045,
           "shoe": 0.042},
        head_R=0.17, head_sq=(1.0, 0.98), skin=0xFFF5F0E6, shorts=0xFF3B4352, shoe=0xFFFF5A1F, outline=0.013,
        extra={"shorts_len": 0.3},
    ),
}

GOOD = {"depth": 1.0, "lean": 0.0, "head": 0.0, "round_back": 0.0}
BAD_ROUND = {"depth": 0.9, "shin": 64.0, "thigh": 174.0, "lean": 24.0, "heel": 0.0, "head": 16.0, "round_back": 0.28}


def pose(spec: CharSpec, phase: float, form: dict, barbell: bool = True) -> dict:
    """Rig joints + barbell grip for this character's bone lengths."""
    body = spec.body()
    H = spec.H
    J = squat_pose(body, phase, form, FLOOR_Y, ANKLE_X)
    sh, hip = J["shoulder"], J["hip"]
    u = unit((sh[0] - hip[0], sh[1] - hip[1]))
    nb = (u[1], -u[0])  # back normal (figure faces right)
    if barbell:
        bar = (sh[0] + nb[0] * 0.06 * H + u[0] * 0.035 * H, sh[1] + nb[1] * 0.06 * H + u[1] * 0.035 * H)
        grip = (bar[0] + 0.035 * H, bar[1] + 0.015 * H)
        el, wr = two_bone(sh, grip, body.L["upper_arm"], body.L["forearm"], pick=lambda c: c[1])
        J.update(bar=bar, elbow=el, wrist=wr)
    a = math.radians(J["_head_ang"])
    R = spec.head_R * H
    J["head_c"] = (J["neck"][0] + math.cos(a) * R * 0.92, J["neck"][1] - math.sin(a) * R * 0.92)
    J["_R"] = R
    J["_tilt"] = J["_head_ang"] - 90.0
    return J


def world_bbox(spec: CharSpec, joints: list[dict]):
    xs, ys = [], []
    H = spec.H
    for J in joints:
        for k, v in J.items():
            if not k.startswith("_") and isinstance(v, tuple):
                xs.append(v[0]); ys.append(v[1])
        c, R = J["head_c"], J["_R"]
        xs += [c[0] - R * 1.3, c[0] + R * 1.25]; ys += [c[1] - R * 1.55, c[1] + R]
        if spec.key == "dash":
            xs.append(c[0] - R * 2.7)
        if "bar" in J:
            pr = 0.165 * H
            xs += [J["bar"][0] - pr, J["bar"][0] + pr]; ys += [J["bar"][1] - pr]
    return min(xs) - 0.05 * H, min(ys) - 0.03 * H, max(xs) + 0.05 * H, FLOOR_Y + 0.04 * H


# ---------------------------------------------------------------- drawing

def _fill_outline(cv, path, fill, out_w, alpha=1.0, out_col=INK):
    cv.drawPath(path, paint(fill, alpha=alpha))
    cv.drawPath(path, paint(out_col, stroke=out_w, alpha=alpha))


def _leg(spec, hip, knee, ankle):
    H, r = spec.H, spec.r
    return union(capsule(hip, r["thigh0"] * H, knee, r["thigh1"] * H),
                 capsule(knee, r["shin0"] * H, ankle, r["shin1"] * H))


def _shoe(spec, ankle, ball):
    H = spec.H
    d = unit((ball[0] - ankle[0], ball[1] - ankle[1]))
    toe = (ball[0] + d[0] * 0.03 * H, ball[1] + d[1] * 0.03 * H)
    heel = (ankle[0] - d[0] * 0.02 * H, ankle[1] + 0.012 * H)
    rs = spec.r["shoe"] * H
    return capsule(heel, rs, toe, rs * 0.8)


def _arm(spec, sh, el, wr):
    H, r = spec.H, spec.r
    p = union(capsule(sh, r["ua0"] * H, el, r["ua1"] * H), capsule(el, r["fa0"] * H, wr, r["fa1"] * H))
    f = skia.Path(); f.addCircle(wr[0], wr[1], r["fist"] * H)
    return union(p, f)


def _torso(spec, J):
    H, r = spec.H, spec.r
    hip, lum, sh, nk = J["hip"], J["lumbar"], J["shoulder"], J["neck"]
    return union(capsule(hip, r["hip"] * H, lum, r["waist"] * H),
                 capsule(lum, r["waist"] * H, sh, r["chest"] * H),
                 capsule(sh, r["neck"] * H, nk, r["neck"] * H))


def _plate(cv, spec, J, alpha=1.0):
    if "bar" not in J:
        return
    H = spec.H; c = J["bar"]; pr = 0.165 * H
    cv.drawCircle(c[0], c[1], pr, paint(PLATE, alpha=alpha))
    cv.drawCircle(c[0], c[1], pr, paint(INK, stroke=spec.outline * H, alpha=alpha))
    cv.drawCircle(c[0], c[1], pr * 0.9, paint(PLATE_RIM, stroke=0.008 * H, alpha=alpha))
    cv.drawCircle(c[0], c[1], pr * 0.3, paint(PLATE_RIM, stroke=0.006 * H, alpha=alpha))
    cv.drawCircle(c[0], c[1], pr * 0.12, paint(0xFFB8C0CC, alpha=alpha))


def _bar_end(cv, spec, J, alpha=1.0):
    """Bar sleeve end-on in front of the body (side view)."""
    if "bar" not in J:
        return
    H = spec.H; c = J["bar"]
    cv.drawCircle(c[0], c[1], 0.022 * H, paint(0xFFD9DEE6, alpha=alpha))
    cv.drawCircle(c[0], c[1], 0.022 * H, paint(INK, stroke=spec.outline * H * 0.8, alpha=alpha))


def back_curve_pts(spec, J):
    """Hip, lumbar, shoulder pushed out to the back surface of the torso capsules."""
    H, r = spec.H, spec.r
    hip, lum, sh = J["hip"], J["lumbar"], J["shoulder"]
    u = unit((sh[0] - hip[0], sh[1] - hip[1])); nb = (u[1], -u[0])
    def off(p, rad):
        return (p[0] + nb[0] * rad * H, p[1] + nb[1] * rad * H)
    return off(hip, r["hip"] * 0.9), off(lum, r["waist"]), off(sh, r["chest"] * 0.95)


def draw_character(cv, spec: CharSpec, J: dict, expr: str = "neutral", red_joint: str | None = None,
                   orange: float = 0.0, alpha: float = 1.0, t: float = 0.0, plate: bool = True, burst: bool = True):
    H = spec.H
    ow = spec.outline * H
    far_off = (0.016 * H, -0.01 * H)
    F = {k: (v[0] + far_off[0], v[1] + far_off[1]) for k, v in J.items() if not k.startswith("_") and isinstance(v, tuple)}
    far_skin = shade(spec.skin, 0.66)

    if plate:
        _plate(cv, spec, J, alpha)
    # far limbs
    _fill_outline(cv, _leg(spec, F["hip"], F["knee"], F["ankle"]), far_skin, ow, alpha)
    _fill_outline(cv, _shoe(spec, F["ankle"], F["ball"]), shade(spec.shoe, 0.7), ow, alpha)
    _fill_outline(cv, _arm(spec, F["shoulder"], F["elbow"], F["wrist"]), far_skin, ow, alpha)
    # torso
    torso = _torso(spec, J)
    _fill_outline(cv, torso, spec.skin, ow, alpha)
    # near leg + shoe
    _fill_outline(cv, _leg(spec, J["hip"], J["knee"], J["ankle"]), spec.skin, ow, alpha)
    _fill_outline(cv, _shoe(spec, J["ankle"], J["ball"]), spec.shoe, ow, alpha)
    if spec.key == "dash":  # orange ankle tape
        a = J["ankle"]; k = lerp2(a, J["knee"], 0.16)
        cv.drawPath(capsule(a, spec.r["shin1"] * H * 1.12, k, spec.r["shin1"] * H * 1.18), paint(ORANGE, alpha=alpha))
    # shorts: hip + upper half of the thigh only (keeps the torso readable)
    r = spec.r
    tip = lerp2(J["hip"], J["knee"], spec.extra.get("shorts_len", 0.5))
    sh_path = union(capsule(J["hip"], r["hip"] * H * 1.05, tip, r["thigh0"] * H * 1.08),
                    capsule(J["hip"], r["hip"] * H * 1.05, lerp2(J["hip"], J["lumbar"], 0.28), r["waist"] * H * 1.02))
    _fill_outline(cv, sh_path, spec.shorts, ow, alpha)
    # working-muscle lines (quads) - lines only
    if orange > 0.01:
        k_, h_ = J["knee"], J["hip"]
        dth = unit((k_[0] - h_[0], k_[1] - h_[1])); nrm = (dth[1], -dth[0])  # top side of the thigh
        pts = []
        for i, u in enumerate((0.5, 0.68, 0.86)):
            q = lerp2(h_, k_, u); off = r["thigh0"] * H * (0.18 + 0.12 * math.sin(math.pi * (u - 0.5) / 0.36))
            pts.append((q[0] + nrm[0] * off, q[1] + nrm[1] * off))
        fx_ink.draw_muscle_line_glow(cv, pts, t, 0.016 * H, pulse=0.6, intensity=orange * alpha, seed=61)
    # near arm
    arm = _arm(spec, J["shoulder"], J["elbow"], J["wrist"])
    _fill_outline(cv, arm, spec.skin, ow, alpha)
    if spec.key == "dash":  # orange hand wraps
        w, e = J["wrist"], J["elbow"]
        cv.drawPath(capsule(w, r["fa1"] * H * 1.25, lerp2(w, e, 0.22), r["fa1"] * H * 1.3), paint(ORANGE, alpha=alpha))
        cv.drawCircle(w[0], w[1], r["fist"] * H, paint(ORANGE, alpha=alpha))
        cv.drawCircle(w[0], w[1], r["fist"] * H, paint(INK, stroke=ow, alpha=alpha))
    # red problem joint (only the failing joint)
    if red_joint:
        jp = J[red_joint]
        if red_joint == "lumbar":  # rounded back = red curve along the back surface
            p0, pm, p1 = back_curve_pts(spec, J)
            ctrl = (2 * pm[0] - (p0[0] + p1[0]) / 2, 2 * pm[1] - (p0[1] + p1[1]) / 2)
            cp = skia.Path(); cp.moveTo(*p0); cp.quadTo(*ctrl, *p1)
            cv.drawPath(cp, paint(INK, stroke=ow * 3.4, alpha=alpha))
            cv.drawPath(cp, paint(RED, stroke=ow * 2.0, alpha=alpha))
            jp = pm
        else:
            cv.drawCircle(jp[0], jp[1], 0.03 * H, paint(RED, alpha=alpha))
        if burst:
            fx_ink.draw_joint_failure_burst(cv, jp, 0.16, 0.06 * H, t)
            for i in range(3):  # wobble marks behind the back
                rr = 0.14 * H + i * 0.035 * H
                p = skia.Path(); p.addArc(skia.Rect.MakeXYWH(jp[0] - rr, jp[1] - rr, 2 * rr, 2 * rr), 150, 60)
                cv.drawPath(p, paint(WHITE, stroke=0.007 * H, alpha=0.55 * alpha))
    draw_head(cv, spec, J["head_c"], J["_R"], J["_tilt"], expr, alpha, t)


# ---------------------------------------------------------------- heads

def draw_head(cv, spec: CharSpec, c, R, tilt_deg, expr, alpha=1.0, t=0.0):
    cv.save()
    cv.translate(c[0], c[1])
    cv.rotate(-tilt_deg)
    ow = spec.outline * spec.H
    sx, sy = spec.head_sq
    head = skia.Path(); head.addOval(skia.Rect.MakeLTRB(-R * sx, -R * sy, R * sx, R * sy))
    {"inko": _head_inko, "dash": _head_dash, "pip": _head_pip}[spec.face](cv, spec, R, head, ow, expr, alpha, t)
    cv.restore()


def _stroke_path(pts, quad=None):
    p = skia.Path(); p.moveTo(*pts[0])
    if quad:
        p.quadTo(*quad, *pts[1])
    else:
        for q in pts[1:]:
            p.lineTo(*q)
    return p


def _sweat(cv, R, alpha, x=-0.95, y=-0.55, s=1.0):
    for i, (dx, dy, k) in enumerate(((0, 0, 1.0), (-0.28, 0.38, 0.7))):
        cx, cy = (x + dx) * R, (y + dy) * R
        p = skia.Path(); r = 0.13 * R * k * s
        p.moveTo(cx, cy - r * 1.8); p.quadTo(cx + r * 1.1, cy, cx, cy + r); p.quadTo(cx - r * 1.1, cy, cx, cy - r * 1.8)
        cv.drawPath(p, paint(SWEAT, alpha=alpha)); cv.drawPath(p, paint(INK, stroke=0.035 * R, alpha=alpha))


def _head_inko(cv, spec, R, head, ow, expr, alpha, t):
    # ink-brush topknot (signature) behind the head
    tk = skia.Path()
    tk.moveTo(-0.25 * R, -0.9 * R); tk.cubicTo(-0.2 * R, -1.45 * R, -0.75 * R, -1.65 * R, -0.95 * R, -1.25 * R)
    tk.cubicTo(-0.75 * R, -1.3 * R, -0.62 * R, -1.1 * R, -0.62 * R, -0.82 * R); tk.close()
    cv.drawPath(tk, paint(INK, alpha=alpha))
    cv.drawCircle(-0.45 * R, -0.92 * R, 0.17 * R, paint(INK, alpha=alpha))
    _fill_outline(cv, head, spec.skin, ow, alpha)
    cv.drawRect(skia.Rect.MakeXYWH(-0.56 * R, -0.98 * R, 0.24 * R, 0.1 * R), paint(ORANGE, alpha=alpha))  # tie
    bw = 0.13 * R
    eyes = ((0.32 * R, -0.08 * R, 1.0), (0.74 * R, -0.1 * R, 0.82))
    for ex, ey, k in eyes:
        if expr == "shock":
            cv.drawCircle(ex, ey, 0.17 * R * k, paint(WHITE, alpha=alpha))
            cv.drawCircle(ex, ey, 0.17 * R * k, paint(INK, stroke=0.05 * R, alpha=alpha))
            cv.drawCircle(ex + 0.03 * R, ey, 0.05 * R * k, paint(INK, alpha=alpha))
            cv.drawPath(_stroke_path([(ex - 0.16 * R * k, ey - 0.42 * R), (ex + 0.16 * R * k, ey - 0.48 * R)],
                                     quad=(ex, ey - 0.62 * R)), paint(INK, stroke=bw * k, alpha=alpha))
        elif expr == "proud":
            cv.drawPath(_stroke_path([(ex - 0.12 * R * k, ey + 0.03 * R), (ex + 0.12 * R * k, ey + 0.03 * R)],
                                     quad=(ex, ey - 0.16 * R)), paint(INK, stroke=0.075 * R, alpha=alpha))
            cv.drawPath(_stroke_path([(ex - 0.17 * R * k, ey - 0.3 * R), (ex + 0.17 * R * k, ey - 0.24 * R)]),
                        paint(INK, stroke=bw * k, alpha=alpha))
        else:
            o = skia.Rect.MakeXYWH(ex - 0.075 * R * k, ey - 0.11 * R * k, 0.15 * R * k, 0.22 * R * k)
            cv.drawOval(o, paint(INK, alpha=alpha))
            cv.drawPath(_stroke_path([(ex - 0.17 * R * k, ey - 0.3 * R), (ex + 0.17 * R * k, ey - 0.3 * R)]),
                        paint(INK, stroke=bw * k, alpha=alpha))
    mx, my = 0.6 * R, 0.42 * R
    if expr == "shock":
        o = skia.Rect.MakeXYWH(mx - 0.15 * R, my - 0.13 * R, 0.3 * R, 0.36 * R)
        cv.drawOval(o, paint(MOUTH, alpha=alpha)); cv.drawOval(o, paint(INK, stroke=0.05 * R, alpha=alpha))
        _sweat(cv, R, alpha)
    elif expr == "proud":
        m = skia.Path(); m.moveTo(mx - 0.3 * R, my - 0.08 * R); m.quadTo(mx, my + 0.42 * R, mx + 0.32 * R, my - 0.12 * R); m.close()
        cv.drawPath(m, paint(WHITE, alpha=alpha)); cv.drawPath(m, paint(INK, stroke=0.05 * R, alpha=alpha))
    else:
        cv.drawPath(_stroke_path([(mx - 0.2 * R, my), (mx + 0.2 * R, my - 0.04 * R)], quad=(mx, my + 0.1 * R)),
                    paint(INK, stroke=0.055 * R, alpha=alpha))


def _head_dash(cv, spec, R, head, ow, expr, alpha, t):
    # headband tails (signature) flying behind
    wave = math.sin(t * 9.0) * 0.12
    for i, (dy, ln) in enumerate(((-0.02, 1.0), (0.14, 0.82))):
        base = (-0.88 * R, (-0.4 + dy) * R)
        pts = [base, (-1.55 * R * ln, (-0.2 + dy * 2.2 + wave) * R), (-2.35 * R * ln, (-0.5 + dy * 3.0 - wave) * R)]
        p = union(capsule(pts[0], 0.15 * R, pts[1], 0.12 * R), capsule(pts[1], 0.12 * R, pts[2], 0.06 * R))
        _fill_outline(cv, p, ORANGE if i == 0 else ORANGE_DK, ow, alpha)
    _fill_outline(cv, head, spec.skin, ow, alpha)
    cv.save(); cv.clipPath(head, doAntiAlias=True)
    cv.drawRect(skia.Rect.MakeLTRB(-2 * R, -2 * R, 2 * R, -0.62 * R), paint(INK, alpha=alpha))  # hair cap
    band = skia.Rect.MakeLTRB(-2 * R, -0.62 * R, 2 * R, -0.34 * R)
    cv.drawRect(band, paint(ORANGE, alpha=alpha))
    cv.drawLine(-2 * R, -0.34 * R, 2 * R, -0.34 * R, paint(INK, stroke=ow * 0.8, alpha=alpha))
    cv.drawLine(-2 * R, -0.62 * R, 2 * R, -0.62 * R, paint(INK, stroke=ow * 0.8, alpha=alpha))
    cv.restore()
    cv.drawPath(head, paint(INK, stroke=ow, alpha=alpha))
    cv.drawCircle(-0.88 * R, -0.48 * R, 0.12 * R, paint(ORANGE_DK, alpha=alpha))  # knot
    cv.drawCircle(-0.88 * R, -0.48 * R, 0.12 * R, paint(INK, stroke=ow * 0.8, alpha=alpha))
    # nose
    cv.drawPath(_stroke_path([(0.9 * R, -0.02 * R), (0.9 * R, 0.2 * R)], quad=(1.08 * R, 0.12 * R)),
                paint(INK, stroke=ow * 0.9, alpha=alpha))
    lw = 0.06 * R
    lw = 0.075 * R
    for ex, ey, k in ((0.34 * R, -0.06 * R, 1.45), (0.74 * R, -0.06 * R, 1.15)):
        if expr == "shock":
            cv.drawCircle(ex, ey, 0.15 * R * k, paint(WHITE, alpha=alpha))
            cv.drawCircle(ex, ey, 0.15 * R * k, paint(INK, stroke=lw * 0.8, alpha=alpha))
            cv.drawCircle(ex + 0.02 * R, ey, 0.045 * R * k, paint(INK, alpha=alpha))
        elif expr == "proud":
            cv.drawPath(_stroke_path([(ex - 0.12 * R * k, ey), (ex + 0.12 * R * k, ey)], quad=(ex, ey - 0.15 * R * k)),
                        paint(INK, stroke=lw, alpha=alpha))
        else:
            al = skia.Path(); al.moveTo(ex - 0.15 * R * k, ey); al.quadTo(ex, ey - 0.14 * R * k, ex + 0.15 * R * k, ey - 0.02 * R)
            al.quadTo(ex, ey + 0.1 * R * k, ex - 0.15 * R * k, ey); al.close()
            cv.drawPath(al, paint(WHITE, alpha=alpha)); cv.drawPath(al, paint(INK, stroke=lw * 0.7, alpha=alpha))
            cv.drawCircle(ex + 0.05 * R * k, ey - 0.02 * R, 0.052 * R * k, paint(INK, alpha=alpha))
            cv.drawPath(_stroke_path([(ex - 0.14 * R * k, ey - 0.25 * R), (ex + 0.14 * R * k, ey - 0.18 * R)]),
                        paint(INK, stroke=lw * 1.2, alpha=alpha))
    mx, my = 0.62 * R, 0.45 * R
    if expr == "shock":
        cv.drawRoundRect(skia.Rect.MakeXYWH(mx - 0.14 * R, my - 0.1 * R, 0.28 * R, 0.24 * R), 0.06 * R, 0.06 * R, paint(MOUTH, alpha=alpha))
        cv.drawRoundRect(skia.Rect.MakeXYWH(mx - 0.14 * R, my - 0.1 * R, 0.28 * R, 0.24 * R), 0.06 * R, 0.06 * R, paint(INK, stroke=lw * 0.7, alpha=alpha))
        _sweat(cv, R, alpha, x=-0.4, y=0.1, s=1.0)
    elif expr == "proud":
        m = skia.Path(); m.moveTo(mx - 0.24 * R, my - 0.06 * R); m.quadTo(mx, my + 0.3 * R, mx + 0.26 * R, my - 0.12 * R); m.close()
        cv.drawPath(m, paint(WHITE, alpha=alpha)); cv.drawPath(m, paint(INK, stroke=lw * 0.7, alpha=alpha))
    else:
        cv.drawLine(mx - 0.16 * R, my, mx + 0.18 * R, my - 0.03 * R, paint(INK, stroke=lw * 0.8, alpha=alpha))


def _head_pip(cv, spec, R, head, ow, expr, alpha, t):
    _fill_outline(cv, head, spec.skin, ow, alpha)
    # check-mark tuft (signature)
    tick = _stroke_path([(-0.32 * R, -0.98 * R), (-0.1 * R, -0.8 * R), (0.32 * R, -1.42 * R)])
    cv.drawPath(tick, paint(INK, stroke=0.24 * R + 2 * ow, alpha=alpha))
    cv.drawPath(tick, paint(ORANGE, stroke=0.24 * R, alpha=alpha))
    cv.save(); cv.clipPath(head, doAntiAlias=True)
    cv.drawPath(tick, paint(INK, stroke=0.24 * R + 2 * ow, alpha=alpha))
    cv.drawPath(tick, paint(ORANGE, stroke=0.24 * R, alpha=alpha))
    cv.restore()
    for bx in (0.12, 0.74):
        cv.drawOval(skia.Rect.MakeXYWH((bx - 0.13) * R, 0.26 * R, 0.26 * R, 0.13 * R), paint(BLUSH, alpha=0.6 * alpha))
    for ex, ey, k in ((0.2 * R, -0.12 * R, 1.0), (0.66 * R, -0.12 * R, 0.84)):
        er = 0.25 * R * k
        if expr == "proud":
            cv.drawPath(_stroke_path([(ex - er * 0.8, ey + 0.04 * R), (ex + er * 0.8, ey + 0.04 * R)], quad=(ex, ey - er * 1.1)),
                        paint(INK, stroke=0.08 * R, alpha=alpha))
            continue
        if expr == "shock":
            er *= 1.12
        cv.drawOval(skia.Rect.MakeXYWH(ex - er, ey - er * 1.12, 2 * er, 2.24 * er), paint(WHITE, alpha=alpha))
        cv.drawOval(skia.Rect.MakeXYWH(ex - er, ey - er * 1.12, 2 * er, 2.24 * er), paint(INK, stroke=0.05 * R, alpha=alpha))
        pr = er * (0.25 if expr == "shock" else 0.58)
        px = ex + er * (0.05 if expr == "shock" else 0.3)
        cv.drawCircle(px, ey + er * 0.08, pr, paint(INK, alpha=alpha))
        if expr != "shock":
            cv.drawCircle(px + pr * 0.35, ey - pr * 0.25, pr * 0.32, paint(WHITE, alpha=alpha))
    mx, my = 0.48 * R, 0.5 * R
    if expr == "shock":
        cv.drawOval(skia.Rect.MakeXYWH(mx - 0.09 * R, my - 0.08 * R, 0.18 * R, 0.22 * R), paint(MOUTH, alpha=alpha))
        cv.drawOval(skia.Rect.MakeXYWH(mx - 0.09 * R, my - 0.08 * R, 0.18 * R, 0.22 * R), paint(INK, stroke=0.04 * R, alpha=alpha))
        _sweat(cv, R, alpha, x=-0.75, y=-0.45)
    elif expr == "proud":
        m = skia.Path(); m.moveTo(mx - 0.2 * R, my - 0.05 * R); m.quadTo(mx, my + 0.32 * R, mx + 0.2 * R, my - 0.05 * R); m.close()
        cv.drawPath(m, paint(MOUTH, alpha=alpha)); cv.drawPath(m, paint(INK, stroke=0.045 * R, alpha=alpha))
        cv.drawOval(skia.Rect.MakeXYWH(mx - 0.08 * R, my + 0.06 * R, 0.16 * R, 0.09 * R), paint(0xFFFF7A8A, alpha=alpha))
    else:
        cv.drawPath(_stroke_path([(mx - 0.1 * R, my), (mx + 0.1 * R, my)], quad=(mx, my + 0.1 * R)),
                    paint(INK, stroke=0.045 * R, alpha=alpha))
