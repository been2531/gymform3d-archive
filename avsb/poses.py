"""poses — 2D 포즈 뱅크 렌더러 (잉크 스틱맨 · 100% 절차 생성).

`@formcheck.ink` 의 주인공은 계정 bio 그대로 **Stickman Guide** 다. 여기서는 그 스틱맨을
굵은 잉크 라인 + 검정 탱크 + 빨강 반바지 + 검정 캡으로 그린다(3D·이미지 생성 AI 없음).

좌표계는 **키 1.80 = 1.0** 인 몸 단위다(발바닥 y=0). 사람 비율 그대로:
발목 0.045 · 무릎 0.28 · 힙 0.53 · 어깨 0.79 · 머리중심 0.90 · 머리끝 0.98.

규칙: `Pen` 은 몸 단위 → 화면 px 변환만 담당하고, 그리기 함수는 **화면 좌표**를 받는다.
포즈는 `pose_bank.py` 가 관절 좌표로 정의하고, 같은 동작의 `clean`/결함 변형이 A vs B 카드 한 쌍이 된다.

사용:
    draw_pair(canvas, ("squat_bottom", "heels_lift"), ("squat_bottom", "clean"),
              box=(64, 700, 876, 560))
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import skia

import avsb_lib as L
import poses3d as P3

HEIGHT_U = 1.80          # 기준 키 (몸 단위 1.0)

THIGH_W = 0.098
SHIN_W = 0.074
UARM_W = 0.062
FARM_W = 0.052
NECK_W = 0.056
HEAD_R = 0.075

TORSO_DEPTH = (0.118, 0.098, 0.136, 0.132)      # hip · waist · chest · shoulder

INNER_LINE = 4.4         # 잉크 외곽선 두께(px, height=470 기준)


@dataclass
class Pose:
    """관절 좌표계 포즈. j 의 값은 (x, y) — 몸 단위(키 1.0)."""
    view: str
    j: dict
    props: tuple = ()
    marks: tuple = ()            # ((joint, "x"|"v"), ...)
    tag: str = ""
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------- helpers
def _add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def _mul(a, k):
    return (a[0] * k, a[1] * k)


def _lerp(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def _flerp(a, b, t):
    return a + (b - a) * t


def _norm(a):
    d = math.hypot(*a) or 1e-6
    return (a[0] / d, a[1] / d)


def _rot(a, deg):
    r = math.radians(deg)
    return (a[0] * math.cos(r) - a[1] * math.sin(r), a[0] * math.sin(r) + a[1] * math.cos(r))


def smooth01(t):
    t = 0.0 if t < 0 else 1.0 if t > 1 else t
    return t * t * (3 - 2 * t)


def _stroke_paint(color, alpha, width):
    p = skia.Paint(AntiAlias=True, Color=skia.Color(*color, int(alpha)))
    p.setStyle(skia.Paint.kStroke_Style)
    p.setStrokeWidth(width)
    p.setStrokeJoin(skia.Paint.kRound_Join)
    p.setStrokeCap(skia.Paint.kRound_Cap)
    return p


class Pen:
    """몸 단위 → 화면 px 변환 + 브러시."""

    def __init__(self, canvas, cx, ground, scale, alpha=255, tint=None):
        self.c = canvas
        self.cx = cx
        self.ground = ground
        self.s = scale                        # px per body unit
        self.alpha = alpha
        self.tint = tint
        self.ink_w = max(2.0, scale * 0.0105)

    def pt(self, p):
        return (self.cx + p[0] * self.s, self.ground - p[1] * self.s)

    def w(self, u):
        return u * self.s

    def col(self, color, alpha=None):
        a = self.alpha if alpha is None else alpha
        if self.tint:
            color = tuple(int(c * (1 - self.tint[1]) + t * self.tint[1])
                          for c, t in zip(color, self.tint[0]))
        return color, a

    # ---- 브러시(화면 좌표)
    def line(self, p0, p1, w, color, alpha=None):
        col, a = self.col(color, alpha)
        L.thick_line(self.c, p0, p1, w, col, a)

    def disc(self, p, r, color, alpha=None):
        col, a = self.col(color, alpha)
        L.dot(self.c, p[0], p[1], r, col, a)

    def stroke(self, pts, widths, color, alpha=None):
        col, a = self.col(color, alpha)
        ink, ia = self.col(L.INKLINE, alpha)
        for i in range(len(pts) - 1):
            self.line(pts[i], pts[i + 1], widths[i] + 2 * self.ink_w, ink, ia)
        for p, w in zip(pts, widths):
            self.disc(p, w / 2 + self.ink_w, ink, ia)
        for i in range(len(pts) - 1):
            self.line(pts[i], pts[i + 1], widths[i], col, a)
        for p, w in zip(pts, widths):
            self.disc(p, w / 2, col, a)

    def shade(self, pts, w, alpha=60):
        col, a = self.col(L.SKIN_DK, int(alpha * self.alpha / 255))
        for i in range(len(pts) - 1):
            L.thick_line(self.c, pts[i], pts[i + 1], w, col, a)

    def path(self, pts, color, alpha=None, stroke_color=None, sw=None):
        col, a = self.col(color, alpha)
        path = skia.Path()
        path.moveTo(*pts[0])
        for q in pts[1:]:
            path.lineTo(*q)
        path.close()
        self.c.drawPath(path, L.alpha_paint(col, a))
        if stroke_color is not None:
            sc, sa = self.col(stroke_color, alpha)
            self.c.drawPath(path, _stroke_paint(sc, sa, sw if sw else self.ink_w * 2))


# ---------------------------------------------------------------- parts (screen coords)
def _shoe(pen: Pen, ankle, ang_deg, scale=1.0):
    """발목 기준 신발 폴리곤(옆모습). ang_deg 만큼 발목에서 회전한다."""
    local = [(-0.042, -0.052), (0.058, -0.052), (0.076, -0.040), (0.072, -0.026),
             (0.028, -0.014), (-0.018, -0.008), (-0.046, -0.022), (-0.048, -0.040)]
    pts = [_add(ankle, _rot((x * pen.s * scale, y * pen.s * scale), ang_deg)) for x, y in local]
    pen.path(pts, L.SHOE, stroke_color=L.INKLINE, sw=pen.ink_w * 1.4)
    # 밑창(얇은 어두운 띠)
    sole = [pts[0], pts[1], _lerp(pts[1], pts[2], 0.55), _lerp(pts[0], pts[6], 0.55)]
    pen.path(sole, (14, 14, 16))


def _hand(pen: Pen, wrist, r=0.028):
    pen.disc(wrist, pen.w(r) + pen.ink_w, L.INKLINE)
    pen.disc(wrist, pen.w(r), L.SKIN)


def _torso_side(pen: Pen, hip, shoulder, bulge_px=0.0, n=16):
    """척추 곡선(힙→어깨)을 따라 앞/뒤 외곽선을 만든다. bulge>0 이면 등이 뒤로 둥글다."""
    spine = []
    for i in range(n + 1):
        t = i / n
        p = _lerp(hip, shoulder, t)
        spine.append((p[0] - bulge_px * math.sin(math.pi * t), p[1]))
    d_hip, d_waist, d_chest, d_sh = (pen.w(d) for d in TORSO_DEPTH)
    front, back = [], []
    for i, p in enumerate(spine):
        t = i / n
        tangent = _sub(spine[min(n, i + 1)], spine[max(0, i - 1)])
        u = _norm((tangent[1], -tangent[0]))          # 몸 앞쪽 법선(+x)
        if t < 0.42:
            depth = _flerp(d_hip, d_waist, smooth01(t / 0.42))
        elif t < 0.76:
            depth = _flerp(d_waist, d_chest, smooth01((t - 0.42) / 0.34))
        else:
            depth = _flerp(d_chest, d_sh, smooth01((t - 0.76) / 0.24))
        h = depth / 2
        front.append(_add(p, _mul(u, h)))
        back.append(_sub(p, _mul(u, h)))
    return front, back


def _shorts_side(pen: Pen, hip, knee, back_hip, front_hip, drop=0.112):
    """허벅지를 감싸는 반바지(빨강) — 허벅지 축에 맞춘 사각 패널 + 밑단."""
    thigh_dir = _norm(_sub(knee, hip))
    side = _norm((thigh_dir[1], -thigh_dir[0]))
    half = pen.w(THIGH_W / 2 * 1.06)
    top = _sub(hip, _mul(thigh_dir, pen.w(0.022)))
    bot = _add(hip, _mul(thigh_dir, pen.w(drop)))
    u = _mul(side, half)
    pts = [_sub(top, u), _add(top, u), _add(bot, u), _sub(bot, u)]
    pen.path(pts, L.SHORTS, stroke_color=L.INKLINE, sw=pen.ink_w * 1.5)
    pen.line(_add(bot, _mul(u, -0.9)), _add(bot, _mul(u, 0.9)), pen.w(0.008), (168, 38, 30), 200)


def _head(pen: Pen, head, face="calm", cap=True):
    r = pen.w(HEAD_R)
    hx, hy = head
    neck = (hx - pen.w(0.010), hy + r * 0.80)
    pen.line(neck, (hx, hy + r * 1.05), pen.w(NECK_W), L.SKIN)
    pen.disc(head, r + pen.ink_w, L.INKLINE)
    pen.disc(head, r, L.SKIN)
    pen.disc((hx - r * 0.50, hy + r * 0.12), r * 0.16, L.SKIN_DK)
    ex, ey = hx + r * 0.44, hy + r * 0.04
    pen.disc((ex, ey), max(1.8, r * 0.095), L.INKLINE)
    if face == "effort":
        pen.line((hx + r * 0.30, hy + r * 0.38), (hx + r * 0.60, hy + r * 0.30),
                 max(1.6, r * 0.11), L.INKLINE)
    else:
        pen.line((hx + r * 0.24, hy + r * 0.34), (hx + r * 0.56, hy + r * 0.40),
                 max(1.6, r * 0.09), L.INKLINE)
    pen.disc((hx + r * 0.86, hy - r * 0.02), max(1.5, r * 0.07), L.SKIN_DK)
    if cap:
        _cap(pen, head, r)


def _cap(pen: Pen, head, r):
    hx, hy = head
    crown = skia.Path()
    crown.moveTo(hx - r * 0.99, hy - r * 0.04)
    crown.addArc(skia.Rect.MakeLTRB(hx - r * 1.05, hy - r * 1.14, hx + r * 1.05, hy + r * 0.98),
                 180, 180)
    crown.close()
    pen.c.drawPath(crown, L.alpha_paint(L.CAP, pen.alpha))
    pen.c.drawPath(crown, _stroke_paint(L.INKLINE, pen.alpha, pen.ink_w * 1.5))
    brim = skia.Path()
    brim.moveTo(hx + r * 0.12, hy - r * 0.62)
    brim.quadTo(hx + r * 1.26, hy - r * 0.56, hx + r * 1.20, hy - r * 0.28)
    brim.quadTo(hx + r * 0.60, hy - r * 0.30, hx - r * 0.20, hy - r * 0.34)
    brim.close()
    pen.c.drawPath(brim, L.alpha_paint(L.CAP, pen.alpha))
    pen.c.drawPath(brim, _stroke_paint(L.INKLINE, pen.alpha, pen.ink_w * 1.1))


def _deltoid(pen: Pen, p, r=0.036):
    rr = pen.w(r)
    pen.disc(p, rr, L.SKIN)
    pen.shade([_add(p, (-rr * 0.22, rr * 0.18)), _add(p, (rr * 0.06, -rr * 0.22))],
              max(1.2, rr * 0.15))


# ---------------------------------------------------------------- props (body units)
def _floor(pen: Pen, width=1.05):
    col, a = pen.col((126, 130, 138), int(230 * pen.alpha / 255))
    L.thick_line(pen.c, pen.pt((-width / 2, 0)), pen.pt((width / 2, 0)),
                 max(1.8, 2.4 * pen.s / 260), col, a)
    cxp = pen.pt((0, 0))[0]
    p = skia.Paint(AntiAlias=True, Color=skia.Color(120, 96, 74, 46))
    p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 14 * pen.s / 240))
    pen.c.drawOval(skia.Rect.MakeXYWH(cxp - 0.30 * pen.s, pen.pt((0, 0))[1] - 0.022 * pen.s,
                                      0.60 * pen.s, 0.044 * pen.s), p)


def _barbell(pen: Pen, y, *, x0=-0.40, x1=0.44, plate_r=0.075, alpha=255):
    L.thick_line(pen.c, pen.pt((x0, y)), pen.pt((x1, y)), max(2.0, 0.014 * pen.s),
                 (176, 180, 188), alpha)
    for px in (x0 + 0.055, x1 - 0.055):
        cxp = pen.pt((px, y))
        rr = plate_r * pen.s
        pen.disc(cxp, rr + pen.ink_w * 0.7, L.INKLINE, alpha)
        pen.disc(cxp, rr, (54, 56, 62), alpha)
        L.ring(pen.c, cxp[0], cxp[1], rr * 0.60, (100, 104, 112), max(1.6, rr * 0.11), alpha)


def _dumbbell(pen: Pen, wrist, deg=0.0, alpha=255):
    c = pen.pt(wrist)
    u = _rot((0, 1), deg)
    L.thick_line(pen.c, _sub(c, _mul(u, 0.035 * pen.s)), _add(c, _mul(u, 0.035 * pen.s)),
                 max(2.0, 0.012 * pen.s), (64, 66, 72), alpha)
    for s in (-1, 1):
        q = _add(c, _mul(u, s * 0.062 * pen.s))
        pen.disc(q, 0.038 * pen.s + pen.ink_w * 0.6, L.INKLINE, alpha)
        pen.disc(q, 0.038 * pen.s, (58, 60, 66), alpha)


def _bench(pen: Pen, y, x0=-0.34, x1=0.36, h=0.075, alpha=255):
    L.thick_line(pen.c, pen.pt((x0, y)), pen.pt((x1, y)), h * pen.s, (44, 46, 52), alpha)
    L.thick_line(pen.c, pen.pt((x0, y)), pen.pt((x1, y)), (h - 0.014) * pen.s, (78, 64, 55), alpha)
    for lx in (x0 + 0.05, x1 - 0.05):
        L.thick_line(pen.c, pen.pt((lx, y - h / 2)), pen.pt((lx, 0)), max(2.0, 0.022 * pen.s),
                     (58, 60, 66), alpha)


def _pullup_bar(pen: Pen, y, alpha=255):
    L.thick_line(pen.c, pen.pt((-0.50, y)), pen.pt((0.50, y)), max(2.6, 0.020 * pen.s),
                 (176, 180, 188), alpha)
    for sx in (-1, 1):
        L.thick_line(pen.c, pen.pt((sx * 0.50, y)), pen.pt((sx * 0.50, y - 0.10)),
                     max(2.0, 0.012 * pen.s), (110, 114, 122), alpha)


# ---------------------------------------------------------------- views
def _focus_ring(pen: Pen, pose: Pose):
    """결함 지점 표시: 주황 점선 링 (폼 체크 문법)."""
    ring_spec = pose.extra.get("ring")
    if not ring_spec:
        return
    x, y, r = ring_spec
    c = pen.pt((x, y))
    rr = r * pen.s
    n = 26
    for i in range(n):
        if i % 2:
            continue
        a0 = 360.0 * i / n
        arc = skia.Path()
        arc.addArc(skia.Rect.MakeLTRB(c[0] - rr, c[1] - rr, c[0] + rr, c[1] + rr), a0, 360.0 / n)
        pen.c.drawPath(arc, _stroke_paint(L.ORANGE, int(225 * pen.alpha / 255), max(2.0, rr * 0.10)))


def _draw_marks(pen: Pen, pose: Pose, joints):
    for name, kind in pose.marks:
        p = joints.get(name)
        if p is None:
            continue
        q = pen.pt(p)
        r = 0.055 * pen.s
        if kind == "x":
            L.cross_mark(pen.c, q[0], q[1], r, L.RED, max(4, r * 0.30), pen.alpha)
        else:
            L.check_mark(pen.c, q[0], q[1], r, L.GREEN, max(4, r * 0.30), pen.alpha)


def draw_side(pen: Pen, pose: Pose):
    j = pose.j
    S = {k: pen.pt(v) for k, v in j.items() if isinstance(v, tuple)}
    ankle, knee, hip = S["ankle"], S["knee"], S["hip"]
    shoulder, elbow, wrist = S["shoulder"], S["elbow"], S["wrist"]
    bulge = j.get("bulge", 0.0) * pen.s
    face = j.get("face", "calm")
    foot_deg = j.get("foot", 0.0)
    far = 0.022

    front, back = _torso_side(pen, hip, shoulder, bulge)

    # 반대쪽 다리·팔(뒤) — 포즈가 직접 지정(far_*)하거나 살짝 뒤로 오프셋
    f_ankle = S.get("far_ankle", _add(ankle, (-far * 0.7 * pen.s, 0.003 * -pen.s)))
    f_knee = S.get("far_knee", _add(knee, (-far * pen.s, 0.006 * pen.s)))
    f_hip = S.get("far_hip", _add(hip, (-far * 0.5 * pen.s, 0.008 * pen.s)))
    pen.stroke([f_hip, f_knee, f_ankle],
               [pen.w(THIGH_W * 0.94), pen.w(SHIN_W * 0.94)], L.SKIN_DK)
    _shoe(pen, f_ankle, j.get("far_foot", foot_deg))
    pen.stroke([S.get("far_shoulder", _add(shoulder, (-far * pen.s, 0.004 * pen.s))),
                S.get("far_elbow", _add(elbow, (-far * 1.3 * pen.s, 0.002 * pen.s))),
                S.get("far_wrist", _add(wrist, (-far * 1.3 * pen.s, 0.0)))],
               [pen.w(UARM_W * 0.92), pen.w(FARM_W * 0.92)], L.SKIN_DK)

    # 상체(탱크) — 다리·반바지보다 먼저 그려 몸통 뒤로 보내고, 어깨를 둥글게 덮는다
    torso = list(front) + list(reversed(back))
    pen.path(torso, L.TANK, stroke_color=L.INKLINE, sw=pen.ink_w * 1.8)
    pen.disc(shoulder, pen.w(TORSO_DEPTH[3]) / 2, L.TANK)
    sc, sa = pen.col(L.INKLINE)
    L.ring(pen.c, shoulder[0], shoulder[1], pen.w(TORSO_DEPTH[3]) / 2, sc, pen.ink_w * 1.8, sa)
    hi = [_lerp(front[9], front[12], 0.18), _lerp(front[8], front[11], 0.55)]
    pen.line(hi[0], hi[1], pen.w(0.028), L.TANK_HI, 110)
    pen.shade([_lerp(front[6], front[11], 0.08), _lerp(front[6], front[11], 0.92)],
              pen.w(0.013), 30)

    # 앞쪽 다리 + 반바지 (몸통 위로)
    pen.stroke([hip, knee, ankle], [pen.w(THIGH_W), pen.w(SHIN_W)], L.SKIN)
    pen.disc(knee, pen.w(SHIN_W) * 0.52, L.SKIN)
    _shoe(pen, ankle, foot_deg)
    _shorts_side(pen, hip, knee, back[0], front[0])

    # 앞쪽 팔
    pen.stroke([shoulder, elbow, wrist], [pen.w(UARM_W), pen.w(FARM_W)], L.SKIN)
    _deltoid(pen, shoulder)
    _hand(pen, wrist)
    pen.shade([_lerp(shoulder, elbow, 0.30), _lerp(shoulder, elbow, 0.60)], pen.w(0.016), 46)

    _head(pen, S["head"], face=face)
    _draw_marks(pen, pose, j)
    _focus_ring(pen, pose)


def draw_front(pen: Pen, pose: Pose):
    j = pose.j
    S = {k: pen.pt(v) for k, v in j.items() if isinstance(v, tuple)}
    hip_y = pen.ground - j["hip_y"] * pen.s
    sh_y = pen.ground - j["shoulder_y"] * pen.s
    hip_w = pen.w(j.get("hip_w", 0.20))
    sh_w = pen.w(j.get("sh_w", 0.31))
    face = j.get("face", "calm")
    cx = pen.cx

    for side in ("l", "r"):
        knee, ankle = S[f"knee_{side}"], S[f"ankle_{side}"]
        hip = (cx - hip_w / 2 if side == "l" else cx + hip_w / 2, hip_y)
        pen.stroke([hip, knee, ankle], [pen.w(THIGH_W * 1.03), pen.w(SHIN_W * 1.06)], L.SKIN)
        rr = pen.w(0.030)
        rrx, rry = rr * 1.55, rr * 1.05
        pen.c.drawOval(skia.Rect.MakeXYWH(ankle[0] - rrx, ankle[1] + pen.w(0.012) - rry,
                                          rrx * 2, rry * 2),
                       L.alpha_paint(L.INKLINE, pen.alpha))
        pen.c.drawOval(skia.Rect.MakeXYWH(ankle[0] - rrx + pen.ink_w, ankle[1] + pen.w(0.012) - rry + pen.ink_w,
                                          rrx * 2 - 2 * pen.ink_w, rry * 2 - 2 * pen.ink_w),
                       L.alpha_paint(L.SHOE, pen.alpha))

    shorts = [(cx - hip_w / 2 - pen.w(0.024), hip_y - pen.w(0.030)),
              (cx + hip_w / 2 + pen.w(0.024), hip_y - pen.w(0.030)),
              (cx + hip_w / 2 + pen.w(0.030), hip_y + pen.w(0.072)),
              (cx - hip_w / 2 - pen.w(0.030), hip_y + pen.w(0.072))]
    pen.path(shorts, L.SHORTS, stroke_color=L.INKLINE, sw=pen.ink_w * 1.7)

    wy = hip_y + (sh_y - hip_y) * 0.40
    waist = (hip_w + sh_w) / 2 * 0.80
    torso = [(cx - sh_w / 2, sh_y), (cx + sh_w / 2, sh_y), (cx + waist / 2, wy),
             (cx + hip_w / 2 + pen.w(0.03), hip_y), (cx - hip_w / 2 - pen.w(0.03), hip_y),
             (cx - waist / 2, wy)]
    pen.path(torso, L.TANK, stroke_color=L.INKLINE, sw=pen.ink_w * 1.8)

    for side in ("l", "r"):
        elb, wr = S[f"elbow_{side}"], S[f"wrist_{side}"]
        sh = (cx - sh_w / 2 + pen.w(0.020) if side == "l" else cx + sh_w / 2 - pen.w(0.020),
              sh_y + pen.w(0.006))
        pen.stroke([sh, elb, wr], [pen.w(UARM_W), pen.w(FARM_W)], L.SKIN)
        _deltoid(pen, sh)
        _hand(pen, wr)

    pen.line((cx, sh_y - pen.w(0.008)), (cx, sh_y - pen.w(0.055)), pen.w(NECK_W), L.SKIN)
    head = S["head"]
    r = pen.w(HEAD_R)
    hx, hy = head
    pen.disc(head, r + pen.ink_w, L.INKLINE)
    pen.disc(head, r, L.SKIN)
    for sx in (-1, 1):
        L.dot(pen.c, hx + sx * r * 0.36, hy - r * 0.08, max(1.6, r * 0.085), L.INKLINE, pen.alpha)
    if face == "effort":
        L.thick_line(pen.c, (hx - r * 0.20, hy + r * 0.34), (hx + r * 0.20, hy + r * 0.34),
                     max(1.6, r * 0.10), L.INKLINE, pen.alpha)
    else:
        pen.c.drawArc(skia.Rect.MakeLTRB(hx - r * 0.24, hy + r * 0.14, hx + r * 0.24, hy + r * 0.46),
                      20, 140, False, _stroke_paint(L.INKLINE, pen.alpha, max(1.6, r * 0.09)))
    crown = skia.Path()
    crown.moveTo(hx - r * 1.0, hy - r * 0.06)
    crown.addArc(skia.Rect.MakeLTRB(hx - r * 1.05, hy - r * 1.16, hx + r * 1.05, hy + r * 0.96),
                 180, 180)
    crown.close()
    pen.c.drawPath(crown, L.alpha_paint(L.CAP, pen.alpha))
    pen.c.drawPath(crown, _stroke_paint(L.INKLINE, pen.alpha, pen.ink_w * 1.5))
    brim = skia.Rect.MakeLTRB(hx - r * 0.94, hy - r * 0.26, hx + r * 0.94, hy + r * 0.02)
    pen.c.drawRoundRect(brim, r * 0.12, r * 0.12, L.alpha_paint(L.CAP, pen.alpha))
    pen.c.drawRoundRect(brim, r * 0.12, r * 0.12,
                        _stroke_paint(L.INKLINE, pen.alpha, pen.ink_w * 1.0))
    _draw_marks(pen, pose, j)
    _focus_ring(pen, pose)


# ---------------------------------------------------------------- fit
def pose_extent(pose: Pose, props=True):
    """몸 단위 바운딩 박스 — 카드 안에 자동으로 맞추기 위한 값.

    props=False 는 **몸만** 본다: 바벨처럼 카드보다 긴 소품은 화면 밖으로 잘려 나가는 게
    정상이고, 그 폭에 맞춰 몸을 줄이면 인물이 우스꽝스럽게 작아진다.
    """
    xs, ys = [], []
    for k, v in pose.j.items():
        if not isinstance(v, tuple):
            continue
        pad = HEAD_R + 0.02 if k == "head" else 0.02
        xs += [v[0] - pad, v[0] + pad]
        ys += [v[1] - pad, v[1] + pad]
    for pr in (pose.props if props else ()):
        if isinstance(pr, str):
            if pr == "floor":
                ys.append(0.0)
            continue
        kind = pr[0]
        if kind == "barbell":
            y, x0, x1, r = pr[1], pr[2], pr[3], pr[4]
            off = pr[5] if len(pr) > 5 else 0.0
            xs += [x0 + off, x1 + off]
            ys += [y - r, y + r]
        elif kind == "bench":
            xs += [pr[2], pr[3]]
            ys.append(0.0)
        elif kind == "pullup":
            xs += [-0.50, 0.50]
            ys.append(pr[1])
        elif kind == "dumbbell":
            y = pr[1][1]
            xs += [pr[1][0] - 0.08, pr[1][0] + 0.08]
            ys += [y - 0.08, y + 0.08]
    for k in ("ankle", "far_ankle", "ankle_l", "ankle_r"):
        if k in pose.j:
            a = pose.j[k]
            xs += [a[0] - 0.10, a[0] + 0.20]
            ys.append(a[1] - 0.09)
    if not xs:
        return (0.0, 0.0, 1.0, 0.0)
    return (min(xs), min(ys), max(xs), max(ys))


def _union_extent(a: Pose, b: Pose):
    ea, eb = pose_extent(a, props=False), pose_extent(b, props=False)
    return (min(ea[0], eb[0]), min(ea[1], eb[1]), max(ea[2], eb[2]), max(ea[3], eb[3]))


def fit_pair(pose_a: Pose, pose_b: Pose, box, pad=16, gap_ref=None):
    """A·B 두 포즈를 **같은 축척**으로 한 상자에 맞춘다(같은 순간의 두 사람).

    반환: (scale_px_per_unit, ground_y, cx_a, cx_b).
    """
    x0, y0, w, h = box
    ex, ey0, ex1, ey1 = _union_extent(pose_a, pose_b)
    # 두 포즈가 좌우로 나뉘어 서므로 폭은 **한 칸** 기준으로 본다
    half_w = (w - gap_ref[0]) / 2 if gap_ref else w
    ba, bb = pose_extent(pose_a, props=False), pose_extent(pose_b, props=False)
    s_pair = min((half_w - pad * 2) / max(ba[2] - ba[0], 1e-3),
                 (half_w - pad * 2) / max(bb[2] - bb[0], 1e-3),
                 (h - pad * 2) / max(ey1 - ey0, 1e-3))
    s = s_pair
    ground = y0 + h - pad + ey0 * s
    ea, eb = pose_extent(pose_a, props=False), pose_extent(pose_b, props=False)
    ca = x0 + w / 2 - (ea[0] + ea[2]) / 2 * s
    cb = x0 + w / 2 - (eb[0] + eb[2]) / 2 * s
    return s, ground, ca, cb


def _draw_props(pen: Pen, pose: Pose):
    a = pen.alpha
    for pr in pose.props:
        if isinstance(pr, str):
            if pr == "floor":
                _floor(pen, width=pose.extra.get("floor_w", 1.05))
            continue
        kind = pr[0]
        if kind == "barbell":
            off = pr[5] if len(pr) > 5 else 0.0
            _barbell(pen, pr[1], x0=pr[2] + off, x1=pr[3] + off, plate_r=pr[4], alpha=a)
        elif kind == "dumbbell":
            _dumbbell(pen, pr[1], pr[2], alpha=a)
        elif kind == "bench":
            _bench(pen, pr[1], x0=pr[2], x1=pr[3], alpha=a)
        elif kind == "pullup":
            _pullup_bar(pen, pr[1], alpha=a)


def _render(pen: Pen, pose: Pose, marks=True):
    if not marks:
        pose = Pose(pose.view, pose.j, pose.props, (), pose.tag, pose.extra)
    (draw_side if pose.view == "side" else draw_front)(pen, pose)


def draw_pose(canvas, name, variant="clean", *, box, pad=16, alpha=255, props=True,
              marks=True, tint=None, pair_with=None):
    """포즈 하나를 상자(box=(x,y,w,h))에 맞춰 그린다.

    pair_with=(name, variant) 를 주면 그 포즈와 **같은 축척·같은 지면**으로 맞춘다.
    """
    from pose_bank import get_pose                      # 늦은 import(순환 방지)
    pose = get_pose(name, variant)
    other = get_pose(*pair_with) if pair_with else pose
    s, ground, cx, _ = fit_pair(pose, other, box, pad)
    pen = Pen(canvas, cx, ground, s, alpha=alpha, tint=tint)
    canvas.save()
    canvas.clipRect(skia.Rect.MakeXYWH(*box))
    if props:
        _draw_props(pen, pose)
    _render(pen, pose, marks)
    canvas.restore()
    return dict(scale=s, ground=ground, cx=cx)


CARD_3D = (16, 17, 21)          # 3D 뱅크 카드 바탕(스튜디오 다크)


def uses_bank(a, b=None):
    """이 짝이 CC0 3D 뱅크에 있으면 True (없으면 절차 스틱맨 폴백)."""
    if a is None:
        return False
    if b is None:
        return P3.has(*a)
    return P3.has(*a) and P3.has(*b)


def card_fill(a=None, b=None):
    """카드 바탕색 — 3D 뱅크는 다크, 스틱맨은 종이색."""
    if a is not None and uses_bank(a, b):
        return CARD_3D
    return L.PAPER


def draw_pair(canvas, a, b, *, box, gap=18, pad=16, alpha=255, props=True, order="AB"):
    """A/B 두 포즈를 상자 안에 좌우로 나눠 **같은 축척·같은 지면**으로 그린다.

    a, b = (pose_name, variant). order 로 좌우를 바꾼다. 반환: 각 칸의 (cx, scale, ground).
    3D 뱅크에 짝이 있으면 `poses3d` 가 미터 단위로 그리고, 없으면 절차 스틱맨으로 그린다.
    """
    if uses_bank(a, b):
        P3.draw_pair(canvas, a, b, box=box, gap=gap, pad=pad, alpha=alpha)
        return []
    from pose_bank import get_pose
    pa, pb = get_pose(*a), get_pose(*b)
    left, right = (pa, pb) if order == "AB" else (pb, pa)
    x0, y0, w, h = box
    half = (w - gap) / 2
    s, ground, _, _ = fit_pair(pa, pb, (x0, y0, w, h), pad, gap_ref=(gap,))
    out = []
    for pose, x_side in ((left, 0), (right, 1)):
        e = pose_extent(pose, props=False)
        cx = x0 + x_side * (half + gap) + half / 2 - (e[0] + e[2]) / 2 * s
        pen = Pen(canvas, cx, ground, s, alpha=alpha)
        canvas.save()
        canvas.clipRect(skia.Rect.MakeXYWH(x0 + x_side * (half + gap), y0, half, h))
        if props:
            _draw_props(pen, pose)
        _render(pen, pose)
        canvas.restore()
        out.append(dict(cx=cx, scale=s, ground=ground, pose=pose.tag))
    return out


def joint_screen(name, variant, joint, *, cx, ground, scale):
    """QC·마크 배치용: 관절의 화면 좌표."""
    from pose_bank import get_pose
    pose = get_pose(name, variant)
    p = pose.j[joint]
    return (cx + p[0] * scale, ground - p[1] * scale)
