"""GenPuppet: generic rig for GENERATED characters - no per-character hand tuning.

Input contract (what the image prompt asks for):
  heads sheet: 3 heads in one row (neutral, shock, proud), side view facing right, neck included
  body sheet : 3x2 grid (torso no arms | upper arm | forearm+fist) / (thigh | shin | shoe), limbs vertical
Everything else is measured from the art: anchors at the rounded ends, bone lengths, shoe collar, head scale.
Seams: joint caps are de-outlined (fill colour inside the cap circle) and ONE outline pass (dilated
silhouettes of the whole near side) is drawn under all fills, so joints merge like one drawing.
Far side: flat darker tone + kept ink lines (no muddy tint).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import skia
from PIL import Image

from . import fx_ink
from .gen_cutout import segment
from .rig import Body, SOLE_Y, squat_pose

INK = 0xFF0A0B0E
SAMP = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)


def to_skia(arr: np.ndarray) -> skia.Image:
    return skia.Image.fromarray(np.ascontiguousarray(arr), colorType=skia.kRGBA_8888_ColorType)


def _rows(al):
    return np.nonzero((al > 127).any(axis=1))[0]


def _row_c(al, y):
    xs = np.nonzero(al[int(y)] > 127)[0]
    return (float(xs.min() + xs.max()) / 2, float(xs.max() - xs.min()) / 2) if len(xs) else (al.shape[1] / 2, 0.0)


def end_anchor(al, side):
    """Joint centre inside a rounded end: one half-width in from the tip, on the limb's centreline."""
    ys = _rows(al); h = ys.max() - ys.min()
    tip = ys.min() if side == "top" else ys.max()
    probe = tip + (0.12 * h if side == "top" else -0.12 * h)
    _, r = _row_c(al, probe)
    r = min(r, 0.28 * h)
    y = tip + r if side == "top" else tip - r
    x, _ = _row_c(al, y)
    return (x, float(y)), r


def _inpaint(a, hole, iters=14):
    """Fill `hole` pixels from known (non-hole, opaque) neighbours, growing inward (push-pull lite)."""
    rgb = a[:, :, :3].astype(np.float32)
    known = (~hole) & (a[:, :, 3] > 127)
    for _ in range(iters):
        if not (hole & ~known).any():
            break
        acc = np.zeros_like(rgb); cnt = np.zeros(hole.shape, np.float32)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            k = np.roll(known, (dy, dx), axis=(0, 1)); c = np.roll(rgb, (dy, dx), axis=(0, 1))
            acc += c * k[:, :, None]; cnt += k
        grow = hole & ~known & (cnt > 0)
        rgb[grow] = acc[grow] / cnt[grow][:, None]
        known = known | grow
    out = a.copy(); out[:, :, :3] = rgb.clip(0, 255).astype(np.uint8)
    return out


def deoutline_cap(arr, c, r, k=1.15):
    """Ink outline inside a joint cap -> its neighbouring fill colours (the outline pass redraws the
    silhouette edge), so overlapping joints merge with no seam ring."""
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    d2 = (xx - c[0]) ** 2 + (yy - c[1]) ** 2
    cap = d2 <= (r * k) ** 2
    rgbmax = arr[:, :, :3].max(axis=2)
    solid = arr[:, :, 3] > 40
    fill = cap & solid & (rgbmax >= 150)
    if fill.sum() < 20 or np.median(rgbmax[cap & (arr[:, :, 3] > 127)]) < 110:
        return arr.copy()           # dark garment cap: outline and fill are both dark, no seam to hide
    edge = cap & solid & (rgbmax < 150) & (d2 >= (r * 0.45) ** 2)    # incl. anti-aliased fringe
    out = _inpaint(arr, edge) if edge.any() else arr.copy()
    out[edge, 3] = np.maximum(out[edge, 3], 255 * (d2[edge] <= (r * 1.0) ** 2))
    return out


def flat_far(arr, k=0.3, base=(30, 35, 46)):
    """Far-side version: every fill -> a cool dark flat tone of itself (colour*k + slate), ink lines kept.
    Reads as 'behind' without the muddy brown multiply look."""
    a = arr.copy(); rgb = a[:, :, :3].astype(np.float32)
    dark = rgb.max(axis=2) < 70
    solid = a[:, :, 3] > 127
    lum = rgb.mean(axis=2, keepdims=True)
    desat = rgb * 0.55 + lum * 0.45
    q = (np.round(desat / 40.0) * 40.0) * k + np.array(base, np.float32)   # posterise -> flat
    a[:, :, :3] = np.where((solid & ~dark)[:, :, None], q, rgb).clip(0, 255).astype(np.uint8)
    a[dark & solid, :3] = (8, 9, 12)
    return a


@dataclass
class Part:
    near: skia.Image
    far: skia.Image
    prox: tuple
    dist: tuple
    w: int
    h: int
    k: float = 1.0      # uniform art->rig scale (parts are not drawn to scale between sheet cells)

    @property
    def length(self):
        return math.dist(self.prox, self.dist)


class GenPuppet:
    def __init__(self, heads_path: str, body_path: str, head_frac: float = 0.19, neck_tuck: float = 0.16,
                 outline_px: float = 2.2):
        _, _, hp = segment(heads_path)
        _, _, bp = segment(body_path)
        assert len(hp) >= 3 and len(bp) >= 6, (len(hp), len(bp))
        self.outline_px = outline_px
        torso, ua, fa, th, sn, shoe = [np.asarray(p["rgba"]) for p in bp[:6]]
        self.raw = {"torso": torso, "upper_arm": ua, "forearm": fa, "thigh": th, "shin": sn, "shoe": shoe}
        self.parts = {}
        for name, arr in (("upper_arm", ua), ("forearm", fa), ("thigh", th), ("shin", sn)):
            al = arr[:, :, 3]
            (pa, ra), (da, rd) = end_anchor(al, "top"), end_anchor(al, "bot")
            arr2 = deoutline_cap(arr, pa, ra)
            if name in ("upper_arm", "thigh"):
                arr2 = deoutline_cap(arr2, da, rd)
            if name == "forearm":   # the fist is the distal end: keep its outline, joint at fist centre
                pass
            self.parts[name] = Part(to_skia(arr2), to_skia(flat_far(arr2)), pa, da, arr.shape[1], arr.shape[0])
        # torso: hip + shoulder + neck attach, all measured (torso = scale reference)
        al = torso[:, :, 3]; ys = _rows(al); top, bot = ys.min(), ys.max(); th_ = bot - top
        (hip, rh) = end_anchor(al, "bot")
        hip = (hip[0], bot - 0.11 * th_)
        sy = top + 0.16 * th_
        sx, sr = _row_c(al, sy)
        sh = (sx, sy)
        ny = top + 0.05 * th_
        nxs = np.nonzero(al[int(ny)] > 127)[0]
        neck = (float(nxs.max() - 0.45 * (nxs.max() - nxs.min())) if len(nxs) else sx, float(ny))
        self.torso_arr = torso
        self.torso = Part(to_skia(torso), to_skia(flat_far(torso)), hip, sh, torso.shape[1], torso.shape[0])
        self.torso_neck = neck
        # canonical proportions (rig.Body ratios, fraction of stature) - normalises cell-to-cell scale drift
        Href = math.dist(hip, sh) / 0.29
        self.Href = Href
        target = {"upper_arm": 0.175, "forearm": 0.175, "thigh": 0.245, "shin": 0.235}
        for name, frac in target.items():
            p = self.parts[name]; p.k = frac * Href / max(1e-6, p.length)
        # shoe: collar centroid = ankle; sole = bottom row
        al = shoe[:, :, 3]; ys = _rows(al); stop, sbot = ys.min(), ys.max()
        yy, xx = np.nonzero(al[: int(stop + 0.32 * (sbot - stop))] > 127)
        collar = (float(xx.mean()), float(stop + 0.22 * (sbot - stop)))
        xs_ = np.nonzero(al.any(axis=0) if al.dtype == bool else (al > 127).any(axis=0))[0]
        shoe_len = float(xs_.max() - xs_.min())
        ks = 0.2 * Href / max(1.0, shoe_len)
        self.shoe = Part(to_skia(shoe), to_skia(flat_far(shoe)), collar, (collar[0] + 1, sbot), shoe.shape[1], shoe.shape[0], ks)
        self.shoe_drop = (sbot - collar[1]) * ks
        # heads: neck-bottom anchor; scale so head+neck = head_frac of total height
        self.heads = {}
        bone = (self.parts["thigh"].length * self.parts["thigh"].k + self.parts["shin"].length * self.parts["shin"].k
                + math.dist(hip, sh) + (sh[1] - neck[1]))
        B = bone + self.shoe_drop
        hh = np.asarray(hp[0]["rgba"]).shape[0]
        self.head_scale = head_frac * B / (1 - (1 - neck_tuck) * head_frac) / hh
        self.neck_tuck = neck_tuck
        for ex, p in zip(("neutral", "shock", "proud"), hp[:3]):
            arr = np.asarray(p["rgba"]); al = arr[:, :, 3]; ys = _rows(al)
            yb = ys.max() - 2; x, _ = _row_c(al, yb)
            self.heads[ex] = (to_skia(arr), (x, float(yb)), arr.shape[0])
        self.body = self._body()

    def _body(self) -> Body:
        hip, sh = self.torso.prox, self.torso.dist
        P_ = self.parts
        L = {k_: P_[k_].length * P_[k_].k for k_ in ("upper_arm", "forearm", "thigh", "shin")}
        L.update({
             "torso": math.dist(hip, sh), "hand": 1.0,
             "neck": max(1.0, (sh[1] - self.torso_neck[1])), "head": 40.0})
        H = L["thigh"] + L["shin"] + L["torso"] + self.shoe_drop + 200
        foot = 0.15 * self.Href   # feet stay flat; the shoe pins at the ankle, the sole defines the floor
        b = Body(H=H, foot=foot / H); b.L.update(L); b.L["foot"] = foot
        return b

    # ------------------------------------------------------------------ placement helpers
    @staticmethod
    def _xf(cv, part: Part, P, D):
        a, b = part.prox, part.dist
        ia = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
        wa = math.degrees(math.atan2(D[1] - P[1], D[0] - P[0]))
        s = math.dist(P, D) / max(1e-6, math.dist(a, b))
        cv.translate(*P); cv.rotate(wa); cv.scale(s, part.k); cv.rotate(-ia); cv.translate(-a[0], -a[1])

    def _draw_part(self, cv, part, P, D, img, paint=None):
        cv.save(); self._xf(cv, part, P, D); cv.drawImage(img, 0, 0, SAMP, paint); cv.restore()

    def _shoe_at(self, cv, ankle, img, paint=None):
        a = self.shoe.prox; k = self.shoe.k
        cv.save(); cv.translate(*ankle); cv.scale(k, k); cv.translate(-a[0], -a[1]); cv.drawImage(img, 0, 0, SAMP, paint); cv.restore()

    def _head_at(self, cv, J, img_key, paint=None, outline=False):
        img, anc, hh = self.heads[img_key]
        tilt = J["_head_ang"] - 90.0
        nk = self._neck_point(J)
        cv.save(); cv.translate(*nk); cv.rotate(-tilt * 0.5); cv.scale(self.head_scale, self.head_scale)
        cv.translate(-anc[0], -anc[1] + hh * self.neck_tuck)
        cv.drawImage(img, 0, 0, SAMP, paint); cv.restore()

    def _neck_point(self, J):
        # torso image neck-attach point mapped through the torso's (shoulder end) frame
        hip, sh = J["hip"], J["shoulder"]
        a, b = self.torso.prox, self.torso.dist
        ia = math.atan2(b[1] - a[1], b[0] - a[0]); wa = math.atan2(sh[1] - hip[1], sh[0] - hip[0])
        rot = wa - ia
        vx, vy = self.torso_neck[0] - b[0], self.torso_neck[1] - b[1]
        s = math.dist(hip, sh) / max(1e-6, math.dist(a, b))
        return (sh[0] + s * (vx * math.cos(rot) - vy * math.sin(rot)), sh[1] + s * (vx * math.sin(rot) + vy * math.cos(rot)))

    def _torso_mesh(self, cv, J, img, outline_scale=None, rows=28):
        hip, lum, sh = J["hip"], J.get("lumbar"), J["shoulder"]
        if lum is None:
            lum = ((hip[0] + sh[0]) / 2, (hip[1] + sh[1]) / 2)
        c = (2 * lum[0] - (hip[0] + sh[0]) / 2, 2 * lum[1] - (hip[1] + sh[1]) / 2)
        hx, hy = self.torso.prox; sx, sy = self.torso.dist
        span = hy - sy
        s_len = math.dist(hip, sh) / max(1e-6, math.dist(self.torso.prox, self.torso.dist))
        q = lambda u: ((1 - u) ** 2 * hip[0] + 2 * (1 - u) * u * c[0] + u * u * sh[0], (1 - u) ** 2 * hip[1] + 2 * (1 - u) * u * c[1] + u * u * sh[1])
        qd = lambda u: (2 * (1 - u) * (c[0] - hip[0]) + 2 * u * (sh[0] - c[0]), 2 * (1 - u) * (c[1] - hip[1]) + 2 * u * (sh[1] - c[1]))
        W, H = self.torso.w, self.torso.h
        pos, tex = [], []
        for i in range(rows + 1):
            y = H * i / rows; u = (hy - y) / span
            uu = min(max(u, 0.0), 1.0)
            p0 = q(uu); dv = qd(uu); n = math.hypot(*dv) or 1.0
            tx, ty = dv[0] / n, dv[1] / n
            p = (p0[0] + tx * (u - uu) * span * s_len, p0[1] + ty * (u - uu) * span * s_len)   # straight beyond the ends
            nx, ny = -ty, tx
            ax = hx + (sx - hx) * uu
            for x in (0.0, float(W)):
                off = (x - ax) * s_len
                pos.append(skia.Point(p[0] + nx * off, p[1] + ny * off)); tex.append(skia.Point(x, y))
        idx = []
        for i in range(rows):
            a0 = 2 * i; idx += [a0, a0 + 1, a0 + 2, a0 + 1, a0 + 3, a0 + 2]
        v = skia.Vertices.MakeCopy(skia.Vertices.kTriangles_VertexMode, pos, tex, None, idx)
        pt = skia.Paint(AntiAlias=True)
        pt.setShader(img.makeShader(skia.TileMode.kDecal, skia.TileMode.kDecal, SAMP))
        if outline_scale is not None:
            r = self.outline_px * outline_scale
            pt.setColorFilter(skia.ColorFilters.Blend(INK, skia.BlendMode.kSrcIn))
            cv.saveLayer(None, skia.Paint(ImageFilter=skia.ImageFilters.Dilate(r, r)))
            cv.drawVertices(v, pt)
            cv.restore()
            return
        cv.drawVertices(v, pt)

    # ------------------------------------------------------------------ main draw
    def _side(self, J, far):
        g = lambda k: J.get(k + "2") if far and (k + "2") in J else J[k]
        off = (14.0, -9.0) if far else (0.0, 0.0)
        sh = J.get("shoulder2") if far and "shoulder2" in J else J["shoulder"]
        o = lambda p: (p[0] + off[0], p[1] + off[1]) if (far and "knee2" not in J) else p
        return {"hip": o(J["hip"]), "knee": o(g("knee")), "ankle": o(g("ankle")),
                "shoulder": o(sh), "elbow": o(g("elbow")), "wrist": o(g("wrist"))}

    def _limbs(self, cv, S, near: bool, paint=None, which=("leg", "arm")):
        img = (lambda p: p.near) if near else (lambda p: p.far)
        P = self.parts
        if "leg" in which:
            self._draw_part(cv, P["shin"], S["knee"], S["ankle"], img(P["shin"]), paint)
            self._shoe_at(cv, S["ankle"], img(self.shoe), paint)
            self._draw_part(cv, P["thigh"], S["hip"], S["knee"], img(P["thigh"]), paint)
        if "arm" in which:
            self._draw_part(cv, P["upper_arm"], S["shoulder"], S["elbow"], img(P["upper_arm"]), paint)
            self._draw_part(cv, P["forearm"], S["elbow"], S["wrist"], img(P["forearm"]), paint)

    def outline_paint(self, scale):
        p = skia.Paint(AntiAlias=True)
        r = self.outline_px
        p.setImageFilter(skia.ImageFilters.Dilate(r * scale, r * scale))
        p.setColorFilter(skia.ColorFilters.Blend(INK, skia.BlendMode.kSrcIn))
        return p

    def draw(self, cv, J, expr="neutral", red_back=False, orange=0.0, t=0.0, scale=1.0, alpha=1.0):
        """scale = world->device scale (for outline width). Layers: far arm+leg (flat dark) ->
        ONE outline pass of the near side -> near fills: head, torso(+seat), near leg, near arm."""
        if alpha < 1.0:
            cv.saveLayerAlpha(None, int(255 * alpha))
        F, N = self._side(J, True), self._side(J, False)
        op = self.outline_paint(scale)
        # far side: its own outline pass, then flat fills
        self._limbs(cv, F, False, op); self._limbs(cv, F, False)
        # near outline pass (all near parts), then fills in z-order
        self._head_at(cv, J, expr, op); self._torso_mesh(cv, J, self.torso.near, outline_scale=scale)
        self._limbs(cv, N, True, op)
        self._head_at(cv, J, expr)
        self._torso_mesh(cv, J, self.torso.near)
        if red_back:
            self.draw_back_line(cv, J, scale)
        self._limbs(cv, N, True, which=("leg",))
        if orange > 0.01:
            k_, h_ = N["knee"], N["hip"]
            dx, dy = k_[0] - h_[0], k_[1] - h_[1]; n = math.hypot(dx, dy) or 1
            nx, ny = dy / n, -dx / n; r = 0.2 * n
            pts = [(h_[0] + dx * u + nx * r, h_[1] + dy * u + ny * r) for u in (0.35, 0.6, 0.85)]
            fx_ink.draw_muscle_line_glow(cv, pts, t, 0.04 * n, pulse=0.6, intensity=orange, seed=61)
        self._limbs(cv, N, True, which=("arm",))
        if alpha < 1.0:
            cv.restore()

    def back_pts(self, J):
        hip, lum, sh = J["hip"], J["lumbar"], J["shoulder"]
        ux, uy = sh[0] - hip[0], sh[1] - hip[1]; n = math.hypot(ux, uy) or 1
        nb = (uy / n, -ux / n)
        s_len = n / max(1e-6, math.dist(self.torso.prox, self.torso.dist))
        al = self.torso_arr[:, :, 3]
        r = _row_c(al, (self.torso.prox[1] + self.torso.dist[1]) / 2)[1] * s_len
        off = lambda p, k: (p[0] + nb[0] * r * k, p[1] + nb[1] * r * k)
        return off(hip, 1.0), off(lum, 1.05), off(sh, 0.95)

    def draw_back_line(self, cv, J, scale=1.0):
        p0, pm, p1 = self.back_pts(J)
        c = (2 * pm[0] - (p0[0] + p1[0]) / 2, 2 * pm[1] - (p0[1] + p1[1]) / 2)
        p = skia.Path(); p.moveTo(*p0); p.quadTo(*c, *p1)
        for w, col in ((16, INK), (9, 0xFFFF2A3B)):
            pt = skia.Paint(AntiAlias=True, Color=col, Style=skia.Paint.kStroke_Style, StrokeWidth=w / scale)
            pt.setStrokeCap(skia.Paint.kRound_Cap)
            cv.drawPath(p, pt)

    def pose_squat(self, phase, form, floor_y, ankle_x):
        return squat_pose(self.body, phase, form, floor_y, ankle_x)

    def head_top(self, J):
        nk = self._neck_point(J); hh = self.heads["neutral"][2] * self.head_scale
        return nk[1] - hh * (1 - self.neck_tuck)

    def sole_y(self, J):
        return J["ankle"][1] + self.shoe_drop
