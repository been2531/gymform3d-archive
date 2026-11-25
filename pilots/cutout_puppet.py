"""Cutout puppet: rig a GENERATED part sheet (pilots.gen_cutout) on rig.squat_pose joints.

Pipeline (all automatic once a PartMap is written for a sheet layout):
  segment sheet -> cut limbs into bone segments with rounded, outlined ends -> measure anchors
  -> bone lengths from the art -> rig pose -> rigid limbs + strip-warp bendable torso -> Skia.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import skia
from PIL import Image, ImageDraw

from . import fx_ink
from .gen_cutout import segment
from .rig import Body, squat_pose

INK = (12, 12, 14, 255)


def _row_extent(alpha, y):
    xs = np.nonzero(alpha[y] > 127)[0]
    if len(xs) == 0:
        return None
    return int(xs.min()), int(xs.max())


def cut_segment(rgba: Image.Image, y0f: float, y1f: float, round_top: bool, round_bot: bool, outline: int = 5,
                top_anchor=None, arc_bottom: bool = False):
    """Crop rows [y0f, y1f] (fractions of the part height). Cut ends become outlined semicircles.
    Returns (PIL RGBA, prox_anchor, dist_anchor) in the returned image's pixel space."""
    a = np.asarray(rgba).copy()
    h = a.shape[0]
    y0, y1 = int(round(y0f * h)), int(round(y1f * h)) - 1
    al = a[:, :, 3]
    ends = {}
    for name, y, on in (("top", y0, round_top), ("bot", y1, round_bot)):
        y = min(max(y, 0), h - 1)
        step = 1 if name == "top" else -1
        ext = _row_extent(al, y)
        while ext is None and 0 <= y + step < h:   # edge rows can be empty after the fringe erosion
            y += step; ext = _row_extent(al, y)
        if ext is None:
            raise ValueError("cut row outside part")
        if name == "top":
            y0 = y
        else:
            y1 = y
        xl, xr = ext
        ends[name] = ((xl + xr) / 2.0, (xr - xl) / 2.0, on)
    pad = int(max(ends["top"][1], ends["bot"][1])) + 4
    ya, yb = max(0, y0 - pad), min(h, y1 + pad + 1)
    sub = a[ya:yb].copy(); al = sub[:, :, 3]
    H2, W2 = al.shape
    yy, xx = np.mgrid[0:H2, 0:W2]
    keep = np.ones_like(al, dtype=bool)
    fills = []
    for name, y, sgn in (("top", y0 - ya, -1), ("bot", y1 - ya, 1)):
        cx, r, on = ends[name]
        if not on:
            if name == "top":
                keep &= yy >= 0
            continue
        cy = y - sgn * r  # circle centre inside the segment
        beyond = (yy - cy) * sgn > 0
        circ = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        keep &= ~beyond | circ
        # pixels inside the circle that were background -> fill with the limb's colour at the cut
        row = sub[int(min(max(cy, 0), H2 - 1))]
        mid = row[int(cx)]
        need = circ & beyond & (al < 128)
        sub[need, :3] = mid[:3]; sub[need, 3] = 255
        fills.append((name, cx, cy, r))
    # hard crop beyond the ends for non-round ends
    if not ends["top"][2]:
        keep &= yy >= (y0 - ya)
    if not ends["bot"][2]:
        keep &= yy <= (y1 - ya)
    sub[~keep, 3] = 0
    im = Image.fromarray(sub, "RGBA")
    d = ImageDraw.Draw(im)
    for name, cx, cy, r in fills:
        if name == "bot" and not arc_bottom:
            continue
        box = (cx - r, cy - r, cx + r, cy + r)
        if name == "top":   # only the cap's sides meet the silhouette; a full arc reads as a ring mid-limb
            d.arc(box, 180, 222, fill=INK, width=outline); d.arc(box, 318, 360, fill=INK, width=outline)
        else:
            d.arc(box, 0, 180, fill=INK, width=outline)
    anchors = {}
    for name, y, sgn in (("top", y0 - ya, -1), ("bot", y1 - ya, 1)):
        cx, r, on = ends[name]
        anchors[name] = (cx, (y - sgn * r) if on else y)
    if top_anchor is not None:
        anchors["top"] = top_anchor(sub)
    return im, anchors["top"], anchors["bot"]


def to_skia(im: Image.Image) -> skia.Image:
    return skia.Image.fromarray(np.asarray(im.convert("RGBA")).copy(), colorType=skia.kRGBA_8888_ColorType)


@dataclass
class Seg:
    img: skia.Image
    prox: tuple
    dist: tuple

    @property
    def length(self):
        return math.dist(self.prox, self.dist)


class CutoutPuppet:
    """Generic 2-bone-limb + bendable-torso + 3-expression-head puppet from a generated part sheet."""

    def __init__(self, sheet_path: str, partmap: dict):
        self.sheet, self.mask, parts = segment(sheet_path)
        self.parts = parts
        pm = partmap
        P = lambda i: parts[i]["rgba"]
        self.heads = {}
        for ex, i in pm["heads"].items():
            im = P(i); a = np.asarray(im)[:, :, 3]
            yb = a.shape[0] - 3
            xl, xr = _row_extent(a, yb)
            self.heads[ex] = Seg(to_skia(im), ((xl + xr) / 2, yb), None)
        self.head_h = P(pm["heads"]["neutral"]).size[1]
        self.seg = {}
        for name, spec in pm["segments"].items():
            im, pa, da = cut_segment(P(spec["part"]), *spec["rows"], spec["round"][0], spec["round"][1], pm.get("outline", 5))
            if "prox" in spec:
                pa = spec["prox"](np.asarray(im))
            if "dist" in spec:
                da = spec["dist"](np.asarray(im))
            self.seg[name] = Seg(to_skia(im), pa, da)
            self.seg[name + "_pil"] = im
        t = P(pm["torso"]["part"]); ta = np.asarray(t)
        hip = pm["torso"]["hip"](ta); shp = pm["torso"]["shoulder"](ta)
        if "under" in pm["torso"]:
            # compose garment below the torso (e.g. shorts) into ONE bendable mesh: it then follows the hips
            u = pm["torso"]["under"]
            src = P(u["part"]); sh_h = src.size[1]
            sa = np.asarray(src).astype(int)
            dark = (sa[:, :, :3].max(axis=2) < 70) & (sa[:, :, 3] > 127)
            solid = sa[:, :, 3] > 127
            frac_dark = dark.sum(axis=1) / np.maximum(1, solid.sum(axis=1))
            hem = None   # garment hem = end of the FIRST contiguous dark run from the top (+ its outline)
            started, gap = False, 0
            for yy_ in range(sh_h):
                if frac_dark[yy_] > 0.6:
                    started, gap, hem = True, 0, yy_
                elif started:
                    gap += 1
                    if gap > 6:
                        break
            hem = (hem + 3) if hem is not None else int(u["rows"][1] * sh_h)
            band_a = sa[:hem].copy().astype(np.uint8)
            skin = (np.abs(band_a[:, :, :3].astype(int) - np.array(u.get("strip_rgb", (245, 200, 160)))).sum(axis=2) < 110)
            band_a[skin, 3] = 0                      # legs showing below/inside the garment come from the leg bones
            band = Image.fromarray(band_a, "RGBA")
            ov = u.get("overlap", 20)
            W = max(t.size[0], band.size[0]) + 8
            Hc = t.size[1] + band.size[1] - ov
            comp = Image.new("RGBA", (W, Hc), (0, 0, 0, 0))
            tx = int(W / 2 - hip[0]); bx = int(W / 2 - band.size[0] / 2 + u.get("dx", 0))
            comp.alpha_composite(band, (bx, t.size[1] - ov))
            comp.alpha_composite(t, (tx, 0))
            shp = (shp[0] + tx, shp[1])
            hip = (W / 2, t.size[1] - ov + band.size[1] * u.get("hip_f", 0.35))
            t = comp
        self.torso_pil = t
        self.torso_img = to_skia(t)
        self.torso_hip = hip
        self.torso_sh = shp
        self.torso_h = t.size[1]; self.torso_w = t.size[0]
        sh = P(pm["shoe"]["part"]); sa = np.asarray(sh)
        self.shoe = Seg(to_skia(sh), pm["shoe"]["ankle"](sa), pm["shoe"]["ball"](sa))
        self.neck_len = pm.get("neck", 0.0)
        self.stretch = pm.get("stretch", {})
        self.under_follow = pm.get("under_follow", 0.6)
        self.body = self._body()

    def _body(self) -> Body:
        L = {
            **{k: self.seg[k].length * self.stretch.get(k, 1.0) for k in ("upper_arm", "forearm", "thigh", "shin")},
            "torso": math.dist(self.torso_hip, self.torso_sh), "neck": self.neck_len,
            "foot": self.shoe.length, "head": self.head_h * 0.5, "hand": 10.0,
        }
        H = L["thigh"] + L["shin"] + L["torso"] + self.head_h
        b = Body(H=H, foot=L["foot"] / H)
        b.L.update(L)
        return b

    def pose(self, phase, form, floor_y=1000.0, ankle_x=500.0):
        return squat_pose(self.body, phase, form, floor_y, ankle_x)

    # ---- drawing
    @staticmethod
    def _place(cv, seg: Seg, P, D, paint=None, flip=False):
        """Rigid limb: image axis prox->dist mapped onto the bone P->D. Bones longer than the art
        stretch ALONG the axis only (cartoon rubber limb), so the limb never gets fatter."""
        a, b = seg.prox, seg.dist
        img_ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
        w_ang = math.degrees(math.atan2(D[1] - P[1], D[0] - P[0]))
        s_al = math.dist(P, D) / max(1e-6, math.dist(a, b))
        cv.save(); cv.translate(*P); cv.rotate(w_ang); cv.scale(s_al, 1.0); cv.rotate(-img_ang); cv.translate(-a[0], -a[1])
        cv.drawImage(seg.img, 0, 0, skia.SamplingOptions(skia.FilterMode.kLinear), paint)
        cv.restore()

    def _torso(self, cv, J, paint=None, rows=24):
        """Mesh-warp the torso image along the quadratic hip -> lumbar -> shoulder (seamless triangles),
        so a rounded back really bends the art instead of rotating a rigid card."""
        hip, lum, sh = J["hip"], J.get("lumbar"), J["shoulder"]
        if lum is None:
            lum = ((hip[0] + sh[0]) / 2, (hip[1] + sh[1]) / 2)
        c = (2 * lum[0] - (hip[0] + sh[0]) / 2, 2 * lum[1] - (hip[1] + sh[1]) / 2)
        hx, hy = self.torso_hip; sx, sy = self.torso_sh
        span = hy - sy
        s_len = math.dist(hip, sh) / max(1e-6, math.dist(self.torso_hip, self.torso_sh))
        def q(u):
            return ((1 - u) ** 2 * hip[0] + 2 * (1 - u) * u * c[0] + u * u * sh[0],
                    (1 - u) ** 2 * hip[1] + 2 * (1 - u) * u * c[1] + u * u * sh[1])
        def qd(u):
            return (2 * (1 - u) * (c[0] - hip[0]) + 2 * u * (sh[0] - c[0]), 2 * (1 - u) * (c[1] - hip[1]) + 2 * u * (sh[1] - c[1]))
        H = self.torso_h; W = self.torso_w
        pos, tex = [], []
        knee = J.get("knee")
        d0 = qd(0.0); n0 = math.hypot(*d0) or 1.0
        down = (-d0[0] / n0, -d0[1] / n0)
        if knee is not None:
            kx, ky = knee[0] - hip[0], knee[1] - hip[1]; kn = math.hypot(kx, ky) or 1.0
            bx, by = down[0] * (1 - self.under_follow) + kx / kn * self.under_follow, down[1] * (1 - self.under_follow) + ky / kn * self.under_follow
            bn = math.hypot(bx, by) or 1.0; below = (bx / bn, by / bn)
        else:
            below = down
        for i in range(rows + 1):
            y = H * i / rows
            u = (hy - y) / span
            if u < 0:   # garment below the hip wraps toward the thigh instead of hanging like a skirt
                dist = (y - hy) * s_len
                k = min(1.0, dist / max(1.0, (H - hy) * s_len))
                dd = (down[0] * (1 - k) + below[0] * k, down[1] * (1 - k) + below[1] * k)
                dn = math.hypot(*dd) or 1.0
                p = (hip[0] + below[0] * dist, hip[1] + below[1] * dist)
                dv = (-dd[0] / dn, -dd[1] / dn)
            else:
                p = q(u); dv = qd(u)
            n = math.hypot(*dv) or 1.0
            tx, ty = dv[0] / n, dv[1] / n          # along the torso (image up)
            nx, ny = -ty, tx                        # image +x (toward the front)
            ax = hx + (sx - hx) * u
            for x in (0.0, float(W)):
                off = (x - ax) * s_len
                pos.append(skia.Point(p[0] + nx * off, p[1] + ny * off)); tex.append(skia.Point(x, y))
        idx = []
        for i in range(rows):
            a0, a1, b0, b1 = 2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3
            idx += [a0, a1, b0, a1, b1, b0]
        v = skia.Vertices.MakeCopy(skia.Vertices.kTriangles_VertexMode, pos, tex, None, idx)
        pt = skia.Paint(AntiAlias=True)
        pt.setShader(self.torso_img.makeShader(skia.TileMode.kDecal, skia.TileMode.kDecal, skia.SamplingOptions(skia.FilterMode.kLinear)))
        if paint is not None and paint.getColorFilter() is not None:
            pt.setColorFilter(paint.getColorFilter())
        cv.drawVertices(v, pt)

    def draw(self, cv, J, expr="neutral", far_off=(14.0, -8.0), red_back=False, orange=0.0, t=0.0):
        far = skia.Paint(ColorFilter=skia.ColorFilters.Blend(0xFFC4C8D2, skia.BlendMode.kModulate))
        F = {k: (v[0] + far_off[0], v[1] + far_off[1]) for k, v in J.items() if not k.startswith("_") and isinstance(v, tuple)}
        S = self.seg
        # far side
        self._place(cv, S["upper_arm"], F["shoulder"], F["elbow"], far)
        self._place(cv, S["forearm"], F["elbow"], F["wrist"], far)
        self._place(cv, S["shin"], F["knee"], F["ankle"], far)
        self._place(cv, self.shoe, F["ankle"], F["ball"], far)
        self._place(cv, S["thigh"], F["hip"], F["knee"], far)
        # near leg
        self._place(cv, S["shin"], J["knee"], J["ankle"])
        self._place(cv, self.shoe, J["ankle"], J["ball"])
        # head first: its neck stub tucks under the collar (no visible cut), tilted with the head angle
        hd = self.heads[expr]
        tilt = J["_head_ang"] - 90.0
        cv.save(); cv.translate(*J["neck"]); cv.rotate(-tilt * 0.6)
        cv.drawImage(hd.img, -hd.prox[0], -hd.prox[1], skia.SamplingOptions(skia.FilterMode.kLinear))
        cv.restore()
        # near thigh UNDER the torso+shorts mesh (the shorts wrap the thigh top), then the bendable torso
        self._place(cv, S["thigh"], J["hip"], J["knee"])
        self._torso(cv, J)
        if red_back:
            self.draw_back_line(cv, J)
        if orange > 0.01:   # working quad line on the exposed (distal) thigh, lines only
            k_, h_ = J["knee"], J["hip"]
            dx, dy = k_[0] - h_[0], k_[1] - h_[1]; n = math.hypot(dx, dy) or 1
            nx, ny = dy / n, -dx / n
            r = 0.22 * n
            pts = [(h_[0] + dx * u + nx * r, h_[1] + dy * u + ny * r) for u in (0.55, 0.78, 1.0)]
            fx_ink.draw_muscle_line_glow(cv, pts, t, 0.075 * n, pulse=0.6, intensity=orange, seed=61)
        # near arm on top
        self._place(cv, S["upper_arm"], J["shoulder"], J["elbow"])
        self._place(cv, S["forearm"], J["elbow"], J["wrist"])

    def back_pts(self, J):
        hip, lum, sh = J["hip"], J["lumbar"], J["shoulder"]
        ux, uy = sh[0] - hip[0], sh[1] - hip[1]; n = math.hypot(ux, uy) or 1
        nb = (uy / n, -ux / n)
        s_len = n / max(1e-6, math.dist(self.torso_hip, self.torso_sh))
        r = 0.5 * self.torso_w * s_len * 0.92
        off = lambda p, k: (p[0] + nb[0] * r * k, p[1] + nb[1] * r * k)
        return off(hip, 0.95), off(lum, 1.0), off(sh, 0.9)

    def draw_back_line(self, cv, J):
        p0, pm, p1 = self.back_pts(J)
        c = (2 * pm[0] - (p0[0] + p1[0]) / 2, 2 * pm[1] - (p0[1] + p1[1]) / 2)
        p = skia.Path(); p.moveTo(*p0); p.quadTo(*c, *p1)
        for w, col in ((22, 0xFF07090C), (12, 0xFFFF2A3B)):
            pt = skia.Paint(AntiAlias=True, Color=col, Style=skia.Paint.kStroke_Style, StrokeWidth=w)
            pt.setStrokeCap(skia.Paint.kRound_Cap)
            cv.drawPath(p, pt)

    def world_bbox(self, Js):
        xs, ys = [], []
        for J in Js:
            for k, v in J.items():
                if not k.startswith("_") and isinstance(v, tuple):
                    xs.append(v[0]); ys.append(v[1])
            ys.append(J["neck"][1] - self.head_h)
            xs += [J["neck"][0] - self.head_h * 0.6, J["neck"][0] + self.head_h * 0.6]
        return min(xs), min(ys), max(xs), max(ys)
