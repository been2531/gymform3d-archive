"""Evolved Style B2: B2 pen-line stickman upgraded for dark-charcoal motion reels.

Additions over StyleB2:
  1. Bad rep fails first (0-1.5s descent into fault -> joint overload burst + wobble).
  2. Internal force: red ink bleeding along pen lines at failure; bold orange glowing
     working-muscle lines (strictly lines, never blobs) on the corrected rep.
  3. Dynamic camera: frame-filling full-body (~64% height) -> punch-zoom into failing
     joint with short camera shake -> smooth pull-back to slow readable corrected rep.
  4. Ends with the FORM CHECK ink stamp slam (reused from concept_physics_lab).
"""
from __future__ import annotations

import math
import skia

from . import fx_ink
from . import text as T
from .rig import Body, squat_pose, fault
from .style_b import Pen, ease
from .style_b2 import FLOOR, FOOT_LEN, StyleB2, _unit, body_front

W, H = 1080, 1920
SAFE_BOTTOM = 1620  # Bottom 15% (1632..1920) strictly empty
MAT_DARK = 0xFF1A1F28


def _clamp(v: float, a: float = 0.0, b: float = 1.0) -> float:
    return max(a, min(b, v))


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _ease_io(t: float) -> float:
    t = _clamp(t)
    return 4.0 * t * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def _ease_out(t: float) -> float:
    t = _clamp(t)
    return 1.0 - (1.0 - t) ** 3


class StyleB2Evolved(StyleB2):
    """Module upgrade of StyleB2 supporting dynamic camera, ink-bleed forces, and stamp slam."""

    def __init__(self, ep: dict):
        # Build dark charcoal grid background instead of pastel blue
        self.ep = ep
        self.B = ep.get("B2") or ep["B"]
        self.scenes = self.B.get("scenes", [])
        self.body = Body(H=760, foot=FOOT_LEN)
        self.R = 0.105 * self.body.H
        self.muscles = list(ep.get("muscles", ["quads", "glutes", "core"]))
        self.poser = lambda ph, fm: squat_pose(self.body, ph, fm, FLOOR, 520.0)
        self._fit_cache = {}
        self.bg_img = self._make_dark_bg()

    def _make_dark_bg(self):
        surf = skia.Surface(W, H)
        cv = surf.getCanvas()
        cv.clear(fx_ink.DARK_BG)

        # Subtle radial charcoal studio vignette inside safe zone
        grad = skia.GradientShader.MakeRadial(
            center=(540, 840),
            radius=760,
            colors=[0xFF1A1F28, fx_ink.DARK_BG],
            positions=[0.0, 1.0],
        )
        cv.drawRect(skia.Rect.MakeLTRB(0, 0, W, SAFE_BOTTOM), skia.Paint(Shader=grad))

        # Subtle architectural blueprint grid inside safe zone
        gp = skia.Paint(AntiAlias=True, Color=0x09F4F1EA, Style=skia.Paint.kStroke_Style, StrokeWidth=1.0)
        for x in range(60, W, 60):
            cv.drawLine(x, 80, x, SAFE_BOTTOM - 20, gp)
        for y in range(120, SAFE_BOTTOM, 60):
            cv.drawLine(40, y, W - 40, y, gp)

        cp = skia.Paint(AntiAlias=True, Color=0x14F4F1EA, Style=skia.Paint.kStroke_Style, StrokeWidth=1.5)
        for x in range(180, 901, 240):
            for y in range(240, 1441, 240):
                cv.drawLine(x - 10, y, x + 10, y, cp)
                cv.drawLine(x, y - 10, x, y + 10, cp)
        return surf.makeImageSnapshot()

    def draw_top_headline(self, cv: skia.Canvas, text: str, accent_word: str | None = None, alpha: float = 1.0) -> None:
        if not text or alpha <= 0.01:
            return
        font = skia.Font(T.typeface("anton"), 94.0)
        font.setEdging(skia.Font.Edging.kAntiAlias)
        y = 225.0

        parts = text.split(" ")
        widths = [font.measureText(w) for w in parts]
        sp = font.measureText(" ") * 1.15
        total_w = sum(widths) + sp * (len(parts) - 1)
        cx = (W - total_w) / 2.0
        for w, ww in zip(parts, widths):
            col = fx_ink.ORANGE if (accent_word and w == accent_word) else fx_ink.INK_WHITE
            p = skia.Paint(AntiAlias=True, Color=col)
            p.setAlphaf(alpha)
            cv.drawString(w, cx, y, font, p)
            cx += ww + sp

        # Subtle rule under headline
        rp = skia.Paint(AntiAlias=True, Color=0x28F4F1EA, Style=skia.Paint.kStroke_Style, StrokeWidth=2.0)
        rp.setAlphaf(alpha)
        cv.drawLine(220, y + 36, 860, y + 36, rp)

    def head_profile_dark(self, cv: skia.Canvas, pen: Pen, c, J, mood: str, t: float, seed: int, alpha: float = 1.0):
        """Evolved B2 expressive profile head on dark charcoal ink canvas."""
        R = self.R
        cv.drawPath(pen.circle(c, R, seed), pen.paint(fill=True, color=fx_ink.HEAD_FILL, alpha=alpha))
        cv.drawPath(pen.circle(c, R, seed), pen.paint(color=fx_ink.INK_WHITE, alpha=alpha))

        u = _unit((c[0] - J["neck"][0], c[1] - J["neck"][1]))
        f = (-u[1], u[0])
        nb = body_front(J)
        if f[0] * nb[0] + f[1] * nb[1] < 0:
            f = (-f[0], -f[1])
        f = _unit((f[0] + 0.45 * u[0] * abs(u[0]), f[1] + 0.45 * u[1] * abs(u[0])))

        P = lambda a, b: (c[0] + f[0] * a * R + u[0] * b * R, c[1] + f[1] * a * R + u[1] * b * R)  # noqa: E731
        lw = max(R * 0.09, 3.0)
        fp = Pen(t, lw, fx_ink.INK_WHITE, 0.45)

        def poly(pts, close=False):
            p = skia.Path()
            p.moveTo(*pts[0])
            for q in pts[1:]:
                p.lineTo(*q)
            if close:
                p.close()
            return p

        def quad(a, m, b):
            p = skia.Path()
            p.moveTo(*a)
            p.quadTo(*m, *b)
            return p

        # Nose bump
        cv.drawPath(quad(P(0.96, 0.10), P(1.24, -0.02), P(0.97, -0.16)), fp.paint(alpha=alpha))

        # Eye
        e = P(0.46, 0.16)
        if mood == "happy":
            cv.drawPath(quad(P(0.30, 0.12), P(0.46, 0.34), P(0.62, 0.12)), fp.paint(alpha=alpha))
        else:
            er = R * (0.24 if mood == "shocked" else 0.20)
            cv.drawCircle(e[0], e[1], er, fp.paint(fill=True, color=fx_ink.INK_WHITE, alpha=alpha))
            cv.drawCircle(e[0], e[1], er, fp.paint(color=fx_ink.INK_WHITE, alpha=alpha))
            pe = P(0.46 + (0.07 if mood != "shocked" else 0.02), 0.15 - (0.04 if mood == "strain" else 0))
            cv.drawCircle(pe[0], pe[1], er * (0.38 if mood == "shocked" else 0.50), fp.paint(fill=True, color=fx_ink.DARK_BG, alpha=alpha))
            if mood == "strain":
                cv.drawPath(poly([P(0.24, 0.30), P(0.70, 0.20)]), Pen(t, lw * 1.2, fx_ink.INK_WHITE, 0.4).paint(alpha=alpha))
            elif mood == "proud":
                cv.drawPath(poly([P(0.27, 0.24), P(0.66, 0.24)]), fp.paint(alpha=alpha))

        # Brow
        brow = {
            "strain": (P(0.24, 0.52), P(0.70, 0.36)),
            "shocked": (P(0.28, 0.54), P(0.64, 0.58)),
            "proud": (P(0.28, 0.40), P(0.64, 0.38)),
            "happy": (P(0.30, 0.42), P(0.62, 0.46)),
        }.get(mood, (P(0.30, 0.42), P(0.64, 0.42)))
        cv.drawPath(poly(list(brow)), Pen(t, lw * 1.3, fx_ink.INK_WHITE, 0.4).paint(alpha=alpha))

        # Mouth
        if mood == "happy":
            m = skia.Path()
            m.moveTo(*P(0.42, -0.36))
            m.quadTo(*P(0.66, -0.66), *P(0.90, -0.30))
            m.close()
            cv.drawPath(m, fp.paint(fill=True, color=fx_ink.ORANGE, alpha=alpha))
            cv.drawPath(m, fp.paint(alpha=alpha))
        elif mood == "shocked":
            mc = P(0.68, -0.44)
            cv.drawCircle(mc[0], mc[1], R * 0.14, fp.paint(fill=True, color=fx_ink.CRIMSON, alpha=alpha))
            cv.drawCircle(mc[0], mc[1], R * 0.14, fp.paint(alpha=alpha))
        elif mood == "strain":
            m = poly([P(0.40, -0.34), P(0.92, -0.30), P(0.88, -0.56), P(0.44, -0.52)], close=True)
            cv.drawPath(m, fp.paint(fill=True, color=fx_ink.INK_WHITE, alpha=alpha))
            cv.drawPath(m, fp.paint(color=fx_ink.DARK_BG, alpha=alpha))
            cv.drawPath(poly([P(0.42, -0.43), P(0.90, -0.43)]), Pen(t, lw * 0.8, fx_ink.DARK_BG, 0.3).paint(alpha=alpha))
            dp = skia.Path()
            sx_, sy_ = P(-0.45, 0.80)
            sy_ += (t * 60 % 28)
            dp.moveTo(sx_, sy_ - R * 0.18)
            dp.quadTo(sx_ + R * 0.12, sy_, sx_, sy_ + R * 0.06)
            dp.quadTo(sx_ - R * 0.12, sy_, sx_, sy_ - R * 0.18)
            cv.drawPath(dp, fp.paint(fill=True, color=0xFF69C9FF, alpha=alpha))
        else:
            cv.drawPath(quad(P(0.46, -0.42), P(0.70, -0.52), P(0.90, -0.30)), fp.paint(alpha=alpha))

    def _draw_floor_dark(self, cv: skia.Canvas, pen: Pen, x0: float, x1: float, alpha: float = 1.0):
        cv.drawPath(
            pen.poly([(x0 - 200, FLOOR + 24), (x1 + 200, FLOOR + 24)], 91),
            Pen(0, pen.w * 0.45, 0xFF39414E).paint(alpha=alpha),
        )
        r = skia.Rect.MakeLTRB(x0, FLOOR - 4, x1, FLOOR + 20)
        p = skia.Path()
        p.addRoundRect(r, 10, 10)
        cv.drawPath(p, pen.paint(fill=True, color=MAT_DARK, alpha=alpha))
        cv.drawPath(p, Pen(0, pen.w * 0.55, 0xFF606B7D, 1.0).paint(alpha=alpha))

    def _draw_evolved_stickman(
        self,
        cv: skia.Canvas,
        pen: Pen,
        J: dict,
        mood: str,
        t: float,
        red_bleed: float = 0.0,
        red_spread: float = 0.0,
        orange_glow: float = 0.0,
        orange_pulse: float = 0.0,
        heel_deg: float = 0.0,
        burst_t_since: float = -1.0,
        alpha: float = 1.0,
    ) -> None:
        """Draw B2 pen-line stickman with curved lumbar spine, ink bleed, and orange muscle lines."""
        far = Pen(t, pen.w * 0.92, fx_ink.INK_SLATE, pen.amp)
        off = (10, -6)
        F = {k: (v[0] + off[0], v[1] + off[1]) if isinstance(v, tuple) else v for k, v in J.items()}

        # Far limbs
        cv.drawPath(far.poly([F["hip"], F["knee"], F["ankle"], F["ball"]], 1), far.paint(alpha=0.8 * alpha))
        cv.drawPath(far.poly([F["shoulder"], F["elbow"], F["wrist"], F["fingers"]], 2), far.paint(alpha=0.8 * alpha))

        # Near limbs (spine includes lumbar control point so lower-back rounding is clearly visible!)
        spine_pts = [J["hip"], J["lumbar"], J["shoulder"], J["neck"]]
        leg_pts = [J["hip"], J["knee"], J["ankle"], J["ball"]]
        arm_pts = [J["shoulder"], J["elbow"], J["wrist"], J["fingers"]]

        cv.drawPath(pen.poly(leg_pts, 3), pen.paint(color=fx_ink.INK_WHITE, alpha=alpha))
        cv.drawPath(pen.poly(spine_pts, 4), pen.paint(color=fx_ink.INK_WHITE, alpha=alpha))
        cv.drawPath(pen.poly(arm_pts, 5), pen.paint(color=fx_ink.INK_WHITE, alpha=alpha))

        # Heel gap wedge on bad rep when heel is lifted
        if heel_deg >= 18.0:
            hx, hy = J["ankle"]
            bx, _ = J["ball"]
            fy = FLOOR - 6.0
            if fy - hy > 16.0:
                gap = skia.Path()
                gap.moveTo(*J["ankle"])
                gap.lineTo(*J["ball"])
                gap.lineTo(bx, fy)
                gap.lineTo(hx, fy)
                gap.close()
                cv.drawPath(gap, Pen(0, 0, fx_ink.CRIMSON).paint(fill=True, alpha=0.32 * alpha))

        # 1) RED INTERNAL FORCE: ink bleeding outward from overloaded lumbar + ankle/knee along pen lines
        if red_bleed > 0.02 and red_spread > 0.01:
            fx_ink.draw_ink_bleed_line(
                cv, [J["lumbar"], J["hip"], J["knee"]], t, fx_ink.CRIMSON, pen.w, spread=red_spread, intensity=red_bleed * alpha, seed=31
            )
            fx_ink.draw_ink_bleed_line(
                cv, [J["lumbar"], J["shoulder"]], t, fx_ink.CRIMSON, pen.w, spread=red_spread * 0.9, intensity=red_bleed * alpha, seed=37
            )
            fx_ink.draw_ink_bleed_line(
                cv, [J["ankle"], J["ball"]], t, fx_ink.CRIMSON, pen.w, spread=min(1.0, red_spread * 1.2), intensity=red_bleed * 0.9 * alpha, seed=41
            )
            fx_ink.draw_ink_bleed_line(
                cv, [J["ankle"], J["knee"]], t, fx_ink.CRIMSON, pen.w, spread=red_spread * 0.65, intensity=red_bleed * 0.7 * alpha, seed=43
            )

        # 2) ORANGE WORKING MUSCLE LINES (corrected rep: bold dramatic lines, strictly lines only!)
        if orange_glow > 0.02:
            # Quads & Glutes along hip -> knee
            fx_ink.draw_muscle_line_glow(
                cv, [J["hip"], J["knee"]], t, pen.w, pulse=orange_pulse, intensity=orange_glow * alpha, seed=61
            )
            # Core / Lumbar stability along hip -> lumbar -> upper torso
            core_mid = (
                _lerp(J["lumbar"][0], J["shoulder"][0], 0.45),
                _lerp(J["lumbar"][1], J["shoulder"][1], 0.45),
            )
            fx_ink.draw_muscle_line_glow(
                cv, [J["hip"], J["lumbar"], core_mid], t, pen.w * 0.92, pulse=orange_pulse * 0.8, intensity=orange_glow * 0.85 * alpha, seed=67
            )
            # Calves along upper shin
            calf_end = (_lerp(J["knee"][0], J["ankle"][0], 0.65), _lerp(J["knee"][1], J["ankle"][1], 0.65))
            fx_ink.draw_muscle_line_glow(
                cv, [J["knee"], calf_end], t, pen.w * 0.85, pulse=orange_pulse * 0.7, intensity=orange_glow * 0.75 * alpha, seed=71
            )

        # Head & expressive profile face
        hc = self.head_c(J)
        self.head_profile_dark(cv, pen, hc, J, mood, t, 6, alpha=alpha)

        # Joint failure burst at lumbar
        if burst_t_since >= 0.0:
            fx_ink.draw_joint_failure_burst(cv, J["lumbar"], burst_t_since, self.body.H * 0.14, t)

    def _compute_state(self, f: int):
        """Return deterministic choreography state for frame f in 0..329 (11.0s @ 30fps)."""
        t = f / 30.0
        bad_form = {
            "depth": 0.88,
            "shin": 64.0,
            "thigh": 172.0,
            "lean": 20.0,
            "heel": 42.0,
            "head": 20.0,
            "round_back": 0.24,
        }
        good_form = {"depth": 1.0, "lean": 0.0, "head": 0.0, "round_back": 0.0}

        # Defaults
        headline = "YOUR BACK ROUNDS?"
        accent = "ROUNDS?"
        headline_alpha = 1.0
        fig_alpha = 1.0
        zoom_mul = 1.0
        shake_x, shake_y = 0.0, 0.0
        focus_mix = 0.0  # 0 = full body, 1 = lumbar joint
        red_bleed = 0.0
        red_spread = 0.0
        orange_glow = 0.0
        orange_pulse = 0.0
        burst_t_since = -1.0
        mood = "strain"
        heel_deg = 0.0

        if f < 45:
            # Phase A: Bad rep descends & collapses (f0=0.32 so frame 0 already moves!)
            u = f / 44.0
            ph = _lerp(0.24, 1.0, _ease_out(_clamp(f / 36.0)))
            if f > 36:
                ph += 0.06 * _ease_out((f - 36) / 8.0)
            J = squat_pose(self.body, ph, bad_form, FLOOR, 520.0)
            heel_deg = bad_form["heel"] * fault(ph)
            red_bleed = _lerp(0.25, 0.95, _ease_out(_clamp((f - 8) / 34.0)))
            red_spread = _lerp(0.20, 0.95, _ease_out(_clamp((f - 6) / 36.0)))
            mood = "strain"

        elif f < 84:
            # Phase B: Joint failure burst + punch-zoom + camera shake + wobble/stumble
            headline = "SPINE OVERLOAD"
            accent = "OVERLOAD"
            if f < 56:
                z_u = _ease_io((f - 45) / 11.0)
            elif f < 72:
                z_u = 1.0
            else:
                z_u = 1.0 - _ease_io((f - 72) / 12.0)

            zoom_mul = _lerp(1.0, 1.62, z_u)
            focus_mix = z_u

            # Failure burst & camera shake at f54..f66
            if f >= 54:
                burst_t_since = (f - 54) / 30.0
                mood = "shocked"
            else:
                mood = "strain"

            if 54 <= f <= 66:
                damp = 1.0 - (f - 54) / 12.0
                shake_x = math.sin(f * 2.9) * 24.0 * damp
                shake_y = math.cos(f * 3.7) * 18.0 * damp

            # Body wobbles/stumbles around bottom
            wobble = math.sin((f - 45) * 1.15) * (0.045 if f >= 54 else 0.015) * (1.0 - _clamp((f - 70) / 14.0))
            stumble_form = dict(bad_form)
            stumble_form["round_back"] = 0.27 + (0.05 * math.sin((f - 54) * 1.6) if f >= 54 else 0.0)
            stumble_form["lean"] = 22.0 + (4.0 * math.sin((f - 54) * 1.3) if f >= 54 else 0.0)
            J = squat_pose(self.body, _clamp(1.04 + wobble, 0.85, 1.12), stumble_form, FLOOR, 520.0)
            heel_deg = stumble_form["heel"] * fault(1.0)
            red_bleed = 1.0
            red_spread = 1.0

        elif f < 104:
            # Phase C: Rewind / snap back to clean upright stance
            headline = "RESET FORM"
            accent = "RESET"
            rw_u = _ease_io((f - 84) / 19.0)
            ph = _lerp(1.0, 0.0, rw_u)
            rw_form = {
                "depth": 1.0,
                "shin": _lerp(bad_form["shin"], 52.0, rw_u),
                "thigh": _lerp(bad_form["thigh"], 196.0, rw_u),
                "lean": _lerp(bad_form["lean"], 0.0, rw_u),
                "heel": _lerp(bad_form["heel"], 0.0, rw_u),
                "head": _lerp(bad_form["head"], 0.0, rw_u),
                "round_back": _lerp(bad_form["round_back"], 0.0, rw_u),
            }
            J = squat_pose(self.body, ph, rw_form, FLOOR, 520.0)
            heel_deg = rw_form["heel"] * fault(ph)
            red_bleed = 1.0 - rw_u
            red_spread = 1.0 - rw_u
            mood = "worried" if rw_u < 0.5 else "proud"

        elif f < 258:
            # Phase D: Slow, ultra-readable corrected rep with dramatic orange muscle lines
            if f < 176:
                headline = "HEELS STAY FLAT"
                accent = "FLAT"
                ph = _ease_io(_clamp((f - 104) / 68.0))
                mood = "proud"
                orange_glow = _lerp(0.35, 0.92, ph)
                orange_pulse = 0.25 * ph
            else:
                headline = "DRIVE THROUGH QUADS"
                accent = "QUADS"
                if f < 190:
                    ph = 1.0
                    orange_glow = 0.95
                    orange_pulse = 0.55
                    mood = "proud"
                else:
                    up_u = _ease_io(_clamp((f - 190) / 64.0))
                    ph = 1.0 - up_u
                    # Peak concentric orange muscle line glow during the upward drive
                    orange_glow = _lerp(1.0, 0.72, up_u)
                    orange_pulse = math.sin(math.pi * _clamp((f - 190) / 64.0))
                    mood = "happy" if up_u > 0.65 else "proud"
            J = squat_pose(self.body, ph, good_form, FLOOR, 520.0)

        else:
            # Phase E: FORM CHECK ink stamp slam
            headline = "DRIVE THROUGH QUADS"
            accent = "QUADS"
            headline_alpha = 1.0 - _clamp((f - 258) / 6.0)
            fig_alpha = _lerp(1.0, 0.0, _clamp((f - 258) / 8.0))
            J = squat_pose(self.body, 0.0, good_form, FLOOR, 520.0)
            mood = "happy"
            orange_glow = 0.5
            # Stamp impact shake at f273..f279
            if 273 <= f <= 279:
                mag = (1.0 - (f - 273) / 6.0) * 14.0
                shake_x = math.sin(f * 3.1) * mag
                shake_y = math.cos(f * 4.3) * mag

        return {
            "t": t,
            "J": J,
            "headline": headline,
            "accent": accent,
            "headline_alpha": headline_alpha,
            "fig_alpha": fig_alpha,
            "zoom_mul": zoom_mul,
            "focus_mix": focus_mix,
            "shake": (shake_x, shake_y),
            "red_bleed": red_bleed,
            "red_spread": red_spread,
            "orange_glow": orange_glow,
            "orange_pulse": orange_pulse,
            "heel_deg": heel_deg,
            "burst_t_since": burst_t_since,
            "mood": mood,
        }

    def render_frame(self, cv: skia.Canvas, f: int) -> dict:
        cv.drawImage(self.bg_img, 0, 0)
        st = self._compute_state(f)
        J = st["J"]

        # Full-body union box across good + bad squat so camera stays rock-steady and fills ~64% height
        box = self._fit_cache.get("union_box")
        if box is None:
            xs, ys = [], []
            for fm in (
                {"depth": 0.88, "shin": 64.0, "thigh": 172.0, "lean": 20.0, "heel": 42.0, "head": 20.0, "round_back": 0.24},
                {"depth": 1.0, "lean": 0.0, "head": 0.0, "round_back": 0.0},
            ):
                for k in range(13):
                    Jk = squat_pose(self.body, k / 12.0, fm, FLOOR, 520.0)
                    for key in ("ball", "ankle", "knee", "hip", "lumbar", "shoulder", "elbow", "wrist", "fingers"):
                        xs.append(Jk[key][0])
                        ys.append(Jk[key][1])
                    hc = self.head_c(Jk)
                    xs += [hc[0] - self.R, hc[0] + self.R]
                    ys += [hc[1] - self.R, hc[1] + self.R]
            box = (min(xs) - 55, min(ys) - 24, max(xs) + 55, FLOOR + 26)
            self._fit_cache["union_box"] = box

        # Full-body target rect: y=330..1535 (~1205px = 62.8% vertical fill, safely above 1620!)
        z_full, f_full, a_full = self.fit(("evolved_full",), box, (70, 330, 1010, 1535))

        # Zoomed camera target: focus on failing lumbar joint, anchored safely in center-upper area
        z = z_full * st["zoom_mul"]
        lumbar = J["lumbar"]
        f_zoom = (lumbar[0] + 105.0, lumbar[1] - 25.0)
        a_zoom = (540.0, 920.0)

        focus = (
            _lerp(f_full[0], f_zoom[0], st["focus_mix"]),
            _lerp(f_full[1], f_zoom[1], st["focus_mix"]),
        )
        anchor = (
            _lerp(a_full[0], a_zoom[0], st["focus_mix"]) + st["shake"][0],
            _lerp(a_full[1], a_zoom[1], st["focus_mix"]) + st["shake"][1],
        )

        # Clip zoomed view cleanly above top headline and strictly above bottom 15% safe zone!
        clip = (0, 290, W, SAFE_BOTTOM - 20)
        pen = Pen(st["t"], 14.0 / z * 1.15, fx_ink.INK_WHITE, 2.0 / z * 1.05)

        if st["fig_alpha"] > 0.01:
            def draw_world(c):
                self._draw_floor_dark(c, pen, box[0] + 15, box[2] - 15, alpha=st["fig_alpha"])
                self._draw_evolved_stickman(
                    c,
                    pen,
                    J,
                    st["mood"],
                    st["t"],
                    red_bleed=st["red_bleed"],
                    red_spread=st["red_spread"],
                    orange_glow=st["orange_glow"],
                    orange_pulse=st["orange_pulse"],
                    heel_deg=st["heel_deg"],
                    burst_t_since=st["burst_t_since"],
                    alpha=st["fig_alpha"],
                )

            self.world(cv, z, focus, anchor, draw_world, clip=clip)

        # Top headline (bold white uppercase, max 3 words, single label per screen)
        self.draw_top_headline(cv, st["headline"], st["accent"], st["headline_alpha"])

        # Ending FORM CHECK ink stamp slam
        if f >= 264:
            fx_ink.draw_form_check_stamp(cv, f, start_frame=264, cx=540.0, cy=860.0)

        return st
