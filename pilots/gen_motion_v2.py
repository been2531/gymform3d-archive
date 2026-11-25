"""v2 motion test for generated cutout characters in the fixed 9:16 reel layout (silent, 1080x1920, 30fps).
Squat timeline (10 s): FAIL 0-1s (punch zoom + red failing joint) -> callout hold -> RESET -> slow GOOD rep -> STAMP.
Boxer extra: 3 s jab-cross readability snippet.
Run: nice -n 19 /workspace/venv-pilots/bin/python -m pilots.gen_motion_v2
"""
from __future__ import annotations

import json
import math
import os
import subprocess

import numpy as np
import skia
from PIL import Image, ImageDraw, ImageFont

from . import characters as C
from . import fx_ink
from . import reel_layout as RL
from .cutout_puppet2 import GenPuppet
from .rig_boxing import boxing_pose

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(ROOT, "output", "concepts", "gen_characters", "v2")
RAW = os.path.join(V2, "raw")
FPS, N = 30, 300
BAD = {"depth": 0.9, "shin": 64.0, "thigh": 174.0, "lean": 22.0, "heel": 0.0, "head": 14.0, "round_back": 0.3}
GOOD = {"depth": 1.0, "lean": -6.0, "head": 0.0, "round_back": 0.0}
WF = 1000.0  # world floor for the rig


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease(x):
    x = clamp(x); return 0.5 - 0.5 * math.cos(math.pi * x)


def ease_out(x):
    x = clamp(x); return 1 - (1 - x) ** 3


def back_out(x, k=1.7):
    x = clamp(x) - 1; return 1 + (k + 1) * x ** 3 + k * x ** 2


def mix(a, b, t):
    keys = set(a) | set(b)
    dflt = {"depth": 1.0, "shin": 52.0, "thigh": 196.0, "lean": 0.0, "heel": 0.0, "head": 0.0, "round_back": 0.0}
    return {k: a.get(k, dflt[k]) * (1 - t) + b.get(k, dflt[k]) * t for k in keys}


def squat_state(f):
    """Returns phase, form, expr, hook, fx dict for frame f."""
    st = {"zoom": 1.0, "shake": 0.0, "red": False, "callout": 0.0, "gauge": None, "burst": None,
          "orange": 0.0, "stamp": False, "alpha": 1.0}
    if f < 24:                                   # FAIL: fast descent into the rounded-back bottom
        ph = 0.24 + 0.76 * ease_out(f / 24); form = BAD; expr = "shock" if f >= 12 else "neutral"
        hook = [("BACK", 0), ("ROUNDING?", 1)]
        st["red"] = f >= 14
        if f >= 16:
            st["burst"] = (f - 16) / FPS
    elif f < 90:                                 # punch zoom, hold with callout, pull back
        ph = 1.0; form = BAD; expr = "shock"; hook = [("BACK", 0), ("ROUNDING?", 1)]
        st["red"] = True
        zin = back_out((f - 20) / 10) if f < 72 else 1 - ease((f - 72) / 16)
        st["zoom"] = 1 + 0.55 * zin
        st["shake"] = max(0.0, 1 - (f - 24) / 14) * 14
        st["callout"] = ease_out((f - 34) / 8) * (1 - ease((f - 74) / 8))
        st["gauge"] = (0.86 * ease_out((f - 30) / 12), C.RED)
        if f < 40:
            st["burst"] = (f - 16) / FPS
    elif f < 114:                                # RESET: rise, morph bad->good
        u = (f - 90) / 24; ph = 1 - ease(u); form = mix(BAD, GOOD, ease(u)); expr = "neutral"
        hook = [("RESET", 1)]
    elif f < 240:                                # slow good rep: 2s down, hold, 1.5s up
        g = f - 114
        if g < 60:
            ph = ease(g / 60)
        elif g < 78:
            ph = 1.0
        else:
            ph = 1 - ease((g - 78) / 46)
        form = GOOD; expr = "proud" if g >= 50 else "neutral"; hook = [("CHEST", 0), ("UP", 1)]
        st["orange"] = clamp((g - 30) / 20) * (1 - clamp((g - 110) / 14))
        st["gauge"] = (0.42 * ease_out((g - 10) / 20), C.ORANGE)
    else:                                        # STAMP
        ph = 0.0; form = GOOD; expr = "proud"; hook = []
        st["stamp"] = True; st["alpha"] = 1 - 0.65 * ease((f - 244) / 12)
    return ph, form, expr, hook, st


class Stage:
    def __init__(self, P: GenPuppet, cx=RL.CHAR_CX):
        self.P = P
        J0 = P.pose_squat(0.0, GOOD, WF, 500.0)
        top = P.head_top(J0); sole = P.sole_y(J0)
        self.s = RL.CHAR_H / (sole - top)
        self.ox = cx - 500.0 * self.s
        self.oy = RL.FEET_Y - sole * self.s
        self.sole_w = sole

    def to_frame(self, p):
        return (self.ox + p[0] * self.s, self.oy + p[1] * self.s)


def draw_char_layer(stage: Stage, J, expr, zoom, focus, shake_xy, **kw):
    surf = skia.Surface(RL.W, RL.H); cv = surf.getCanvas()
    RL.draw_bg(cv)
    cv.save()
    cv.clipRect(skia.Rect.MakeLTRB(0, 0, RL.W, RL.SAFE_Y - 6))   # punch-in crops the feet; bottom 15% stays empty
    cv.translate(focus[0] + shake_xy[0], focus[1] + shake_xy[1]); cv.scale(zoom, zoom); cv.translate(-focus[0], -focus[1])
    cv.translate(stage.ox, stage.oy); cv.scale(stage.s, stage.s)
    stage.P.draw(cv, J, expr, scale=stage.s * zoom, **kw)
    cv.restore()
    return surf, cv


def render_squat_frame(stage: Stage, f):
    ph, form, expr, hook, st = squat_state(f)
    P = stage.P
    J = P.pose_squat(ph, form, WF, 500.0)
    back_mid = P.back_pts(J)[1]
    jp0 = stage.to_frame(back_mid)
    focus = (jp0[0] + 60, jp0[1] - 40)
    rng = np.random.default_rng(f)
    sh = st["shake"]; shake_xy = (rng.uniform(-sh, sh), rng.uniform(-sh, sh)) if sh > 0 else (0.0, 0.0)
    surf, cv = draw_char_layer(stage, J, expr, st["zoom"], focus, shake_xy, red_back=st["red"], orange=st["orange"],
                               t=f / FPS, alpha=st["alpha"])
    z = st["zoom"]
    jp = (focus[0] + shake_xy[0] + (jp0[0] - focus[0]) * z, focus[1] + shake_xy[1] + (jp0[1] - focus[1]) * z)
    if st["burst"] is not None:
        fx_ink.draw_joint_failure_burst(cv, jp, st["burst"], 70.0 * z, f / FPS)
    if st["callout"] > 0.02:
        layer = surf.makeImageSnapshot()
        cv.saveLayerAlpha(None, int(255 * st["callout"]))
        RL.draw_callout_crop(cv, layer, jp, zoom=1.7)
        cv.restore()
    if st["gauge"]:
        RL.draw_gauge(cv, *st["gauge"])
    if st["stamp"]:
        fx_ink.draw_form_check_stamp(cv, f, 246, *RL.STAMP_C)
    RL.draw_hook(cv, hook)
    return surf.makeImageSnapshot()


def boxer_frame(stage: Stage, f):
    """3 s: guard bounce -> jab (lead/far) -> cross (rear/near) -> guard."""
    t = f / FPS
    jab = ease_out((f - 14) / 7) * (1 - ease((f - 23) / 8))
    cross = ease_out((f - 36) / 7) * (1 - ease((f - 47) / 10))
    bounce = math.sin(t * 2 * math.pi * 2.0)
    P = stage.P
    J = boxing_pose(P.body, jab, cross, bounce, WF, 480.0)
    hit = max(jab if 18 <= f <= 26 else 0, cross if 40 <= f <= 50 else 0)
    zoom = 1 + 0.05 * hit
    focus = (560.0, 900.0)
    surf, cv = draw_char_layer(stage, J, "proud" if f > 52 else ("shock" if 40 <= f <= 50 else "neutral"),
                               zoom, focus, (0.0, 0.0))
    # orange speed lines behind the extending fist (lines only)
    for key, amt, s_key in (("wrist2", jab, "shoulder2"), ("wrist", cross, "shoulder")):
        if amt > 0.55:
            w = stage.to_frame(J[key]); s0 = stage.to_frame(J[s_key])
            w = (focus[0] + (w[0] - focus[0]) * zoom, focus[1] + (w[1] - focus[1]) * zoom)
            s0 = (focus[0] + (s0[0] - focus[0]) * zoom, focus[1] + (s0[1] - focus[1]) * zoom)
            dx, dy = w[0] - s0[0], w[1] - s0[1]; n = math.hypot(dx, dy) or 1; ux, uy = dx / n, dy / n
            for i, off in enumerate((-34, 0, 34)):
                a = (w[0] - ux * (70 + 20 * i) - uy * off, w[1] - uy * (70 + 20 * i) + ux * off)
                b = (a[0] - ux * (120 + 30 * (1 - abs(off) / 34)), a[1] - uy * (120 + 30 * (1 - abs(off) / 34)))
                p = skia.Paint(AntiAlias=True, Color=C.ORANGE, Style=skia.Paint.kStroke_Style, StrokeWidth=9)
                p.setStrokeCap(skia.Paint.kRound_Cap); p.setAlphaf(clamp((amt - 0.55) / 0.35))
                cv.drawLine(*a, *b, p)
    RL.draw_hook(cv, [("JAB.", 0), ("CROSS.", 1)])
    return surf.makeImageSnapshot()


def encode(frames_fn, n, path):
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba",
           "-s", f"{RL.W}x{RL.H}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-crf", "17", "-preset", "medium", "-movflags", "+faststart", path]
    pr = subprocess.Popen(["nice", "-n", "19"] + cmd, stdin=subprocess.PIPE)
    keep = {}
    bad_bottom = []
    for f in range(n):
        img = frames_fn(f)
        if not RL.bottom_clear(img):
            bad_bottom.append(f)
        arr = img.toarray(colorType=skia.kRGBA_8888_ColorType)
        pr.stdin.write(arr.tobytes())
        keep[f] = arr[:, :, :3].copy() if f % 1 == 0 else None
    pr.stdin.close(); rc = pr.wait()
    if rc:
        raise RuntimeError("ffmpeg failed")
    return keep, bad_bottom


def contact_sheet(frames, cuts, path, title, cols=4, sc=0.3, labels=None):
    fw, fh = int(RL.W * sc), int(RL.H * sc)
    rows = math.ceil(len(cuts) / cols)
    W = cols * fw + (cols + 1) * 16; H = 110 + rows * (fh + 60) + 20
    sh = Image.new("RGB", (W, H), (16, 19, 24)); d = ImageDraw.Draw(sh)
    fnt = ImageFont.truetype("/usr/share/fonts/truetype/sand-box/google/Anton/Anton-Regular.ttf", 48)
    sm = ImageFont.truetype("/usr/share/fonts/truetype/sand-box/google/Barlow Condensed/BarlowCondensed-Bold.ttf", 30)
    d.text((16, 24), title, font=fnt, fill=(247, 244, 236))
    for i, f in enumerate(cuts):
        r, c = divmod(i, cols)
        x = 16 + c * (fw + 16); y = 110 + r * (fh + 60)
        im = Image.fromarray(frames[f]).resize((fw, fh), Image.LANCZOS)
        sh.paste(im, (x, y)); d.rectangle((x, y, x + fw, y + fh), outline=(58, 66, 82), width=2)
        lab = f"{i + 1:02d}  {f / FPS:4.1f}s" + (f"  {labels[i]}" if labels else "")
        d.text((x + 4, y + fh + 10), lab, font=sm, fill=(174, 182, 194))
    sh.save(path, quality=92)
    # near-duplicate metric: min mean-abs-diff between consecutive cuts (0..255)
    diffs = [float(np.abs(frames[a].astype(int) - frames[b].astype(int)).mean()) for a, b in zip(cuts, cuts[1:])]
    return min(diffs), diffs


SQUAT_CUTS = [6, 18, 27, 50, 84, 100, 128, 150, 186, 218, 249, 258]
SQUAT_LABELS = ["fail", "fail hit", "punch zoom", "callout", "pull back", "reset", "good down", "deep",
                "proud bottom", "drive up", "stamp in", "stamp hit"]
BOX_CUTS = [6, 20, 30, 44, 55, 80]


def run(char):
    P = GenPuppet(os.path.join(RAW, f"{char}_heads.jpg"), os.path.join(RAW, f"{char}_body.jpg"))
    stage = Stage(P)
    out = {}
    mp4 = os.path.join(V2, f"{char}_squat_10s.mp4")
    frames, badb = encode(lambda f: render_squat_frame(stage, f), N, mp4)
    md, diffs = contact_sheet(frames, SQUAT_CUTS, os.path.join(V2, f"{char}_squat_sheet_12cut.jpg"),
                              f"{char.upper()}  SQUAT  10s  (generated cutout puppet)", labels=SQUAT_LABELS)
    out["squat"] = {"mp4": mp4, "bottom_violations": badb, "min_cut_diff": round(md, 2), "cut_diffs": [round(x, 1) for x in diffs]}
    if char == "boxer":
        bstage = Stage(P, cx=400.0)
        mp4b = os.path.join(V2, "boxer_jabcross_3s.mp4")
        bf, badb2 = encode(lambda f: boxer_frame(bstage, f), 90, mp4b)
        md2, d2 = contact_sheet(bf, BOX_CUTS, os.path.join(V2, "boxer_jabcross_sheet_6cut.jpg"), "BOXER  JAB-CROSS  3s", cols=6, sc=0.28,
                                labels=["guard", "jab", "back", "cross", "back", "guard"])
        out["jabcross"] = {"mp4": mp4b, "bottom_violations": badb2, "min_cut_diff": round(md2, 2)}
    # full-res stills for review
    for f in (27, 186, 252):
        Image.fromarray(frames[f]).save(os.path.join(V2, "_work", f"{char}_f{f:03d}.png"))
    return out


if __name__ == "__main__":
    os.makedirs(os.path.join(V2, "_work"), exist_ok=True)
    res = {c: run(c) for c in ("visor", "boxer")}
    json.dump(res, open(os.path.join(V2, "_work", "qa.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
