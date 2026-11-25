"""Proof of automation: generated character -> cutout parts -> rig.squat_pose -> fixed 9:16 layout.
Run: nice -n 19 /workspace/venv-pilots/bin/python -m pilots.gen_pose_test
"""
from __future__ import annotations

import os

import skia

from . import characters as C
from . import reel_layout as RL
from .cutout_puppet import CutoutPuppet
from .gen_chars import CHIBI, ROOT

OUT = os.path.join(ROOT, "output", "concepts", "gen_characters")
GOOD_UPRIGHT = {"depth": 1.0, "lean": -12.0, "head": 0.0, "round_back": 0.0}
BAD = {"depth": 0.9, "shin": 64.0, "thigh": 174.0, "lean": 22.0, "heel": 0.0, "head": 14.0, "round_back": 0.34}
POSES = [
    ("stand", 0.0, C.GOOD, "neutral", [("SQUAT", 0), ("CHECK", 1)]),
    ("bad", 1.0, BAD, "shock", [("BACK", 0), ("ROUNDING?", 1)]),
    ("good", 1.0, GOOD_UPRIGHT, "proud", [("CHEST", 0), ("UP", 1)]),
]
FLOOR = 1000.0


def frame_transform(P):
    J0 = P.pose(0.0, C.GOOD, FLOOR, 500.0)
    x0, y0, x1, y1 = P.world_bbox([J0])
    s = RL.CHAR_H / (FLOOR - y0)
    return s, (RL.CHAR_CX - 500.0 * s, RL.FEET_Y - FLOOR * s)


def render(P, key, ph, form, expr, hook, t=0.4):
    s, (ox, oy) = frame_transform(P)
    J = P.pose(ph, form, FLOOR, 500.0)
    # character layer alone (also the source for the callout)
    layer = skia.Surface(RL.W, RL.H); lc = layer.getCanvas(); RL.draw_bg(lc)
    lc.save(); lc.translate(ox, oy); lc.scale(s, s)
    P.draw(lc, J, expr, red_back=(key == "bad"), orange=0.0, t=t)
    lc.restore()
    char_img = layer.makeImageSnapshot()
    surf = skia.Surface(RL.W, RL.H); cv = surf.getCanvas()
    cv.drawImage(char_img, 0, 0)
    if key == "bad":
        lum = P.back_pts(J)[1]
        jp = (ox + lum[0] * s, oy + lum[1] * s)
        RL.draw_callout_crop(cv, char_img, jp, zoom=1.9)
        RL.draw_gauge(cv, 0.86, C.RED)
    elif key == "good":
        RL.draw_gauge(cv, 0.42, C.ORANGE)
    RL.draw_hook(cv, hook)
    img = surf.makeImageSnapshot()
    assert RL.bottom_clear(img), key + ": bottom 15% not empty"
    return img


def build():
    P = CutoutPuppet(CHIBI["sheet"], CHIBI)
    os.makedirs(os.path.join(OUT, "rigged"), exist_ok=True)
    paths = []
    for key, ph, form, expr, hook in POSES:
        img = render(P, key, ph, form, expr, hook)
        p = os.path.join(OUT, "rigged", f"chibi_{key}_1080x1920.png"); img.save(p, skia.kPNG); paths.append(p)
    # cutout parts as separate layer PNGs (what the rig actually uses)
    pd = os.path.join(OUT, "rigged", "parts"); os.makedirs(pd, exist_ok=True)
    for k in ("upper_arm", "forearm", "thigh", "shin"):
        P.seg[k + "_pil"].save(os.path.join(pd, k + ".png"))
    P.torso_pil.save(os.path.join(pd, "torso_shorts.png"))
    for ex, i in CHIBI["heads"].items():
        P.parts[i]["rgba"].save(os.path.join(pd, f"head_{ex}.png"))
    P.parts[CHIBI["shoe"]["part"]]["rgba"].save(os.path.join(pd, "shoe.png"))
    return P, paths


if __name__ == "__main__":
    for p in build()[1]:
        print(p)
