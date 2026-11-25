"""Part maps for generated characters (which sheet part is which bone, where to cut, anchors).
Generated sheets keep the same 3x3 grid order: heads(neutral, shock, proud) / torso, arm, arm / leg, leg, shoe."""
from __future__ import annotations

import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "output", "concepts", "gen_characters", "raw")


def row_centre(a, f):
    al = a[:, :, 3]; h = al.shape[0]; y = int(f * h)
    xs = np.nonzero(al[y] > 127)[0]
    return (float(xs.min() + xs.max()) / 2, float(y))


def centroid(a, y0f=0.0, y1f=1.0, colour=None, tol=40):
    al = a[:, :, 3] > 127
    h = al.shape[0]
    sel = np.zeros_like(al); sel[int(y0f * h):int(y1f * h)] = True
    sel &= al
    if colour is not None:
        sel &= (np.abs(a[:, :, :3].astype(int) - np.array(colour)).sum(axis=2) < tol)
    yy, xx = np.nonzero(sel)
    return (float(xx.mean()), float(yy.mean()))


def frac(a, fx, fy):
    return (fx * a.shape[1], fy * a.shape[0])


CHIBI = {
    "sheet": os.path.join(RAW, "parts_c1_chibi.jpg"),
    "outline": 5,
    "heads": {"neutral": 0, "shock": 1, "proud": 2},
    "segments": {
        "upper_arm": {"part": 4, "rows": (0.0, 0.54), "round": (False, True), "prox": lambda a: row_centre(a, 0.16)},
        "forearm": {"part": 5, "rows": (0.46, 1.0), "round": (True, False), "dist": lambda a: centroid(a, 0.72, 1.0)},
        "thigh": {"part": 7, "rows": (0.0, 0.52), "round": (False, True), "prox": lambda a: row_centre(a, 0.2)},
        "shin": {"part": 7, "rows": (0.42, 0.88), "round": (True, False)},
    },
    "torso": {"part": 3,
              "hip": lambda a: (row_centre(a, 0.9)[0], 0.86 * a.shape[0]),
              "under": {"part": 6, "rows": (0.0, 0.44), "overlap": 26, "hip_f": 0.3},
              "shoulder": lambda a: centroid(a, 0.0, 0.6, colour=(245, 200, 160), tol=90)},
    "shoe": {"part": 8, "ankle": lambda a: frac(a, 0.30, 0.42), "ball": lambda a: frac(a, 0.86, 0.74)},
    "neck": 18.0,
    "stretch": {"thigh": 1.75, "shin": 1.25, "upper_arm": 1.15, "forearm": 1.0},
}
