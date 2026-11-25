"""Cutout pipeline for generated character part sheets (free tools only: PIL + numpy).

segment(path) -> list of parts (RGBA crops + bbox) by flood-filling the plain background from the
border and labelling the remaining connected components. No model download needed.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def fg_mask(img: Image.Image, thr: int = 236) -> np.ndarray:
    a = np.asarray(img.convert("RGB")).astype(np.int16)
    white = (a.min(axis=2) >= thr)
    b = Image.fromarray(np.where(white, 255, 0).astype(np.uint8)).copy()  # array-backed images do not floodfill in place
    W, H = b.size
    for seed in ((0, 0), (W - 1, 0), (0, H - 1), (W - 1, H - 1)):
        if b.getpixel(seed) == 255:
            ImageDraw.floodfill(b, seed, 128)
    m = np.asarray(b) != 128
    # close pin-holes in the outline and drop JPEG fringe
    mi = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    return np.asarray(mi) > 127


def components(mask: np.ndarray, min_px: int = 1500):
    lab = Image.fromarray(np.where(mask, 255, 0).astype(np.uint8))
    out = []
    arr = np.asarray(lab).copy()
    val = 1
    while True:
        ys, xs = np.nonzero(arr == 255)
        if len(ys) == 0 or val > 250:
            break
        im = Image.fromarray(arr).copy()
        ImageDraw.floodfill(im, (int(xs[0]), int(ys[0])), val)
        arr = np.asarray(im).copy()
        sel = arr == val
        n = int(sel.sum())
        if n >= min_px:
            yy, xx = np.nonzero(sel)
            out.append({"label": val, "n": n, "bbox": (int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1)})
        arr[sel] = 0
        val += 1
    return out, arr


def segment(path: str, thr: int = 236, min_px: int = 1500, merge_px: int = 60, merge_gap: int = 90):
    """Big components = parts. Small detached marks (sweat drops, zap lines) within merge_gap px of a
    part's box are merged into that part instead of being lost."""
    img = Image.open(path).convert("RGB")
    mask = fg_mask(img, thr)
    allc, _ = components(mask, merge_px)
    comps = [dict(c) for c in allc if c["n"] >= min_px]
    for c in allc:
        if c["n"] >= min_px:
            continue
        x0, y0, x1, y1 = c["bbox"]
        best, bd = None, 1e9
        for p in comps:
            px0, py0, px1, py1 = p["bbox"]
            dx = max(px0 - x1, x0 - px1, 0); dy = max(py0 - y1, y0 - py1, 0)
            dd = max(dx, dy)
            if dd < bd:
                best, bd = p, dd
        if best is not None and bd <= merge_gap:
            bx0, by0, bx1, by1 = best["bbox"]
            best["bbox"] = (min(bx0, x0), min(by0, y0), max(bx1, x1), max(by1, y1))
    # erode 1px: removes the light JPEG fringe; the black outline (~5px) absorbs it
    am = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(3))
    am = am.filter(ImageFilter.GaussianBlur(0.7))  # soft 1px edge: no stair-step aliasing when rotated/warped
    rgba = np.dstack([np.asarray(img), np.asarray(am)])
    parts = []
    # reading order: cluster rows by vertical centre (robust to parts of different heights)
    comps.sort(key=lambda c: (c["bbox"][1] + c["bbox"][3]) / 2)
    rows, cur = [], []
    for c in comps:
        cy = (c["bbox"][1] + c["bbox"][3]) / 2
        if cur and cy - (cur[-1]["bbox"][1] + cur[-1]["bbox"][3]) / 2 > 0.35 * (cur[-1]["bbox"][3] - cur[-1]["bbox"][1]):
            rows.append(cur); cur = []
        cur.append(c)
    if cur:
        rows.append(cur)
    ordered = [c for r in rows for c in sorted(r, key=lambda c: c["bbox"][0])]
    for c in ordered:
        x0, y0, x1, y1 = c["bbox"]
        parts.append({"bbox": c["bbox"], "n": c["n"], "rgba": Image.fromarray(rgba[y0:y1, x0:x1].copy(), "RGBA")})
    return img, mask, parts


def soft_alpha(rgba: Image.Image, feather: int = 1) -> Image.Image:
    r, g, b, a = rgba.split()
    a = a.filter(ImageFilter.GaussianBlur(feather))
    return Image.merge("RGBA", (r, g, b, a))
