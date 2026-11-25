"""output/concepts/gen_characters/sheet.jpg: 4 generated concepts, 2 part sheets (auto-segmented),
rigged pose test of the best one. Run: nice -n 19 /workspace/venv-pilots/bin/python -m pilots.gen_characters_sheet"""
from __future__ import annotations

import os

from PIL import Image, ImageDraw, ImageFont

from . import gen_pose_test as GT
from .gen_chars import RAW, ROOT
from .gen_cutout import segment

OUT = os.path.join(ROOT, "output", "concepts", "gen_characters")
GF = "/usr/share/fonts/truetype/sand-box/google/"
F = lambda n, s: ImageFont.truetype(GF + n, s)
ANTON = lambda s: ImageFont.truetype("/usr/share/fonts/truetype/sand-box/google/Anton/Anton-Regular.ttf", s)
BAR = lambda s: F("Barlow Condensed/BarlowCondensed-Bold.ttf", s)
BG, CARD, WHITE, ORANGE, GREY, RED = (16, 19, 24), (27, 32, 41), (247, 244, 236), (255, 90, 31), (174, 182, 194), (255, 42, 59)

CONCEPTS = [
    ("c1_cute_chibi_strongman.jpg", "CHIBI STRONGMAN", "CUTE", "Big-head chibi kid with comic strongman arms, orange tank + sweatband.", True),
    ("c2_cute_bear_lifter.jpg", "POLAR BEAR LIFTER", "CUTE", "Chubby baby polar bear in an orange lifting belt and knee sleeves.", False),
    ("c3_cool_visor_athlete.jpg", "VISOR ATHLETE", "COOL", "Faceless porcelain athlete, one orange visor stripe, orange high-tops.", False),
    ("c4_cool_ink_boxer.jpg", "INK BOXER", "COOL", "Buzz-cut boxer, black hoodie, orange hand wraps, nose band-aid.", True),
]


def build():
    _, paths = GT.build()
    W = 2160
    H = 230 + 900 + 70 + 900 + 70 + 1000 + 60
    sh = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(sh)
    d.text((30, 30), "FORMCHECK.INK", font=ANTON(92), fill=WHITE)
    d.text((640, 52), "GENERATED CHARACTERS + CUTOUT RIG TEST  v1", font=BAR(56), fill=ORANGE)
    d.text((30, 160), "Original characters generated from style traits only (flat vector, bold outline, one accent colour). Free tools, no paid assets.",
           font=BAR(34), fill=(154, 163, 176))
    # 1) concepts
    y = 230
    cw = 510
    for i, (fn, name, tag, line, pick) in enumerate(CONCEPTS):
        x = 30 + i * (cw + 20)
        d.rounded_rectangle((x, y, x + cw, y + 880), 24, fill=CARD)
        im = Image.open(os.path.join(RAW, fn)).convert("RGB"); im.thumbnail((cw - 30, 640))
        sh.paste(im, (x + (cw - im.size[0]) // 2, y + 15))
        d.text((x + 20, y + 670), f"{i + 1}  {name}", font=ANTON(50), fill=WHITE)
        d.text((x + 20, y + 742), tag + ("   /  SHORTLIST" if pick else ""), font=BAR(36), fill=ORANGE if pick else GREY)
        words, ln, yy = line.split(), "", y + 790
        for w in words:
            if d.textlength(ln + " " + w, font=BAR(30)) > cw - 40:
                d.text((x + 20, yy), ln.strip(), font=BAR(30), fill=(216, 220, 227)); ln, yy = w, yy + 36
            else:
                ln += " " + w
        d.text((x + 20, yy), ln.strip(), font=BAR(30), fill=(216, 220, 227))
    # 2) part sheets with automatic segmentation boxes
    y += 900 + 20
    d.text((30, y), "PART SHEETS  (generated; boxes = automatic background flood-fill segmentation, 9/9 parts found)", font=BAR(44), fill=WHITE)
    y += 60
    for j, (fn, name) in enumerate((("parts_c1_chibi.jpg", "CHIBI STRONGMAN"), ("parts_c4_boxer.jpg", "INK BOXER"))):
        img, _, parts = segment(os.path.join(RAW, fn))
        img = img.copy(); dd = ImageDraw.Draw(img)
        for k, p in enumerate(parts):
            dd.rectangle(p["bbox"], outline=(0, 200, 255), width=4); dd.text((p["bbox"][0] + 6, p["bbox"][1] + 2), str(k), font=BAR(30), fill=(0, 160, 230))
        img.thumbnail((700, 700))
        x = 30 + j * 1065
        sh.paste(img, (x, y))
        d.text((x + 720, y + 10), name, font=ANTON(48), fill=WHITE)
        notes = (["heads: 3 expressions OK", "torso: tank w/ armhole", "arm parts = whole arms", "  (cut in code)", "thigh = shorts + 2 legs", "  (re-mapped in code)"] if j == 0 else
                 ["heads: 3 expressions OK", "torso has arm stub", "upper arm incl. forearm", "shin part = bent knee", "sneaker OK", "(not rigged yet)"])
        for k, n in enumerate(notes):
            d.text((x + 720, y + 80 + k * 42), n, font=BAR(32), fill=(216, 220, 227))
    # 3) rigged pose test
    y += 720 + 40
    d.text((30, y), "RIGGED IN CODE  (chibi parts cut automatically, driven by rig.squat_pose, fixed 9:16 layout)", font=BAR(44), fill=WHITE)
    y += 60
    fw = int(1080 * 0.40); fh = int(1920 * 0.40)
    # generated still vs rigged stand
    ref = Image.open(os.path.join(RAW, CONCEPTS[0][0])).convert("RGB"); ref.thumbnail((fw, fh))
    d.rounded_rectangle((30, y, 30 + fw, y + fh), 18, fill=(255, 255, 255)); sh.paste(ref, (30 + (fw - ref.size[0]) // 2, y + (fh - ref.size[1]) // 2))
    d.text((40, y + fh + 4), "GENERATED STILL", font=BAR(34), fill=GREY)
    for k, (p, lab, col) in enumerate(zip(paths, ("RIGGED: STAND", "RIGGED: BAD FORM", "RIGGED: GOOD REP"), (WHITE, RED, ORANGE))):
        im = Image.open(p).convert("RGB").resize((fw, fh), Image.LANCZOS)
        x = 30 + (k + 1) * (fw + 30)
        sh.paste(im, (x, y)); d.rectangle((x, y, x + fw, y + fh), outline=(58, 66, 82), width=3)
        d.text((x + 10, y + fh + 4), lab, font=BAR(34), fill=col)
    x = 30 + 4 * (fw + 30)
    tips = ["What survived:", "+ face + hair", "+ standing silhouette", "", "What broke:", "- elbow/knee seams", "- neck cut edge", "- thighs hidden",
            "- shorts hem hard edge", "- far limbs look muddy", "- no orange muscle line", "  (thigh not visible)"]
    for k, n in enumerate(tips):
        d.text((x, y + 10 + k * 44), n, font=BAR(32), fill=ORANGE if n.endswith(":") else (216, 220, 227))
    sh = sh.crop((0, 0, W, y + fh + 60))
    p = os.path.join(OUT, "sheet.jpg"); sh.save(p, quality=92)
    return p


if __name__ == "__main__":
    print(build())
