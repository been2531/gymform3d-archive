"""Render Evolved Style B2 Squat preview MP4 + 12-cut contact sheet."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import skia
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pilots.style_b2_evolved import H, SAFE_BOTTOM, StyleB2Evolved, W  # noqa: E402

OUT_DIR = ROOT / "output" / "concepts" / "evolved_stickman"
OUT_MP4 = OUT_DIR / "squat_preview.mp4"
OUT_SHEET = OUT_DIR / "squat_sheet_12cut.jpg"

FPS = 30
TOTAL_FRAMES = 330  # 11.0s
# Carefully chosen to capture: hook, descent, overload, burst+zoom+shake, rewind, slow good rep + orange lines, mid-slam stamp
SHEET_FRAMES = [0, 24, 42, 55, 62, 92, 134, 176, 218, 254, 275, 310]

FONT_BOLD = "/usr/share/fonts/truetype/sand-box/google/Barlow Condensed/BarlowCondensed-Bold.ttf"
FONT_MONO = "/usr/share/fonts/truetype/sand-box/google/Space Mono/SpaceMono-Bold.ttf"


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size) if os.path.exists(path) else ImageFont.load_default()


def build_12cut_sheet(frames_rgb: dict[int, np.ndarray], out_path: Path) -> None:
    cell_w, cell_h = 390, 693
    hdr_h = 42
    pad = 18
    cols, rows = 4, 3
    top_banner = 104

    sheet_w = pad + cols * (cell_w + pad)
    sheet_h = top_banner + rows * (cell_h + hdr_h + pad) + pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (10, 12, 15))
    draw = ImageDraw.Draw(sheet)

    f_title = _font(FONT_BOLD, 42)
    f_sub = _font(FONT_MONO, 20)
    f_cell = _font(FONT_MONO, 20)

    draw.text((pad, 18), "EVOLVED B2 STICKMAN: SQUAT  |  @formcheck.ink", font=f_title, fill=(244, 241, 234))
    draw.text((pad, 66), "Bad Fail + Red Ink-Bleed + Punch-Zoom Shake -> Slow Fix + Orange Lines -> FORM CHECK", font=f_sub, fill=(140, 150, 166))

    highlights = {0, 55, 62, 176, 275}
    for idx, fnum in enumerate(SHEET_FRAMES):
        r, c = divmod(idx, cols)
        x = pad + c * (cell_w + pad)
        y = top_banner + r * (cell_h + hdr_h + pad)

        draw.rectangle([x, y, x + cell_w, y + hdr_h], fill=(22, 26, 32))
        tag = f"#{idx + 1:02d}  f{fnum:03d}  ({fnum / FPS:.2f}s)"
        draw.text((x + 12, y + 9), tag, font=f_cell, fill=(255, 90, 31) if fnum in highlights else (220, 224, 230))

        im = Image.fromarray(frames_rgb[fnum], mode="RGB").resize((cell_w, cell_h), Image.Resampling.LANCZOS)
        sheet.paste(im, (x, y + hdr_h))
        draw.rectangle([x, y, x + cell_w, y + hdr_h + cell_h], outline=(42, 48, 58), width=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=93)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ep = {
        "id": "evolved_squat",
        "exercise": "squat",
        "muscles": ["quads", "glutes", "core"],
        "fps": FPS,
        "duration": TOTAL_FRAMES / FPS,
        "B2": {"scenes": []},
    }
    style = StyleB2Evolved(ep)
    surf = skia.Surface(W, H)

    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgba",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "17", "-preset", "medium", "-movflags", "+faststart",
        str(OUT_MP4),
    ]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    sheet_frames: dict[int, np.ndarray] = {}
    sheet_set = set(SHEET_FRAMES)
    max_bottom_diff = 0
    bg_bottom = np.array([14, 16, 19], dtype=np.int16)

    prev_small = None
    f0_motion = 0.0

    for f in range(TOTAL_FRAMES):
        cv = surf.getCanvas()
        style.render_frame(cv, f)
        arr = surf.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType)
        enc.stdin.write(arr.tobytes())

        rgb = arr[:, :, :3]
        bottom_crop = rgb[int(H * 0.85):, :, :].astype(np.int16)
        diff = int(np.abs(bottom_crop - bg_bottom).max())
        if diff > max_bottom_diff:
            max_bottom_diff = diff

        small = rgb[::4, ::4, :].astype(np.int16)
        if f == 1 and prev_small is not None:
            f0_motion = float((np.abs(small - prev_small).max(axis=2) > 6).mean())
        prev_small = small

        if f in sheet_set:
            sheet_frames[f] = rgb.copy()

    enc.stdin.close()
    rc = enc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {rc}")

    build_12cut_sheet(sheet_frames, OUT_SHEET)
    print(f"[evolved_squat] bottom_15pct_clear={max_bottom_diff <= 2} (max_diff={max_bottom_diff}), f0_motion={f0_motion:.4f}")
    print(f"[evolved_squat] done in {time.time() - t0:.1f}s -> {OUT_MP4} & {OUT_SHEET}")


if __name__ == "__main__":
    main()
