"""Playwright HTML5 Canvas renderer -> 1080x1920 30fps MP4 + 12-cut sheet (Concept 1)."""
from __future__ import annotations

import base64
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
SCENE_HTML = Path(__file__).resolve().parent / "scene.html"
OUT_DIR = ROOT / "output" / "concepts" / "motion_graphics"
OUT_MP4 = OUT_DIR / "physics_lab_preview.mp4"
OUT_SHEET = OUT_DIR / "physics_lab_sheet_12cut.jpg"

FPS = 30
TOTAL_FRAMES = 330  # 11.0s
SHEET_FRAMES = [0, 28, 56, 84, 112, 140, 168, 198, 228, 258, 290, 318]

FONT_BOLD = "/usr/share/fonts/truetype/sand-box/google/Barlow Condensed/BarlowCondensed-Bold.ttf"
FONT_MONO = "/usr/share/fonts/truetype/sand-box/google/Space Mono/SpaceMono-Bold.ttf"


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size) if os.path.exists(path) else ImageFont.load_default()


def build_12cut_sheet(frames_dir: Path, out_path: Path, title: str, subtitle: str) -> None:
    cell_w, cell_h = 390, 693  # exact 9:16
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
    f_cell = _font(FONT_MONO, 21)

    draw.text((pad, 18), title, font=f_title, fill=(244, 241, 234))
    draw.text((pad, 66), subtitle, font=f_sub, fill=(140, 150, 166))

    for idx, frame_num in enumerate(SHEET_FRAMES):
        r, c = divmod(idx, cols)
        x = pad + c * (cell_w + pad)
        y = top_banner + r * (cell_h + hdr_h + pad)

        # Cell header strip
        draw.rectangle([x, y, x + cell_w, y + hdr_h], fill=(22, 26, 32))
        tag = f"#{idx+1:02d}  f{frame_num:03d}  ({frame_num / FPS:.2f}s)"
        draw.text((x + 12, y + 9), tag, font=f_cell, fill=(255, 90, 31) if frame_num in (0, 198, 290) else (220, 224, 230))

        im = Image.open(frames_dir / f"frame_{frame_num:04d}.png").convert("RGB")
        im_resized = im.resize((cell_w, cell_h), Image.Resampling.LANCZOS)
        sheet.paste(im_resized, (x, y + hdr_h))
        draw.rectangle([x, y, x + cell_w, y + hdr_h + cell_h], outline=(42, 48, 58), width=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=93)


def check_bottom_safe(frames_dir: Path) -> tuple[bool, int]:
    """Verify bottom 15% (y >= 1632) is strictly background #0E1013 (14,16,19)."""
    max_diff = 0
    for fidx in SHEET_FRAMES:
        im = Image.open(frames_dir / f"frame_{fidx:04d}.png").convert("RGB")
        crop = im.crop((0, 1632, 1080, 1920))
        extrema = crop.getextrema()
        for ch_idx, expected in enumerate((14, 16, 19)):
            lo, hi = extrema[ch_idx]
            max_diff = max(max_diff, abs(lo - expected), abs(hi - expected))
    return max_diff <= 2, max_diff


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="physics_lab_"))
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, executable_path="/usr/bin/google-chrome", args=["--no-sandbox", "--allow-file-access-from-files"])
            page = browser.new_page(viewport={"width": 1080, "height": 1920}, device_scale_factor=1)
            page.goto(SCENE_HTML.as_uri(), wait_until="load")
            page.evaluate("() => document.fonts.ready")

            for f in range(TOTAL_FRAMES):
                data_url = page.evaluate(
                    f"() => {{ window.renderFrame({f}, {TOTAL_FRAMES}); return document.getElementById('c').toDataURL('image/png'); }}"
                )
                b64 = data_url.split(",", 1)[1]
                (tmp_dir / f"frame_{f:04d}.png").write_bytes(base64.b64decode(b64))
            browser.close()

        safe_ok, safe_diff = check_bottom_safe(tmp_dir)
        print(f"[physics_lab] bottom-15%-clear check: ok={safe_ok}, max_diff={safe_diff}")

        cmd = [
            "ffmpeg", "-y",
            "-framerate", str(FPS),
            "-i", str(tmp_dir / "frame_%04d.png"),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "17",
            "-preset", "medium",
            "-movflags", "+faststart",
            str(OUT_MP4),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

        build_12cut_sheet(
            tmp_dir,
            OUT_SHEET,
            "RANK 1: INK-BLUEPRINT PHYSICS LAB  |  @formcheck.ink",
            "Topic: Knees Past Toes? (Fry et al., 2003)  |  1080x1920 30fps  |  11.0s (330f)",
        )
        print(f"[physics_lab] done in {time.time() - t0:.1f}s -> {OUT_MP4} & {OUT_SHEET}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
