"""tierlist_gen — 등급표(티어 리스트) 템플릿 양산기 (0토큰).

주제 JSON 1개 = 1080×1920 PNG 1장. `tierlist.py`의 고정 템플릿(레퍼런스
@trainerwinny 문법)을 데이터 구동으로 바꾸고, 글자 크기 자동 축소·줄바꿈·
말줄임을 적용한 뒤 **실제 래스터 글리프의 잉크 박스**를 측정해 layout JSON에
남긴다. `tierlist_qc.py`가 그 JSON + PNG로 넘침/겹침을 검사한다.

사용:
  python3 tierlist_gen.py --queue topics.json --out out/            # 전체 큐
  python3 tierlist_gen.py --queue topics.json --ids sleep,sitting    # 일부만
  python3 tierlist_gen.py --queue topics.json --ids sleep --mp4      # mp4(줌+사운드)
  python3 tierlist_gen.py --sheet out/sheet.png --ids a,b,c          # 3주제 시트
  python3 tierlist_gen.py --all-sheet out/all.png --cols 5           # 큐 전체 시트
  python3 tierlist_gen.py --handle @other.account                    # 하단 핸들 일괄 변경
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np
import PIL.Image
import PIL.ImageDraw
import PIL.ImageFont
import skia

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import typo as T

W, H = 1080, 1920

TIER_ORDER = ["S", "A", "B", "C", "F"]
TIER_STYLE = {
    "S": ((255, 106, 26), (24, 16, 10)),
    "A": ((236, 148, 60), (24, 18, 10)),
    "B": ((176, 182, 194), (16, 17, 20)),
    "C": ((120, 126, 138), (13, 14, 17)),
    "F": ((196, 72, 62), (26, 13, 12)),
}

ROW_TOP, ROW_H, ROW_GAP = 556, 196, 14
TILE_W, GAP = 132, 18
SAFE = 48                      # 안전 여백
DEFAULT_HANDLE = "@formcheck.ink"   # 브랜드 기본 핸들 (--handle / topics.json handle 로 변경)
from toolpaths import find_tool
FFMPEG = find_tool("ffmpeg")


# ---------------------------------------------------------------- helpers
def bg(canvas):
    p = skia.Paint()
    p.setShader(skia.GradientShader.MakeRadial(
        (W * 0.5, H * 0.28), W * 1.25,
        [skia.Color(40, 42, 48), skia.Color(20, 21, 25), skia.Color(9, 10, 12)],
        [0.0, 0.45, 1.0]))
    canvas.drawPaint(p)


def glass(canvas, rect, r=26, fill=(255, 255, 255, 12), stroke=(255, 255, 255, 26)):
    p = skia.Paint(AntiAlias=True, Color=skia.Color(*fill))
    canvas.drawRoundRect(rect, r, r, p)
    p2 = skia.Paint(AntiAlias=True, Color=skia.Color(*stroke), Style=skia.Paint.kStroke_Style,
                    StrokeWidth=2)
    canvas.drawRoundRect(rect, r, r, p2)


def ink_box(text, name, size, tracking=0.0):
    """실제로 래스터화한 글리프의 잉크 박스 (베이스라인 기준 상대 좌표)."""
    pad = 24
    adv = T.measure(name, size, text, tracking)
    w = max(8, int(adv) + pad * 2 + 16)
    h = max(8, int(size * 2.4) + pad * 2)
    surf = skia.Surface(w, h)
    c = surf.getCanvas()
    c.clear(skia.Color(0, 0, 0, 0))
    p = skia.Paint(AntiAlias=True, Color=skia.Color(255, 255, 255, 255))
    base = pad + size * 1.35
    T._draw_str(c, text, pad, base, T.font(name, size), p, tracking)
    arr = np.asarray(surf.makeImageSnapshot().toarray())
    alpha = arr[:, :, 3]
    ys, xs = np.nonzero(alpha > 10)
    if len(xs) == 0:
        return (0.0, -size, 0.0, 0.0)
    return (float(xs.min() - pad), float(ys.min() - base),
            float(xs.max() + 1 - pad), float(ys.max() + 1 - base))


def fit_size(text, name, maxw, size_from, size_min, tracking=0.0):
    s = size_from
    while s > size_min and T.measure(name, s, text, tracking) > maxw:
        s -= 1
    return s


def wrap(text, name, size, maxw, max_lines=2):
    words, lines, cur = text.split(), [], ""
    for wd in words:
        test = (cur + " " + wd).strip()
        if T.measure(name, size, test) > maxw and cur:
            lines.append(cur)
            cur = wd
        else:
            cur = test
    if cur:
        lines.append(cur)
    truncated = len(lines) > max_lines
    lines = lines[:max_lines]
    if truncated:
        last = lines[-1]
        while last and T.measure(name, size, last + "…") > maxw:
            last = last[:-1]
        lines[-1] = last.rstrip() + "…"
    return lines, truncated


class Card:
    """한 장 그리기 + 텍스트 런 기록."""

    def __init__(self):
        self.surf = skia.Surface(W, H)
        self.c = self.surf.getCanvas()
        self.runs = []

    def text(self, txt, x, y, *, name="bold", size=48, color=T.WHITE, alpha=255,
             tracking=0.0, align="left", container=None, role="text", glow=None, shadow=None,
             group=None, truncated=False):
        T.draw_text(self.c, txt, x, y, name=name, size=size, color=color, alpha=alpha,
                    tracking=tracking, align=align, glow=glow, shadow=shadow)
        w = T.measure(name, size, txt, tracking)
        ax = x - (w / 2 if align == "center" else w if align == "right" else 0)
        dx0, dy0, dx1, dy1 = ink_box(txt, name, size, tracking)
        rect = [ax + dx0, y + dy0, ax + dx1, y + dy1]
        run = dict(text=txt, role=role, font=name, size=float(size),
                   rect=[round(v, 2) for v in rect],
                   container=[round(v, 2) for v in (container or rect)])
        if group:
            run["group"] = group
        if truncated:
            run["truncated"] = True
        self.runs.append(run)
        return rect


def validate(topic):
    errs = []
    for k in ("id", "kicker", "title_main", "title_accent", "subtitle", "items",
              "s_why", "f_why"):
        if not topic.get(k):
            errs.append(f"missing field: {k}")
    items = topic.get("items", {})
    n = sum(len(v) for v in items.values())
    if n != 7:
        errs.append(f"item count must be 7, got {n}")
    for g in TIER_ORDER:
        if g not in items or not items[g]:
            errs.append(f"tier {g} empty")
    for g, lst in items.items():
        if g not in TIER_ORDER:
            errs.append(f"unknown tier {g}")
        if len(lst) > 2:
            errs.append(f"tier {g} has more than 2 items")
    return errs


def render_card(topic, out_png):
    k = Card()
    c = k.c
    bg(c)

    # header
    kick_rect = [SAFE + 24, 122, W - SAFE, 190]
    ks = fit_size(topic["kicker"], "black", W - 2 * (SAFE + 24), 27, 18, 3.4)
    k.text(topic["kicker"], 72, 168, name="black", size=ks, color=T.DIM, tracking=3.4,
           container=kick_rect, role="kicker")

    tm = topic["title_main"]
    ta = topic["title_accent"]
    tsize = 112
    for txt, y, col, gl in ((tm, 306, T.WHITE, None), (ta, 412, (255, 106, 26), ((255, 80, 20), 45, 26))):
        s2 = fit_size(txt, "display", W - 2 * 72, tsize, 62, -3.0)
        k.text(txt, 68, y, name="display", size=s2, color=col, tracking=-3.0,
               shadow=(12, 130), glow=gl, container=[60, y - s2, W - 60, y + 20], role="title")

    sub_rect = [72, 430, W - 72, 486]
    ss = fit_size(topic["subtitle"], "semi", W - 144, 30, 20, 1.4)
    k.text(topic["subtitle"], 72, 470, name="semi", size=ss, color=T.DIM, tracking=1.4,
           container=sub_rect, role="subtitle")

    c.drawLine(72, 520, W - 72, 520,
               skia.Paint(AntiAlias=True, Color=skia.Color(255, 255, 255, 26), StrokeWidth=2))

    # rows
    y = ROW_TOP
    for grade in TIER_ORDER:
        col, dark = TIER_STYLE[grade]
        items = topic["items"][grade]
        n = len(items)
        tile = skia.Rect.MakeXYWH(72, y, TILE_W, ROW_H)
        T.draw_round_rect(c, tile, 22, fill=col)
        T.draw_text(c, grade, 72 + TILE_W / 2, y + ROW_H / 2 + 44, name="display",
                    size=104, color=dark, align="center", tracking=-2)

        left = 72 + TILE_W + GAP
        avail = W - 72 - left
        cw = (avail - GAP * (n - 1)) / n
        for i, it in enumerate(items):
            x = left + i * (cw + GAP)
            card = [x, y, x + cw, y + ROW_H]
            glass(c, skia.Rect.MakeXYWH(x, y, cw, ROW_H), 22)
            T.draw_round_rect(c, skia.Rect.MakeXYWH(x, y + 22, 5, ROW_H - 44), 3,
                              fill=col, alpha=230)
            pad = 28 if n > 1 else 32
            maxw = cw - pad - 22
            name = it["name"]
            base_size = 40 if n > 1 else 46
            size = fit_size(name, "display", maxw, base_size, 24, -0.6)
            if T.measure("display", size, name, -0.6) > maxw:
                size = 26
                name_lines, _ = wrap(name, "display", size, maxw, 2)
            else:
                name_lines = [name]

            note_size = 26
            note_lines, trunc = wrap(it["note"], "medium", note_size, maxw, 2)
            if trunc:
                note_size = 23
                note_lines, trunc = wrap(it["note"], "medium", note_size, maxw, 2)

            group = f"{grade}{i + 1}"
            n_lines = len(name_lines)
            line_h = size * 0.98
            block_top = y + 46 if n_lines > 1 else y + 62
            for li, ln in enumerate(name_lines):
                k.text(ln, x + pad, block_top + li * line_h, name="display", size=size,
                       color=T.WHITE, tracking=-0.6, container=card, role="item_name",
                       group=group)
            ny = block_top + (n_lines - 1) * line_h + 42
            for li, ln in enumerate(note_lines):
                k.text(ln, x + pad, ny + li * 34, name="medium", size=note_size, color=T.DIM,
                       container=card, role="item_note", group=group, truncated=trunc and li == len(note_lines) - 1)
        y += ROW_H + ROW_GAP

    # CTA + handle
    T.draw_pill(c, W / 2, H - 118, topic.get("cta", "SAVE THIS"), size=38, name="display",
                pad=48, h=80)
    cta_w = T.measure("display", 38, topic.get("cta", "SAVE THIS"), 1.0) + 96
    k.text(topic.get("cta", "SAVE THIS"), W / 2, H - 118 + 38 * 0.36, name="display", size=38,
           color=(12, 12, 14), tracking=1.0, align="center",
           container=[W / 2 - cta_w / 2, H - 158, W / 2 + cta_w / 2, H - 78], role="cta")
    k.text(topic.get("handle") or DEFAULT_HANDLE, W / 2, H - 38, name="bold", size=26, color=T.DIM,
           tracking=2.0, align="center", container=[SAFE, H - 60, W - SAFE, H - 14], role="handle")

    # vignette + noise (template look)
    p = skia.Paint()
    p.setShader(skia.GradientShader.MakeRadial(
        (W * 0.5, H * 0.45), W * 1.05,
        [skia.Color(0, 0, 0, 0), skia.Color(0, 0, 0, 60), skia.Color(0, 0, 0, 200)],
        [0.0, 0.6, 1.0]))
    c.drawRect(skia.Rect.MakeXYWH(0, 0, W, H), p)

    img = k.surf.makeImageSnapshot()
    arr = np.asarray(img.toarray())
    rng = np.random.default_rng(11)
    noise = rng.normal(0, 4.0, arr.shape[:2])[:, :, None]
    rgb = np.clip(arr[:, :, :3].astype(np.float32) + noise, 0, 255).astype(np.uint8)
    rgba = np.dstack([rgb[:, :, ::-1], np.full(arr.shape[:2] + (1,), 255, np.uint8)])
    s2 = skia.Surface(W, H)
    s2.getCanvas().drawImage(skia.Image.fromarray(np.ascontiguousarray(rgba)), 0, 0)
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    s2.makeImageSnapshot().save(out_png, skia.kPNG)

    layout = dict(id=topic["id"], out=out_png, w=W, h=H, safe=SAFE,
                  items=sum(len(v) for v in topic["items"].values()),
                  runs=k.runs)
    with open(os.path.splitext(out_png)[0] + ".layout.json", "w", encoding="utf-8") as f:
        json.dump(layout, f, ensure_ascii=False, indent=1)
    return layout


# ---------------------------------------------------------------- mp4 (줌 + 사운드)
def make_bed(path, dur, ticks):
    sr = 48000
    n = int(dur * sr)
    t = np.arange(n) / sr
    bed = np.sin(2 * np.pi * 55 * t) * 0.05 * np.exp(-((t * 0.9) % 1.0) * 6)
    rng = np.random.default_rng(5)
    air = np.convolve(rng.normal(0, 1, n), np.ones(240) / 240, mode="same") * 0.03
    bed = bed + air
    for tk in ticks:
        i = int(tk * sr)
        if i >= n:
            continue
        m = min(int(0.06 * sr), n - i)
        tt = np.arange(m) / sr
        bed[i:i + m] += (np.sin(2 * np.pi * 1200 * tt) * np.exp(-tt / 0.01)) * 0.12
    fade = int(0.08 * sr)
    bed[:fade] *= np.linspace(0, 1, fade)
    bed[-fade:] *= np.linspace(1, 0, fade)
    st = np.stack([bed, bed * 0.97], -1)
    st = st / max(np.abs(st).max(), 1e-9) * 0.22
    import wave
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((st * 32767).astype(np.int16).tobytes())
    return path


def render_mp4(png, out_mp4, dur=4.5, fps=30):
    wav = os.path.splitext(out_mp4)[0] + ".wav"
    make_bed(wav, dur, ticks=[0.35 + 0.62 * i for i in range(5)])
    frames = int(dur * fps)
    vf = (f"scale={W * 2}:{H * 2},zoompan=z='1+0.045*on/{frames}':x='iw/2-(iw/zoom/2)':"
          f"y='ih/2-(ih/zoom/2)':d=1:s={W}x{H}:fps={fps},format=yuv420p")
    cmd = [FFMPEG, "-y", "-v", "error", "-loop", "1", "-i", png, "-i", wav,
           "-vf", vf, "-t", f"{dur}", "-c:v", "libx264", "-preset", "medium", "-crf", "19",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-shortest", out_mp4]
    subprocess.run(cmd, check=True)
    return out_mp4


# ---------------------------------------------------------------- batch + sheet
def sheet(paths, out_png, labels=None, cols=3, panel_h=900):
    ims = []
    for i, p in enumerate(paths):
        im = PIL.Image.open(p).convert("RGB")
        im = im.resize((int(im.width * panel_h / im.height), panel_h), PIL.Image.LANCZOS)
        d = PIL.ImageDraw.Draw(im)
        lab = (labels[i] if labels else os.path.basename(p))
        d.rectangle([0, 0, im.width, 54], fill=(0, 0, 0))
        d.text((14, 12), lab, font=PIL.ImageFont.truetype(
            os.path.join(__import__("matplotlib").get_data_path(), "fonts/ttf/DejaVuSans-Bold.ttf"), 26),
            fill=(255, 150, 60))
        ims.append(im)
    pw = max(i.width for i in ims)
    rows = (len(ims) + cols - 1) // cols
    canvas = PIL.Image.new("RGB", (cols * (pw + 12) + 12, rows * (panel_h + 12) + 12), (10, 10, 12))
    for i, im in enumerate(ims):
        canvas.paste(im, (12 + (i % cols) * (pw + 12), 12 + (i // cols) * (panel_h + 12)))
    canvas.save(out_png)
    return out_png


def sheet_all(paths, out_png, labels=None, cols=5, panel_w=384, gap=10, label_h=34):
    """큐 전체 검수용 시트: 카드 수만큼 격자, 라벨 바 + 고정 패널 폭."""
    ims = []
    for i, p in enumerate(paths):
        im = PIL.Image.open(p).convert("RGB")
        im = im.resize((panel_w, int(im.height * panel_w / im.width)), PIL.Image.LANCZOS)
        lab = labels[i] if labels else os.path.basename(p)
        tile = PIL.Image.new("RGB", (im.width, im.height + label_h), (8, 8, 10))
        tile.paste(im, (0, label_h))
        d = PIL.ImageDraw.Draw(tile)
        lp = os.path.join(__import__("matplotlib").get_data_path(), "fonts/ttf/DejaVuSans-Bold.ttf")
        fs = 20
        while fs > 11 and PIL.ImageFont.truetype(lp, fs).getlength(lab) > tile.width - 16:
            fs -= 1
        d.text((8, 8 + (20 - fs) // 2), lab, font=PIL.ImageFont.truetype(lp, fs), fill=(255, 150, 60))
        d.line([0, label_h - 1, tile.width, label_h - 1], fill=(60, 60, 66))
        ims.append(tile)
    rows = (len(ims) + cols - 1) // cols
    pw = max(i.width for i in ims)
    ph = max(i.height for i in ims)
    canvas = PIL.Image.new("RGB", (cols * pw + (cols + 1) * gap, rows * ph + (rows + 1) * gap), (16, 16, 18))
    for i, im in enumerate(ims):
        canvas.paste(im, (gap + (i % cols) * (pw + gap), gap + (i // cols) * (ph + gap)))
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    canvas.save(out_png)
    return out_png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "topics.json"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output", "tierlist"))
    ap.add_argument("--ids", default="")
    ap.add_argument("--mp4", action="store_true")
    ap.add_argument("--sheet", default="")
    ap.add_argument("--all-sheet", default="", help="큐 전체 시트 경로 (격자)")
    ap.add_argument("--cols", type=int, default=5)
    ap.add_argument("--handle", default="", help="하단 핸들 일괄 변경 (기본 " + DEFAULT_HANDLE + ")")
    a = ap.parse_args()

    queue = json.load(open(a.queue, encoding="utf-8"))
    topics = queue["topics"] if isinstance(queue, dict) else queue
    queue_handle = queue.get("handle") if isinstance(queue, dict) else None
    for tp in topics:
        tp["handle"] = a.handle or tp.get("handle") or queue_handle or DEFAULT_HANDLE
    want = [s for s in a.ids.split(",") if s]
    if want:
        topics = [t for t in topics if t["id"] in want]
    os.makedirs(a.out, exist_ok=True)

    done = []
    done_topics = []
    for tp in topics:
        errs = validate(tp)
        if errs:
            print(f"SKIP {tp.get('id')}: {errs}")
            continue
        png = os.path.join(a.out, f"tierlist_{tp['id']}.png")
        lay = render_card(tp, png)
        done.append(png)
        done_topics.append(tp)
        print(f"OK {tp['id']:22s} runs={len(lay['runs']):3d} -> {png}")
        if a.mp4:
            print("   mp4", render_mp4(png, os.path.splitext(png)[0] + ".mp4"))

    if a.sheet:
        labels = [os.path.basename(p) for p in done]
        print("SHEET", sheet(done, a.sheet, labels))
    if a.all_sheet:
        labels = [f"{i + 1:02d} · {tp['subtitle']}" for i, tp in enumerate(done_topics)]
        print("ALL-SHEET", sheet_all(done, a.all_sheet, labels, cols=a.cols))
    print(f"DONE {len(done)} cards")


if __name__ == "__main__":
    main()
