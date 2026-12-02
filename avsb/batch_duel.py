"""batch_duel — 대결 편 일괄 생성 + QC + 검수 시트(스트립·비교 시트).

한 번 돌리면 `duels.json` 의 편들을 렌더하고, 각 편을 `duel_qc.py` 로 검사한 뒤
  · `strip_<id>.png`   : 0.5초 밀집 프레임 스트립(연속 모션 육안 검수)
  · `pipeline_sheet.png`: 편 × 장면 비교 시트 + QC 수치 (납품용 1장)
을 만든다.

사용:
  python3 avsb/batch_duel.py --ids squat_heels,deadlift_back --out output/avsb \
          --copy-prefix downloads/formcheck_avsb
  python3 avsb/batch_duel.py --all --out output/avsb --sheet downloads/formcheck_avsb_pipeline_sheet.png
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import PIL.Image
import PIL.ImageDraw
import PIL.ImageFont
import skia

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import avsb_lib as L                                          # noqa: E402
import duel_qc                                                # noqa: E402
import pose_bank                                              # noqa: E402
import render_duel as R                                       # noqa: E402

FONT_DIR = L.typo.FONT_DIR


def pfont(name, size):
    f = {"display": "ArchivoBlack-Regular.ttf", "black": "Montserrat-Black.ttf",
         "bold": "Montserrat-Bold.ttf", "semi": "Montserrat-SemiBold.ttf",
         "medium": "Montserrat-Medium.ttf"}[name]
    return PIL.ImageFont.truetype(os.path.join(FONT_DIR, f), size)


def extract_strip(mp4, out_png, step=0.5, cols=6, tile_h=300, label=True):
    """0.5초 간격 밀집 프레임 → 격자 스트립(연속 모션 검수)."""
    td = tempfile.mkdtemp(prefix=".strip_", dir=os.path.dirname(os.path.abspath(out_png)) or ".")
    every = max(1, int(round(step * R.FPS)))
    # 프레임 번호로 정확히 고른다(fps 필터는 시작 프레임이 밀려 라벨과 어긋난다)
    subprocess.run([R.FFMPEG, "-y", "-v", "error", "-i", mp4, "-fps_mode", "passthrough",
                    "-vf", rf"select=not(mod(n\,{every}))", "-frames:v", "60",
                    os.path.join(td, "f_%03d.png")], check=True)
    files = sorted(f for f in os.listdir(td) if f.endswith(".png"))
    ims = []
    for i, f in enumerate(files):
        im = PIL.Image.open(os.path.join(td, f)).convert("RGB")
        im = im.resize((int(im.width * tile_h / im.height), tile_h), PIL.Image.LANCZOS)
        if label:
            d = PIL.ImageDraw.Draw(im)
            d.rectangle([0, 0, 96, 30], fill=(0, 0, 0))
            d.text((8, 7), f"{i * step:.1f}s", font=pfont("bold", 17), fill=(255, 150, 60))
        ims.append(im)
    rows = (len(ims) + cols - 1) // cols
    pw = max(i.width for i in ims)
    ph = ims[0].height
    canvas = PIL.Image.new("RGB", (cols * (pw + 6) + 6, rows * (ph + 6) + 6), (16, 16, 18))
    for i, im in enumerate(ims):
        canvas.paste(im, (6 + (i % cols) * (pw + 6), 6 + (i // cols) * (ph + 6)))
    os.makedirs(os.path.dirname(os.path.abspath(out_png)) or ".", exist_ok=True)
    canvas.save(out_png)
    for f in files:
        os.remove(os.path.join(td, f))
    os.rmdir(td)
    return out_png


def _paste(canvas, path, x, y, w, h=None, r=10, border=None):
    im = PIL.Image.open(path).convert("RGB")
    if h is None:
        h = int(im.height * w / im.width)
    im = im.resize((int(w), int(h)), PIL.Image.LANCZOS).convert("RGBA")
    mask = PIL.Image.new("L", im.size, 0)
    PIL.ImageDraw.Draw(mask).rounded_rectangle([0, 0, im.width - 1, im.height - 1], r, fill=255)
    canvas.paste(im, (int(x), int(y)), mask)
    if border:
        PIL.ImageDraw.Draw(canvas).rounded_rectangle(
            [x, y, x + w - 1, y + h - 1], r, outline=border, width=3)


def build_sheet(rows, out_png, qc_results, *, width=1620, bank=None):
    """편 × 장면(question/pick/reveal) 비교 시트 + QC 수치."""
    keys = ["question", "pick", "reveal"]
    pad, gap = 36, 14
    col_w = (width - pad * 2 - gap * 2) / 3
    tile_h = int(col_w * 1920 / 1080)
    head_h = 300
    foot_h = 250 + 34 * len(qc_results)
    bank_h = 0 if not bank else 120 + ((len(bank) + 6) // 7) * 300
    height = head_h + len(rows) * (tile_h + 92) + foot_h + bank_h + pad
    canvas = PIL.Image.new("RGB", (width, height), (11, 11, 12))
    d = PIL.ImageDraw.Draw(canvas)

    d.text((pad, 52), "FITNESS A vs B  ·  POSE BANK DUEL", font=pfont("display", 46),
           fill=(245, 245, 246))
    d.text((pad, 116), "CC0 3D anatomy mannequin bank (Grab3D Human Muscles, grey clay) - same body, same camera, only the defect joint changes",
           font=pfont("semi", 22), fill=(168, 172, 180))
    d.text((pad, 156), f"pose bank {R.P3.pose_count() or pose_bank.pose_count()} poses · {len(rows)} duels · "
                       f"{R.W}x{R.H} 30fps 11.5s h264+AAC · -14 LUFS · safe-area leak 0",
           font=pfont("semi", 22), fill=(255, 168, 96))
    d.text((width - pad - 300, 60), "@formcheck.ink", font=pfont("semi", 24),
           fill=(168, 172, 180))

    for r, (duel, stills, strip_path) in enumerate(rows):
        y0 = head_h + r * (tile_h + 92)
        d.text((pad, y0 - 4), f"{duel['index']:02d}  {duel['kicker']}", font=pfont("black", 24),
               fill=(245, 245, 246))
        d.text((pad + 620, y0 - 4), f"ANSWER {duel['answer']}  ·  {duel['reason']}",
               font=pfont("semi", 21), fill=(54, 208, 124))
        for i, k in enumerate(keys):
            x = pad + i * (col_w + gap)
            _paste(canvas, stills[k], x, y0 + 34, col_w, tile_h, r=12, border=(44, 46, 51))
            d.text((x + 10, y0 + 34 + tile_h - 30), f"{k.upper()} · {R.SCENES[i]['t0']}–"
                                                    f"{R.SCENES[i]['t1']}s",
                   font=pfont("semi", 17), fill=(255, 168, 96))

    # 스트립
    y_strip = head_h + len(rows) * (tile_h + 92)
    d.text((pad, y_strip), "EP01 · 0.5s DENSE STRIP (motion inspection)", font=pfont("black", 24),
           fill=(245, 245, 246))
    if rows and rows[0][2] and os.path.exists(rows[0][2]):
        sw = width - pad * 2
        im = PIL.Image.open(rows[0][2]).convert("RGB")
        sh = int(im.height * sw / im.width)
        im = im.resize((sw, sh), PIL.Image.LANCZOS)
        canvas.paste(im, (pad, y_strip + 34))
        y_foot = y_strip + 34 + sh + 40
    else:
        y_foot = y_strip + 70

    y_bank = y_foot + 40 + 34 * len(qc_results) + 40
    if bank:
        d.text((pad, y_bank), f"POSE BANK · {len(bank)} DUELS (question frames)", font=pfont("black", 24),
               fill=(245, 245, 246))
        bw = (width - pad * 2 - 6 * 8) / 7
        for i, (label, path) in enumerate(bank):
            bx = pad + (i % 7) * (bw + 8)
            by = y_bank + 40 + (i // 7) * 300
            _paste(canvas, path, bx, by, bw, int(bw * 1920 / 1080), r=8, border=(44, 46, 51))
            d.text((bx + 8, by + int(bw * 1920 / 1080) - 24), label, font=pfont("semi", 16),
                   fill=(255, 168, 96))

    d.text((pad, y_foot), "QC GATES (duel_qc.py)", font=pfont("black", 24), fill=(245, 245, 246))
    y = y_foot + 40
    for q in qc_results:
        flag = "PASS" if q["ok"] else "FAIL"
        col = (54, 208, 124) if q["ok"] else (240, 62, 58)
        l, m = q["loudness"], q["motion"]
        s = q["spec"]
        d.text((pad, y), f"[{flag}] {q['id']}", font=pfont("black", 21), fill=col)
        d.text((pad + 260, y), f"{s['width']}×{s['height']} · {s['fps']}fps · {s['duration']:.2f}s · "
                               f"{l['integrated_lufs']} LUFS · tp {l['true_peak_dbtp']} dBTP · "
                               f"moved {m['moving_ratio']:.0%} · freeze {m['max_still_run_s']}s · "
                               f"leak {sum(q['safe_leak_px'].values())}px",
               font=pfont("semi", 19), fill=(198, 202, 210))
        y += 34
        for f in q["fails"][:3]:
            d.text((pad + 30, y), "— " + f, font=pfont("medium", 17), fill=(240, 120, 116))
            y += 26
    os.makedirs(os.path.dirname(os.path.abspath(out_png)) or ".", exist_ok=True)
    canvas.save(out_png)
    return out_png


def build_bank_sheet(bank, out_png, qc_results, *, width=1620, cols=7):
    """포즈 뱅크 전체(편별 question 프레임) 한 장 — 어떤 대결이 준비돼 있는지 한눈에."""
    pad, gap = 36, 12
    tw = (width - pad * 2 - gap * (cols - 1)) / cols
    th = int(tw * 1920 / 1080)
    rows = (len(bank) + cols - 1) // cols
    height = 230 + rows * (th + 56) + 80
    canvas = PIL.Image.new("RGB", (width, height), (11, 11, 12))
    d = PIL.ImageDraw.Draw(canvas)
    passed = sum(1 for q in qc_results if q["ok"])
    d.text((pad, 52), "POSE BANK · A vs B DUELS", font=pfont("display", 44),
           fill=(245, 245, 246))
    d.text((pad, 116), f"{len(bank)} duels · CC0 3D anatomy mannequin bank · {R.P3.pose_count()} poses · "
                       f"11.5s 30fps · QC {passed}/{len(qc_results)} PASS", font=pfont("semi", 24),
           fill=(255, 168, 96))
    d.text((width - pad - 260, 60), "@formcheck.ink", font=pfont("semi", 24),
           fill=(168, 172, 180))
    for i, (label, path) in enumerate(bank):
        x = pad + (i % cols) * (tw + gap)
        y = 200 + (i // cols) * (th + 56)
        _paste(canvas, path, x, y, tw, th, r=10, border=(44, 46, 51))
        d.text((x + 4, y + th + 10), label, font=pfont("black", 19), fill=(245, 245, 246))
    os.makedirs(os.path.dirname(os.path.abspath(out_png)) or ".", exist_ok=True)
    canvas.save(out_png)
    return out_png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", default=os.path.join(HERE, "duels.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "output", "avsb"))
    ap.add_argument("--ids", default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--handle", default="")
    ap.add_argument("--strip", default="", help="스트립 접두 경로 ({id} 치환)")
    ap.add_argument("--strip-step", type=float, default=0.5)
    ap.add_argument("--sheet", default="", help="비교 시트 PNG 경로")
    ap.add_argument("--bank-sheet", default="", help="포즈 뱅크 전체 시트 PNG 경로")
    ap.add_argument("--copy-prefix", default="", help="ep01/ep02 MP4 를 이 접두로 복사")
    ap.add_argument("--json", default="", help="QC 보고 JSON 경로")
    ap.add_argument("--no-qc", action="store_true")
    ap.add_argument("--qc-results", default="", help="이미 돌린 qc.json 을 재사용(재검사 생략)")
    ap.add_argument("--sheet-only", action="store_true",
                    help="렌더 없이 이미 있는 layout/still 로 시트만 다시 만든다")
    a = ap.parse_args()

    data = R.load_duels(a.queue)
    duels = data["duels"]
    want = [s for s in a.ids.split(",") if s]
    if want:
        duels = [d for d in duels if d["id"] in want]
    elif not a.all:
        duels = duels[:2]
    if a.limit:
        duels = duels[:a.limit]
    os.makedirs(a.out, exist_ok=True)
    bank_n = R.P3.pose_count() or pose_bank.pose_count()

    if a.sheet_only:
        prev = {}
        if a.qc_results and os.path.exists(a.qc_results):
            prev = {r["id"]: r for r in json.load(open(a.qc_results))["results"]}
        rows, results = [], []
        for d in duels:
            lp = os.path.join(a.out, f"avsb_{d['id']}.duel.layout.json")
            if not os.path.exists(lp):
                continue
            lay = json.load(open(lp, encoding="utf-8"))
            q = prev.get(d["id"]) or duel_qc.check(lp, queue=duels)
            results.append(q)
            strip = ""
            if a.strip:
                sp = a.strip.replace("{id}", d["id"]) if "{id}" in a.strip else a.strip
                if os.path.exists(sp):
                    strip = sp
            rows.append((d, lay["stills"], strip))
            print(("PASS " if q["ok"] else "FAIL ") + d["id"])
        bank = [(d["id"], lay["stills"]["question"]) for d, lay, _ in
                [(r[0], {"stills": r[1]}, None) for r in rows]] if False else None
        bank = [(d["id"], lay_stills["question"]) for d, lay_stills, _ in rows]
        if a.sheet:
            print("SHEET", build_sheet(rows, a.sheet, results, bank=None))
        if a.bank_sheet:
            print("BANK", build_bank_sheet(bank, a.bank_sheet, results))
        sys.exit(0 if all(q["ok"] for q in results) else 1)

    rows, results = [], []
    for i, d in enumerate(duels):
        out = os.path.join(a.out, f"avsb_{d['id']}.mp4")
        layout = R.render_duel(d, out, handle=a.handle or data["handle"], bank_n=bank_n)
        print(f"OK {d['id']:16s} -> {out}")
        if not a.no_qc:
            q = duel_qc.check(os.path.splitext(out)[0] + ".duel.layout.json", queue=duels)
            results.append(q)
            print(f"   {'PASS' if q['ok'] else 'FAIL'}  {q['id']}"
                  + ("" if q["ok"] else f"  {q['fails'][:3]}"))
        strip = ""
        if a.strip:
            sp = a.strip.replace("{id}", d["id"]) if "{id}" in a.strip else a.strip
            strip = extract_strip(out, sp, step=a.strip_step)
            print("   STRIP", strip)
        rows.append((d, layout["stills"], strip))
        if a.copy_prefix:
            ep = f"{a.copy_prefix}_ep{i + 1:02d}.mp4"
            os.makedirs(os.path.dirname(os.path.abspath(ep)) or ".", exist_ok=True)
            with open(out, "rb") as fi, open(ep, "wb") as fo:
                fo.write(fi.read())
            print("   COPY ", ep)

    if a.sheet:
        bank = [(r[0]["id"], r[1]["question"]) for r in rows]
        print("SHEET", build_sheet(rows, a.sheet, results, bank=bank))
    if a.json:
        json.dump(dict(total=len(results), passed=sum(1 for q in results if q["ok"]),
                       results=results), open(a.json, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print("QC", a.json)
    bad = [q for q in results if not q["ok"]]
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
