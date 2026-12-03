"""tierlist_reel — 티어리스트 주제 JSON → 9:16 인스타 릴스 MP4 (0토큰·오프라인).

정지 카드(tierlist_gen.py)의 타이포 문법을 그대로 쓰되, 릴스용으로 시간축을 얹는다.
2026-11-28 v2: 6초 등급표만으로는 "이유를 말하지 않는 계정"이 되므로, **S·F 해설 컷**을
붙여 12~15초로 늘렸다. 120 BPM(0.5초) 비트 그리드 위에서 장면이 정확히 바뀐다.

  0.0 ~ 5.5 s  A. 등급표        훅 타이틀 슬램 → S~A~B~C~F 0.5초 간격 팝인 → "WHY IT WINS"
  5.5 ~ 8.5 s  B. S 해설 컷     S티어 1위 이름 + 왜 1위인지 한 줄 + 그 아이템의 카드 노트
  8.5 ~ 11.5 s C. F 해설 컷     F티어 최악 이름 + 왜 최악인지 한 줄
  11.5 ~ 13.5 s D. CTA          SAVE THIS + FOLLOW + @formcheck.ink

  · 드라이 사운드 : 킥·햇·클랩·틱·임팩트·라이저만, 리버브 없음, -14 LUFS
  · 루프감        : 길이 13.5초 = 120 BPM 27박, 시작·끝 모두 킥 위에서 잘린다
  · 진행 바       : 0→13.5초 동안 자라는 하단 라인(정지 구간 제거 + 잔존율)

좌표는 **릴스 UI 세이프** 기준으로 잡는다(정지 카드와 다르다):
  · 9:16 UI 세이프 : x 64~940(우측 액션 아이콘), y 250~1648(상단 헤더/하단 캡션)
  · 3:4 피드 커버  : 1080x1440 중앙 크롭 → y 240~1680
두 사각형을 모든 텍스트·컨테이너가 지키는지 tierlist_reel_qc.py가 검사한다.

사용:
  python3 tierlist_reel.py --ids neck_posture,sleep_recovery,pre_workout --out out/reel
  python3 tierlist_reel.py --ids neck_posture --out out/reel --strip strip.png
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import wave

import numpy as np
import scipy.signal as sps
import PIL.Image
import PIL.ImageDraw
import PIL.ImageFont
import skia

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import typo as T                                    # noqa: E402
from tierlist_gen import (W, H, TIER_ORDER, TIER_STYLE, fit_size, wrap,  # noqa: E402
                          ink_box, DEFAULT_HANDLE, FFMPEG)

# ---------------------------------------------------------------- geometry
LEFT, RIGHT = 72, 936                 # 릴스 우측 아이콘 열(940) 안쪽
CENTER = (LEFT + RIGHT) / 2.0
KICK_Y, TITLE_Y, ACC_Y, SUB_Y, DIV_Y = 292, 408, 516, 574, 610
ROW_TOP, ROW_H, ROW_GAP = 640, 160, 12
TILE_W, GAP = 118, 14
HINT_CY = 1560

# 해설 컷
CUT_META_Y, CUT_TAG_Y = 560, 664
CUT_TILE = (72, 712, 242, 882)
CUT_NAME_X, CUT_NAME_R = 268, 936
CUT_DIV_Y, CUT_WHY_Y, CUT_WHY_LH = 942, 1010, 58
CUT_NOTE_PILL = (66, 1196, 944, 1288)

# CTA
CTA_TAG_Y, CTA_CY, FOLLOW_Y, HANDLE_Y = 725, 865, 1025, 1105

# 시리즈 푸터: S~F 5칸 미니 타일 (해설 컷·CTA 장면에서 지금 등급을 표시)
STRIP_Y, STRIP_W, STRIP_GAP = 1360, 62, 10
PROGRESS_Y = 1622

SAFE_UI = (64, 250, 940, 1648)        # 9:16 릴스 UI
SAFE_34 = (0, 240, W, 1680)           # 3:4 피드 커버 크롭

DUR, FPS = 13.5, 30
BPM = 120
BEAT = 60.0 / BPM

# 장면 경계는 모두 0.5초 비트 그리드 위 (27박 = 13.5초)
SCENE_LIST = dict(key="list", t0=0.0, t1=5.5)
SCENE_S = dict(key="s", t0=5.5, t1=8.5)
SCENE_F = dict(key="f", t0=8.5, t1=11.5)
SCENE_CTA = dict(key="cta", t0=11.5, t1=13.5)
SCENES = [SCENE_LIST, SCENE_S, SCENE_F, SCENE_CTA]

ROW_T0, ROW_STEP, ROW_DUR = 0.95, 0.50, 0.46
HEAD = {
    "kicker":       dict(t0=-0.12, dur=0.34, dy=14, wipe=False),
    "title_main":   dict(t0=-0.08, dur=0.46, dy=-26, wipe=True),
    "title_accent": dict(t0=0.04, dur=0.46, dy=-18, wipe=True),
    "subtitle":     dict(t0=0.26, dur=0.30, dy=12, wipe=False),
}
HINT_T0 = 3.80

CUT_IN, CUT_OUT = 0.26, 0.16          # 장면 페이드/슬라이드 길이
CUT_STAGGER = dict(cut_meta=0.00, cut_tag=0.06, cut_name=0.10, cut_why=0.20, cut_note=0.30)
CTA_STAGGER = dict(cta_tag=0.00, cta=0.06, follow=0.20, handle=0.30)


def clamp01(v):
    return 0.0 if v < 0 else 1.0 if v > 1 else v


def ease_out(p):
    return 1.0 - (1.0 - p) ** 3


def ease_out_back(p, s=1.5):
    p -= 1.0
    return 1.0 + p * p * ((s + 1) * p + s)


def smooth(p):
    p = clamp01(p)
    return p * p * (3 - 2 * p)


def fit_wrap(text, font, maxw, max_lines, size_from, size_min, tracking=0.0):
    """잘리지 않는 선에서 가장 큰 크기로 줄바꿈한다(QC가 truncated 0을 요구)."""
    size = size_min
    for s in range(int(size_from), int(size_min) - 1, -1):
        lines, trunc = wrap(text, font, s, maxw, max_lines)
        if not trunc and all(T.measure(font, s, ln, tracking) <= maxw + 0.5 for ln in lines):
            return s, lines
    return size, wrap(text, font, size, maxw, max_lines)[0]


# ---------------------------------------------------------------- plan
def build_plan(topic):
    """정착 상태의 모든 요소 좌표 + 애니메이션 메타. 그리기와 QC가 같은 값을 쓴다.

    각 요소는 `scene`(list/s/f/cta)과 `vis`[t0,t1]을 갖는다. QC는 시간이 겹치는
    요소끼리만 겹침을 따진다(장면이 다르면 동시에 화면에 없다).
    """
    texts, rows = [], []
    scen = {s["key"]: s for s in SCENES}

    def add(key, text, x, y, font, size, tracking, align, color, container, group, role,
            anim=None, scene="list"):
        w = T.measure(font, size, text, tracking)
        ax = x - (w / 2 if align == "center" else w if align == "right" else 0)
        dx0, dy0, dx1, dy1 = ink_box(text, font, size, tracking)
        el = dict(key=key, text=text, x=round(x, 2), y=round(y, 2), font=font, size=float(size),
                  tracking=tracking, align=align, color=list(color), group=group, role=role,
                  scene=scene, vis=[scen[scene]["t0"], scen[scene]["t1"]],
                  rect=[round(ax + dx0, 2), round(y + dy0, 2), round(ax + dx1, 2), round(y + dy1, 2)],
                  container=[round(v, 2) for v in container], anim=anim)
        texts.append(el)
        return el

    # ---------------- A. 등급표
    ks = fit_size(topic["kicker"], "black", RIGHT - LEFT, 24, 16, 3.4)
    add("kicker", topic["kicker"], LEFT, KICK_Y, "black", ks, 3.4, "left", T.DIM,
        [LEFT - 2, KICK_Y - 30, RIGHT + 2, KICK_Y + 10], "head", "kicker", HEAD["kicker"])
    for key, txt, y, color, glow in (("title_main", topic["title_main"], TITLE_Y, T.WHITE, None),
                                     ("title_accent", topic["title_accent"], ACC_Y, T.ORANGE,
                                      ((255, 80, 20), 40, 24))):
        ts = fit_size(txt, "display", RIGHT - LEFT - 4, 104, 56, -3.0)
        el = add(key, txt, LEFT - 4, y, "display", ts, -3.0, "left", color,
                 [LEFT - 8, y - ts * 0.82, RIGHT + 2, y + 16], "head", "title", HEAD[key])
        el["glow"] = glow
    ss = fit_size(topic["subtitle"], "semi", RIGHT - LEFT, 28, 18, 1.4)
    add("subtitle", topic["subtitle"], LEFT, SUB_Y, "semi", ss, 1.4, "left", T.DIM,
        [LEFT - 2, SUB_Y - 32, RIGHT + 2, SUB_Y + 12], "head", "subtitle", HEAD["subtitle"])

    for i, grade in enumerate(TIER_ORDER):
        y = ROW_TOP + i * (ROW_H + ROW_GAP)
        color, dark = TIER_STYLE[grade]
        items = topic["items"][grade]
        n = len(items)
        left = LEFT + TILE_W + GAP
        cw = ((RIGHT - left) - GAP * (n - 1)) / n
        cards = []
        for j, it in enumerate(items):
            x = left + j * (cw + GAP)
            card = [x, y, x + cw, y + ROW_H]
            pad = 26 if n > 1 else 30
            maxw = cw - pad - 20
            base = 34 if n > 1 else 38
            size, name_lines, name_trunc = 22, None, True
            for s in range(base, 19, -1):
                lines, trunc = wrap(it["name"], "display", s, maxw, 2)
                if not trunc and all(T.measure("display", s, ln, -0.6) <= maxw + 0.5 for ln in lines):
                    size, name_lines, name_trunc = s, lines, False
                    break
            if name_lines is None:
                size = 22
                name_lines, name_trunc = wrap(it["name"], "display", size, maxw, 2)
            note_size = 23
            note_lines, trunc = wrap(it["note"], "medium", note_size, maxw, 2)
            if trunc:
                note_size = 21
                note_lines, trunc = wrap(it["note"], "medium", note_size, maxw, 2)
            group = f"{grade}{j + 1}"
            t0 = ROW_T0 + i * ROW_STEP
            n_lines = len(name_lines)
            line_h = size * (0.95 if n_lines > 1 else 0.98)
            top = y + 34 if n_lines > 1 else y + 58
            for li, ln in enumerate(name_lines):
                el = add(f"name{group}{li}", ln, x + pad, top + li * line_h, "display", size, -0.6,
                         "left", T.WHITE, card, f"row{i}", "item_name", dict(row=i, t0=t0))
                if name_trunc and li == len(name_lines) - 1:
                    el["truncated"] = True
            ny = top + (n_lines - 1) * line_h + 31
            for li, ln in enumerate(note_lines):
                el = add(f"note{group}{li}", ln, x + pad, ny + li * 29, "medium", note_size, 0.0,
                         "left", T.DIM, card, f"row{i}", "item_note", dict(row=i, t0=t0))
                if trunc and li == len(note_lines) - 1:
                    el["truncated"] = True
            cards.append(dict(group=group, rect=card, x=x, w=cw))
        rows.append(dict(grade=grade, y=y, color=color, dark=dark, n=n,
                         tile=[LEFT, y, LEFT + TILE_W, y + ROW_H], cards=cards,
                         t0=ROW_T0 + i * ROW_STEP, group=f"row{i}"))

    add("hint", "WHY EACH ONE WINS", CENTER, HINT_CY, "black", 26, 3.0, "center", T.ORANGE,
        [LEFT - 2, HINT_CY - 30, RIGHT + 2, HINT_CY + 12], "head", "hint",
        dict(t0=HINT_T0, dur=0.34, dy=16, wipe=False))

    # ---------------- B/C. S·F 해설 컷
    for key, grade, tag, why_key in (("s", "S", "TIER · WHY IT WINS", "s_why"),
                                     ("f", "F", "TIER · WHY IT FAILS", "f_why")):
        item = topic["items"][grade][0] if grade == "S" else topic["items"][grade][-1]
        why = topic.get(why_key) or ""
        color, dark = TIER_STYLE[grade]
        sc = scen[key]
        add(f"{key}_meta", topic.get("subtitle", ""), LEFT, CUT_META_Y, "semi", 22, 2.4,
            "left", T.DIM, [LEFT - 2, CUT_META_Y - 28, RIGHT + 2, CUT_META_Y + 10],
            f"cut{grade}", "cut_meta", dict(delay=CUT_STAGGER["cut_meta"]), scene=key)
        add(f"{key}_tag", f"{grade} {tag}", LEFT, CUT_TAG_Y, "black", 27, 3.2, "left", color,
            [LEFT - 2, CUT_TAG_Y - 32, RIGHT + 2, CUT_TAG_Y + 12],
            f"cut{grade}", "cut_tag", dict(delay=CUT_STAGGER["cut_tag"]), scene=key)
        maxw = CUT_NAME_R - CUT_NAME_X
        nsize, nlines = fit_wrap(item["name"], "display", maxw, 2, 76, 50, -1.2)
        lh = nsize * 0.96
        block_h = (len(nlines) - 1) * lh + nsize
        top = (CUT_TILE[1] + CUT_TILE[3]) / 2 - block_h / 2
        for li, ln in enumerate(nlines):
            add(f"{key}_name{li}", ln, CUT_NAME_X, top + nsize * 0.80 + li * lh, "display",
                nsize, -1.2, "left", T.WHITE,
                [CUT_NAME_X - 6, CUT_TILE[1] - 8, CUT_NAME_R, CUT_TILE[3] + 8],
                f"cut{grade}", "cut_name", dict(delay=CUT_STAGGER["cut_name"]), scene=key)
        wsize, wlines = fit_wrap(why, "semi", RIGHT - LEFT - 12, 3, 50, 34, 0.0)
        for li, ln in enumerate(wlines):
            add(f"{key}_why{li}", ln, LEFT + 6, CUT_WHY_Y + li * CUT_WHY_LH, "semi", wsize, 0.0,
                "left", T.WHITE, [LEFT - 8, CUT_WHY_Y - wsize, RIGHT + 2,
                                  CUT_WHY_Y + 2 * CUT_WHY_LH + 18],
                f"cut{grade}", "cut_why", dict(delay=CUT_STAGGER["cut_why"]), scene=key)
        nsize2, nlines2 = fit_wrap("\u201c" + item["note"] + "\u201d", "medium", 800, 2, 36, 26, 0.0)
        for li, ln in enumerate(nlines2):
            add(f"{key}_note{li}", ln, CENTER, CUT_NOTE_PILL[1] + 36 + li * 40 + 14, "medium",
                nsize2, 0.0, "center", T.DIM,
                [CUT_NOTE_PILL[0] + 8, CUT_NOTE_PILL[1] + 6, CUT_NOTE_PILL[2] - 8,
                 CUT_NOTE_PILL[3] - 6], f"cut{grade}", "cut_note",
                dict(delay=CUT_STAGGER["cut_note"]), scene=key)

    # ---------------- D. CTA
    add("cta_tag", "ONE LAST THING", CENTER, CTA_TAG_Y, "black", 25, 3.4, "center", T.DIM,
        [CENTER - 300, CTA_TAG_Y - 30, CENTER + 300, CTA_TAG_Y + 10], "ctad", "cta_tag",
        dict(delay=CTA_STAGGER["cta_tag"]), scene="cta")
    cta_txt = topic.get("cta") or "SAVE THIS"
    cwpx = T.measure("display", 60, cta_txt, 1.0) + 128
    add("cta", cta_txt, CENTER, CTA_CY + 60 * 0.36, "display", 60, 1.0, "center", (12, 12, 14),
        [CENTER - cwpx / 2, CTA_CY - 60, CENTER + cwpx / 2, CTA_CY + 60], "ctad", "cta",
        dict(delay=CTA_STAGGER["cta"]), scene="cta")
    add("follow", "FOLLOW FOR MORE PROTOCOLS", CENTER, FOLLOW_Y, "black", 34, 2.6, "center",
        T.ORANGE, [CENTER - 400, FOLLOW_Y - 36, CENTER + 400, FOLLOW_Y + 12], "ctad", "follow",
        dict(delay=CTA_STAGGER["follow"]), scene="cta")
    add("handle", topic.get("handle") or DEFAULT_HANDLE, CENTER, HANDLE_Y, "bold", 42, 2.0,
        "center", T.WHITE, [CENTER - 300, HANDLE_Y - 46, CENTER + 300, HANDLE_Y + 14],
        "ctad", "handle", dict(delay=CTA_STAGGER["handle"]), scene="cta")

    return dict(id=topic["id"], out=None, w=W, h=H, dur=DUR, fps=FPS, bpm=BPM,
                handle=(topic.get("handle") or DEFAULT_HANDLE), handle_px=cwpx,
                safe_ui=list(SAFE_UI), safe_34=list(SAFE_34),
                scenes=[dict(s) for s in SCENES], texts=texts, rows=rows)


# ---------------------------------------------------------------- drawing
def draw_bg(c, t):
    breath = 1.0 + 0.025 * math.sin(2 * math.pi * 0.33 * t)
    p = skia.Paint()
    p.setShader(skia.GradientShader.MakeRadial(
        (CENTER, H * 0.30), W * 1.25 * breath,
        [skia.Color(42, 44, 50), skia.Color(20, 21, 25), skia.Color(9, 10, 12)], [0.0, 0.45, 1.0]))
    c.drawPaint(p)
    v = skia.Paint()
    v.setShader(skia.GradientShader.MakeRadial(
        (W * 0.5, H * 0.45), W * 1.05,
        [skia.Color(0, 0, 0, 0), skia.Color(0, 0, 0, 52), skia.Color(0, 0, 0, 196)], [0.0, 0.6, 1.0]))
    c.drawRect(skia.Rect.MakeXYWH(0, 0, W, H), v)


def draw_text_el(c, el, alpha, dy=0.0, wipe=None):
    if alpha <= 0.004:
        return
    x, y = el["x"], el["y"] + dy
    kw = dict(name=el["font"], size=el["size"], color=tuple(el["color"]),
              alpha=int(255 * clamp01(alpha)), tracking=el["tracking"], align=el["align"],
              glow=el.get("glow"))
    if wipe is not None and wipe < 1.0:
        x0, y0, x1, y1 = el["container"]
        c.save()
        c.clipRect(skia.Rect.MakeLTRB(x0 - 2, y0 - 30, x0 + (x1 - x0) * wipe, y1 + 16))
        T.draw_text(c, el["text"], x, y, **kw)
        c.restore()
    else:
        T.draw_text(c, el["text"], x, y, **kw)


def scene_env(scene, t, dy_in=26, dy_out=18, in_d=CUT_IN, out_d=CUT_OUT):
    """장면 페이드/슬라이드 봉투. 화면에 없으면 None."""
    t0, t1 = scene["t0"], scene["t1"]
    if t < t0 - 1e-6 or t >= t1 - 1e-6:
        return None
    a_in = ease_out(clamp01((t - t0) / in_d))
    a_out = smooth(clamp01((t1 - t) / out_d))
    a = a_in * a_out
    if a <= 0.004:
        return None
    dy = (1 - a_in) * dy_in - (1 - a_out) * dy_out
    return dict(alpha=a, dy=dy, p_in=clamp01((t - t0) / in_d), p_out=clamp01((t1 - t) / out_d))


def draw_header(c, p, t):
    for el in p["texts"]:
        if el["group"] != "head" or el["role"] == "hint":
            continue
        a = el["anim"]
        q = clamp01((t - a["t0"]) / a["dur"])
        e = ease_out(q)
        draw_text_el(c, el, e, dy=(1 - e) * a["dy"], wipe=(e if a["wipe"] else None))
    q = clamp01((t - 0.40) / 0.34)
    if q > 0:
        w = (RIGHT - LEFT) * ease_out(q)
        c.drawLine(LEFT, DIV_Y, LEFT + w, DIV_Y,
                   skia.Paint(AntiAlias=True, Color=skia.Color(255, 255, 255, 30), StrokeWidth=2))


def draw_sweep(c, row, sw):
    x = LEFT + sw * (RIGHT - LEFT)
    p = skia.Paint(AntiAlias=True)
    p.setShader(skia.GradientShader.MakeLinear(
        [skia.Point(x - 90, 0), skia.Point(x + 24, 0)],
        [skia.Color(255, 255, 255, 0), skia.Color(255, 205, 165, 62), skia.Color(255, 255, 255, 0)],
        [0.0, 0.74, 1.0]))
    p.setBlendMode(skia.BlendMode.kPlus)
    c.save()
    c.clipRect(skia.Rect.MakeLTRB(LEFT, row["y"], RIGHT, row["y"] + ROW_H))
    c.drawRect(skia.Rect.MakeLTRB(x - 95, row["y"], x + 30, row["y"] + ROW_H), p)
    c.restore()


def draw_row(c, row, texts, t):
    q = clamp01((t - row["t0"]) / ROW_DUR)
    if q <= 0:
        return
    e = ease_out(q)
    a = clamp01(q * 1.35)
    c.save()
    c.translate(0, (1 - e) * 26)
    c.save()
    c.clipRect(skia.Rect.MakeLTRB(LEFT - 8, row["y"] - 6, RIGHT, row["y"] + ROW_H + 6))
    gp = skia.Paint(AntiAlias=True, Color=skia.Color(*row["color"], int(150 * (1 - e))))
    gp.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 16))
    c.drawRoundRect(skia.Rect.MakeXYWH(LEFT - 2, row["y"] - 2, TILE_W + 4, ROW_H + 4), 24, 24, gp)
    c.restore()
    T.draw_round_rect(c, skia.Rect.MakeXYWH(*[row["tile"][0], row["tile"][1],
                                              TILE_W, ROW_H]), 22, fill=row["color"], alpha=int(255 * a))
    T.draw_text(c, row["grade"], LEFT + TILE_W / 2, row["y"] + ROW_H / 2 + 30, name="display",
                size=84, color=row["dark"], align="center", tracking=-2, alpha=int(255 * a))
    for card in row["cards"]:
        x0, y0, x1, y1 = card["rect"]
        T.draw_round_rect(c, skia.Rect.MakeXYWH(x0, y0, x1 - x0, y1 - y0), 20,
                          fill=(255, 255, 255), alpha=int(12 * a))
        T.draw_round_rect(c, skia.Rect.MakeXYWH(x0, y0, x1 - x0, y1 - y0), 20,
                          stroke=(255, 255, 255), stroke_w=2, alpha=int(26 * a))
        T.draw_round_rect(c, skia.Rect.MakeXYWH(x0, y0 + 16, 4, ROW_H - 32), 2,
                          fill=row["color"], alpha=int(230 * a))
    for el in texts:
        draw_text_el(c, el, a)
    c.restore()
    sw = (t - row["t0"]) / 0.32
    if 0 <= sw < 1:
        draw_sweep(c, row, sw)


def draw_s_pulse(c, p, t):
    """마지막 행이 착지한 뒤 S 타일을 천천히 호흡시켜 시선을 되돌린다."""
    q = clamp01((t - 3.35) / 0.6)
    if q <= 0 or t > 4.4:
        return
    row = p["rows"][0]
    breathe = 0.5 + 0.5 * math.sin((t - 3.35) * 2 * math.pi / 0.75)
    a = int(70 * (1 - clamp01((t - 4.0) / 0.4)) * (0.45 + 0.55 * breathe))
    gp = skia.Paint(AntiAlias=True, Color=skia.Color(*row["color"], a))
    gp.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 26))
    c.save()
    c.clipRect(skia.Rect.MakeLTRB(LEFT - 8, row["y"] - 8, RIGHT, row["y"] + ROW_H + 8))
    c.drawRoundRect(skia.Rect.MakeXYWH(LEFT - 2, row["y"] - 2, TILE_W + 4, ROW_H + 4), 24, 24, gp)
    c.restore()


def draw_hint(c, p, t):
    el = next(e for e in p["texts"] if e["role"] == "hint")
    a = el["anim"]
    q = clamp01((t - a["t0"]) / a["dur"])
    if q <= 0:
        return
    e = ease_out_back(q, 1.5)
    pulse = 0.85 + 0.15 * math.sin((t - HINT_T0) * 2 * math.pi / 0.75)
    ty = el["y"] + (1 - ease_out(q)) * a["dy"]
    # 얇은 아웃라인 필 (텍스트 뒤)
    w = T.measure("black", el["size"], el["text"], el["tracking"]) + 84
    c.save()
    c.translate(CENTER, ty)
    c.scale(0.92 + 0.08 * e, 0.92 + 0.08 * e)
    c.translate(-CENTER, -ty)
    T.draw_round_rect(c, skia.Rect.MakeXYWH(CENTER - w / 2, ty - 28, w, 52), 26,
                      stroke=(255, 106, 26), stroke_w=2, alpha=int(150 * q * pulse))
    draw_text_el(c, el, q * pulse, dy=(1 - ease_out(q)) * a["dy"])
    c.restore()


def draw_scene_list(c, p, t):
    env = scene_env(SCENE_LIST, t, dy_in=0, dy_out=22, in_d=0.01, out_d=0.18)
    if env is None:
        return
    c.saveLayerAlpha(None, int(255 * env["alpha"]))
    c.translate(0, env["dy"])
    draw_header(c, p, t)
    for row in p["rows"]:
        draw_row(c, row, [e for e in p["texts"] if e["group"] == row["group"]], t)
    draw_hint(c, p, t)
    draw_s_pulse(c, p, t)
    c.restore()


def draw_cut(c, p, key, t):
    scene = next(s for s in SCENES if s["key"] == key)
    env = scene_env(scene, t, dy_in=34, dy_out=26)
    if env is None:
        return
    grade = key.upper()
    color, dark = TIER_STYLE[grade]
    t0 = scene["t0"]
    c.saveLayerAlpha(None, int(255 * env["alpha"]))
    c.translate(0, env["dy"])

    # 등급 타일 (착지 스케일)
    q = clamp01((t - t0 - 0.02) / 0.26)
    if q > 0:
        e = ease_out_back(q, 1.7)
        cx, cy = (CUT_TILE[0] + CUT_TILE[2]) / 2, (CUT_TILE[1] + CUT_TILE[3]) / 2
        c.save()
        c.translate(cx, cy)
        c.scale(0.82 + 0.18 * e, 0.82 + 0.18 * e)
        c.translate(-cx, -cy)
        T.draw_round_rect(c, skia.Rect.MakeXYWH(CUT_TILE[0], CUT_TILE[1],
                                                CUT_TILE[2] - CUT_TILE[0],
                                                CUT_TILE[3] - CUT_TILE[1]), 28,
                          fill=color, alpha=int(255 * clamp01(q * 1.6)))
        T.draw_text(c, grade, cx, cy + 44, name="display", size=150, color=dark,
                    align="center", tracking=-3, alpha=int(255 * clamp01(q * 1.6)))
        c.restore()
    # 구분선
    dq = clamp01((t - t0 - 0.14) / 0.30)
    if dq > 0:
        c.drawLine(LEFT, CUT_DIV_Y, LEFT + (RIGHT - LEFT) * ease_out(dq), CUT_DIV_Y,
                   skia.Paint(AntiAlias=True, Color=skia.Color(*color, int(90 * dq)), StrokeWidth=3))
    # 노트 필 배경
    nq = clamp01((t - t0 - CUT_STAGGER["cut_note"]) / 0.26)
    if nq > 0:
        x0, y0, x1, y1 = CUT_NOTE_PILL
        T.draw_round_rect(c, skia.Rect.MakeXYWH(x0, y0, x1 - x0, y1 - y0), 26,
                          fill=(255, 255, 255), alpha=int(10 * nq))
        T.draw_round_rect(c, skia.Rect.MakeXYWH(x0, y0, x1 - x0, y1 - y0), 26,
                          stroke=(255, 255, 255), stroke_w=2, alpha=int(24 * nq))
    for el in p["texts"]:
        if el["scene"] != key:
            continue
        delay = (el.get("anim") or {}).get("delay", 0.0)
        qe = clamp01((t - t0 - delay) / 0.26)
        draw_text_el(c, el, ease_out(qe), dy=(1 - ease_out(qe)) * 22)
    draw_tier_strip(c, grade, clamp01((t - t0 - 0.34) / 0.30))
    c.restore()


def draw_tier_strip(c, active, a=1.0, y=STRIP_Y):
    """S~F 5칸 미니 타일 — 이 컷이 15편 시리즈의 어느 등급인지 즉시 보여 준다."""
    if a <= 0.004:
        return
    for i, grade in enumerate(TIER_ORDER):
        x = LEFT + i * (STRIP_W + STRIP_GAP)
        on = grade == active
        col, dark = TIER_STYLE[grade]
        T.draw_round_rect(c, skia.Rect.MakeXYWH(x, y, STRIP_W, STRIP_W), 14,
                          fill=col if on else (255, 255, 255), alpha=int(255 * a) if on else int(16 * a))
        T.draw_text(c, grade, x + STRIP_W / 2, y + STRIP_W / 2 + 10, name="display", size=30,
                    color=dark if on else T.WHITE, align="center", tracking=-1,
                    alpha=int(255 * a) if on else int(90 * a))


def draw_scene_cta(c, p, t):
    env = scene_env(SCENE_CTA, t, dy_in=30, dy_out=0, out_d=0.14)
    if env is None:
        return
    c.saveLayerAlpha(None, int(255 * env["alpha"]))
    c.translate(0, env["dy"])
    t0 = SCENE_CTA["t0"]
    cta = next(e for e in p["texts"] if e["role"] == "cta")

    # CTA 알약
    q = clamp01((t - t0 - CTA_STAGGER["cta"]) / 0.30)
    if q > 0:
        e = ease_out_back(q, 1.55)
        s = 0.84 + 0.16 * e
        if t > t0 + 0.7:
            s *= 1.0 + 0.010 * math.sin((t - t0 - 0.7) * 2 * math.pi / 0.9)
        c.save()
        c.translate(CENTER, CTA_CY)
        c.scale(s, s)
        c.translate(-CENTER, -CTA_CY)
        T.draw_round_rect(c, skia.Rect.MakeXYWH(CENTER - p["handle_px"] / 2, CTA_CY - 60,
                                                p["handle_px"], 120), 60,
                          fill=(255, 106, 26), alpha=int(255 * clamp01(q * 1.7)))  # noqa: E127
        # 알약 위를 지나가는 하이라이트
        sq = clamp01((t - t0 - 0.75) / 0.45)
        if 0 < sq < 1:
            w0, w1 = CENTER - p["handle_px"] / 2, CENTER + p["handle_px"] / 2
            x = w0 - 80 + sq * (w1 - w0 + 160)
            sp = skia.Paint(AntiAlias=True)
            sp.setShader(skia.GradientShader.MakeLinear(
                [skia.Point(x - 50, 0), skia.Point(x + 50, 0)],
                [skia.Color(255, 255, 255, 0), skia.Color(255, 240, 225, 120),
                 skia.Color(255, 255, 255, 0)], [0.0, 0.5, 1.0]))
            sp.setBlendMode(skia.BlendMode.kPlus)
            c.save()
            c.clipRect(skia.Rect.MakeXYWH(w0 + 2, CTA_CY - 58, (w1 - w0) - 4, 116))
            c.drawRect(skia.Rect.MakeXYWH(x - 54, CTA_CY - 62, 108, 124), sp)
            c.restore()
        c.restore()
        rq = clamp01((t - t0 - CTA_STAGGER["cta"]) / 0.55)
        if 0 < rq < 1:
            grow = 8 + 22 * ease_out(rq)
            gp = skia.Paint(AntiAlias=True,
                            Color=skia.Color(255, 118, 40, int(100 * (1 - rq) ** 1.5)))
            gp.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 18))
            c.drawRoundRect(skia.Rect.MakeXYWH(CENTER - p["handle_px"] / 2 - grow,
                                               CTA_CY - 60 - grow,
                                               p["handle_px"] + 2 * grow, 120 + 2 * grow),
                            60 + grow * 0.7, 60 + grow * 0.7, gp)
    for el in p["texts"]:
        if el["scene"] != "cta" or el["role"] == "cta":
            continue
        delay = (el.get("anim") or {}).get("delay", 0.0)
        qe = clamp01((t - t0 - delay) / 0.26)
        draw_text_el(c, el, ease_out(qe), dy=(1 - ease_out(qe)) * 20)
    # CTA 텍스트는 알약 스케일과 함께
    if q > 0:
        e = ease_out_back(q, 1.55)
        s = 0.84 + 0.16 * e
        if t > t0 + 0.7:
            s *= 1.0 + 0.010 * math.sin((t - t0 - 0.7) * 2 * math.pi / 0.9)
        c.save()
        c.translate(CENTER, CTA_CY)
        c.scale(s, s)
        c.translate(-CENTER, -CTA_CY)
        draw_text_el(c, cta, clamp01(q * 1.7))
        c.restore()
    c.restore()


def draw_progress(c, p, t):
    """0→13.5초 동안 자라는 하단 진행 바 — 긴 구간에서도 화면이 살아 있게."""
    f = clamp01(t / p["dur"])
    y = PROGRESS_Y
    c.drawLine(LEFT, y, RIGHT, y, skia.Paint(AntiAlias=True, Color=skia.Color(255, 255, 255, 26),
                                             StrokeWidth=3))
    c.drawLine(LEFT, y, LEFT + (RIGHT - LEFT) * f, y,
               skia.Paint(AntiAlias=True, Color=skia.Color(255, 106, 26, 210), StrokeWidth=3))
    if f > 0.01:
        x = LEFT + (RIGHT - LEFT) * f
        gp = skia.Paint(AntiAlias=True, Color=skia.Color(255, 140, 70, 180))
        gp.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 8))
        c.drawCircle(x, y, 7, gp)


def draw_ambient(c, t):
    """3초 주기로 천천히 흐르는 부드러운 라이트 글로우(정지 프레임 제거).
    가장자리에서 알파가 0으로 떨어지는 방사형이라 사각 패널 자국이 남지 않는다."""
    q = (t % 3.0) / 3.0
    yy = SAFE_UI[1] + q * (SAFE_UI[3] - SAFE_UI[1])
    p = skia.Paint(AntiAlias=True)
    p.setShader(skia.GradientShader.MakeRadial(
        (CENTER, yy - 120), 820,
        [skia.Color(255, 240, 225, 13), skia.Color(255, 240, 225, 5), skia.Color(255, 240, 225, 0)],
        [0.0, 0.55, 1.0]))
    p.setBlendMode(skia.BlendMode.kPlus)
    c.drawRect(skia.Rect.MakeXYWH(0, 0, W, H), p)


def beat_bounce(t, amp=2.2, period=BEAT, decay=0.075):
    """120 BPM 킥마다 콘텐츠를 2px 정도 눌러주는 미세 바운스(리듬감)."""
    if t < 0.3:
        return 0.0
    ph = t % period
    d = min(ph, period - ph)
    return -amp * math.exp(-(d / decay) ** 2)


def draw_frame(c, p, t):
    draw_bg(c, t)
    c.save()
    c.translate(0, beat_bounce(t))
    draw_scene_list(c, p, t)
    draw_cut(c, p, "s", t)
    draw_cut(c, p, "f", t)
    draw_scene_cta(c, p, t)
    c.restore()
    draw_progress(c, p, t)
    draw_ambient(c, t)


# ---------------------------------------------------------------- audio
def synth(dur=DUR, sr=48000):
    """드라이 퍼커션만: 킥 · 햇 · 클랩 · 틱 · 임팩트 · 라이저 (리버브 없음)."""
    rng = np.random.default_rng(7)
    n = int(dur * sr)
    buf = np.zeros(n + sr // 2)

    def place(sig, at, gain=1.0):
        i = int(at * sr)
        if i < 0 or i >= len(buf):
            return
        m = min(len(sig), len(buf) - i)
        buf[i:i + m] += sig[:m] * gain

    def kick(f0=118.0, f1=44.0, dec=11.0, click=0.22):
        tt = np.arange(int(0.28 * sr)) / sr
        f = f1 + (f0 - f1) * np.exp(-tt * 26)
        body = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-tt * dec)
        tick = np.diff(np.concatenate([[0.0], rng.normal(0, 1, tt.size)])) * np.exp(-tt * 260) * click
        return body * 0.95 + tick

    def hat():
        tt = np.arange(int(0.05 * sr)) / sr
        nz = np.diff(np.concatenate([[0.0], rng.normal(0, 1, tt.size)]))
        return nz * np.exp(-tt * 95) * 0.5

    def clap():
        tt = np.arange(int(0.14 * sr)) / sr
        nz = np.diff(np.concatenate([[0.0], rng.normal(0, 1, tt.size)]))
        sos = sps.butter(2, [900 / (sr / 2), 3400 / (sr / 2)], "band", output="sos")
        s = sps.sosfilt(sos, nz)
        env = np.exp(-tt * 42) * (1 + 0.4 * np.exp(-tt * 220))
        return s * env * 1.4

    def tick(freq):
        tt = np.arange(int(0.06 * sr)) / sr
        s = np.sin(2 * np.pi * freq * tt) * np.exp(-tt * 55)
        nz = np.diff(np.concatenate([[0.0], rng.normal(0, 1, tt.size)])) * np.exp(-tt * 170) * 0.45
        return (s + nz) * 0.7

    def impact():
        tt = np.arange(int(0.5 * sr)) / sr
        f = 34 + 96 * np.exp(-tt * 13)
        body = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-tt * 7.5)
        nz = np.diff(np.concatenate([[0.0], rng.normal(0, 1, tt.size)])) * np.exp(-tt * 42) * 0.5
        return body * 0.9 + nz

    def riser(dur_=0.5):
        tt = np.arange(int(dur_ * sr)) / sr
        f = 180 * np.exp(tt / dur_ * 2.3)
        s = np.sin(2 * np.pi * np.cumsum(f) / sr) * 0.28
        nz = np.diff(np.concatenate([[0.0], rng.normal(0, 1, tt.size)])) * 0.22
        return (s + nz) * (tt / dur_) ** 2

    # 120 BPM 그리드: 0.5초마다 킥, 0.25초마다 햇
    beats = int(round(dur / BEAT))
    for i in range(beats):
        at = i * BEAT
        down = (i % 4 == 0)
        place(kick(), at, 0.62 if down else 0.42)
        if i % 4 in (1, 3):
            place(clap(), at, 0.20)
    for k in range(int(round(dur / 0.25))):
        place(hat(), k * 0.25, 0.22 if k % 2 else 0.13)
    # 장면 착지: 임팩트 + 라이저
    for at in (0.5, SCENE_S["t0"], SCENE_F["t0"], SCENE_CTA["t0"]):
        place(impact(), at, 0.95)
        place(riser(0.42), at - 0.44, 0.42)
    # 등급표 팝인 틱 (음정 상승) + 해설 컷 텍스트 착지 틱
    for i in range(5):
        place(tick(920 + i * 95), ROW_T0 + i * ROW_STEP, 0.46)
    place(tick(1180), SCENE_S["t0"] + 0.12, 0.34)
    place(tick(1320), SCENE_F["t0"] + 0.12, 0.34)
    place(tick(1480), SCENE_CTA["t0"] + 0.08, 0.30)

    # 크레스트 압축 + 대역 제한: 단일 샘플 클릭의 ISP 오버슈트(+4 dB)를 없앤다
    buf = np.tanh(buf * 1.5)
    sos = sps.butter(4, 12000 / (sr / 2), "low", output="sos")
    buf = sps.sosfiltfilt(sos, buf, axis=0)
    sos = sps.butter(2, 28 / (sr / 2), "high", output="sos")
    buf = sps.sosfiltfilt(sos, buf, axis=0)
    buf /= max(np.abs(buf).max(), 1e-9)
    buf *= 0.95
    fade = int(0.12 * sr)
    buf[:fade] *= np.linspace(0, 1, fade)
    buf[-fade:] *= np.linspace(1, 0, fade)
    st = np.stack([buf, np.roll(buf, int(0.0015 * sr)) * 0.98], -1)
    return st, sr


def write_wav(path, st, sr):
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((np.clip(st, -1, 1) * 32767).astype(np.int16).tobytes())
    return path


def measure_lufs(path):
    r = subprocess.run([FFMPEG, "-hide_banner", "-nostats", "-i", path, "-filter_complex",
                        "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True)
    tail = r.stderr[r.stderr.rfind("Summary:"):]
    integ = tp = None
    for line in tail.splitlines():
        s = line.strip()
        if s.startswith("I:") and "LUFS" in s:
            integ = float(s.split()[1])
        if s.startswith("Peak:") and "dBFS" in s:
            tp = float(s.split()[1])
    return integ, tp


def _limit(st, sr, ceiling_db=-2.5, look_ms=4.0):
    """룩어헤드 리미터(샘플 최대값 기준): ISP 오버슈트까지 고려한 천장."""
    from numpy.lib.stride_tricks import sliding_window_view
    ceil = 10 ** (ceiling_db / 20)
    env = np.abs(st).max(axis=1)
    win = max(1, int(sr * look_ms / 1000))
    padded = np.pad(env, (win, win), mode="edge")
    mx = sliding_window_view(padded, 2 * win + 1).max(axis=1)
    g = np.minimum(1.0, ceil / np.maximum(mx, 1e-9))
    k = np.hanning(2 * win + 1)
    k /= k.sum()
    g = np.convolve(g, k, mode="same")
    return st * g[:, None]


def limit_tp(st, sr, ceiling_db=-2.0, look_ms=3.0, os_=4):
    """4x 오버샘플 공간에서 리미터 → 다운샘플. 트루피크(ISP)까지 억제."""
    up = sps.resample_poly(st, os_, 1, axis=0)
    up = _limit(up, sr * os_, ceiling_db, look_ms)
    return sps.resample_poly(up, 1, os_, axis=0)


def master(st, sr, target=-14.0, ceiling_db=-3.0, iters=6, tmp_prefix=None):
    """게인 → 트루피크 리미터 → 실측(EBU R128) 반복으로 -14 LUFS / TP ≤ -1 dBTP에 수렴."""
    tmp_prefix = tmp_prefix or "/tmp/_tl_master"
    base = st / max(np.abs(st).max(), 1e-9)
    g, y, integ, tp = 1.0, None, None, None
    for i in range(iters):
        y = limit_tp(base * g, sr, ceiling_db)
        path = f"{tmp_prefix}{i}.wav"
        write_wav(path, y, sr)
        integ, tp = measure_lufs(path)
        os.remove(path)
        if integ is None:
            break
        err = target - integ
        if abs(err) < 0.15:
            break
        g *= 10 ** (err / 20)
    return y, integ, tp


def master_for_aac(st, sr, workdir, target=-14.0, aac_tp_limit=-1.5, rounds=4):
    """AAC 인코딩 뒤의 실측 트루피크까지 맞춘다.

    -3.0 dB 샘플 천장으로 만든 wav는 인코딩 후 +0.4 dBTP까지 올라갔다(2026-11-28 실측).
    그래서 **실제와 같은 AAC(192k/48k)로 먼저 인코딩해 트루피크를 재고**, 넘치면 천장을
    그만큼 내려 다시 마스터링한다. 영상 인코딩은 이 확정 wav로 한 번만 한다.
    """
    ceiling, integ, tp, aac_tp = -3.0, None, None, None
    wav = os.path.join(workdir, "_tpcheck.wav")
    m4a = os.path.join(workdir, "_tpcheck.m4a")
    y = st
    for _ in range(rounds):
        y, integ, tp = master(st, sr, target=target, ceiling_db=ceiling,
                              tmp_prefix=os.path.join(workdir, "_tl_master"))
        write_wav(wav, y, sr)
        subprocess.run([FFMPEG, "-y", "-v", "error", "-i", wav, "-c:a", "aac", "-b:a", "192k",
                        "-ar", "48000", m4a], check=True)
        _, aac_tp = measure_lufs(m4a)
        if aac_tp is None or aac_tp <= aac_tp_limit:
            break
        ceiling -= (aac_tp - aac_tp_limit) + 0.15
    for f in (wav, m4a):
        try:
            os.remove(f)
        except OSError:
            pass
    return y, integ, tp, aac_tp, ceiling


# ---------------------------------------------------------------- render
def render_still(p, t, path):
    surf = skia.Surface(W, H)
    c = surf.getCanvas()
    c.clear(skia.Color(9, 10, 12))
    draw_frame(c, p, t)
    surf.makeImageSnapshot().save(path, skia.kPNG)
    return path


def render_reel(topic, out_mp4, dur=DUR, fps=FPS, workdir=None, seed=11):
    workdir = workdir or os.path.dirname(os.path.abspath(out_mp4))
    os.makedirs(workdir, exist_ok=True)
    stem = os.path.splitext(out_mp4)[0]
    p = build_plan(topic)

    st, sr = synth(dur)
    st, integ, tp, aac_tp, ceiling = master_for_aac(st, sr, workdir)
    norm = write_wav(stem + ".norm.wav", st, sr)

    nframes = int(round(dur * fps))
    rng = np.random.default_rng(seed)
    grain = rng.normal(0, 1.8, (12, H, W, 1)).astype(np.int16)

    cmd = [FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-i", norm,
           "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart",
           "-shortest", out_mp4]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    surf = skia.Surface(W, H)
    for i in range(nframes):
        t = i / fps
        c = surf.getCanvas()
        c.clear(skia.Color(9, 10, 12))
        draw_frame(c, p, t)
        bgra = np.asarray(surf.makeImageSnapshot().toarray())
        rgb = bgra[:, :, 2::-1].astype(np.int16) + grain[i % len(grain)]
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        proc.stdin.write(rgb.tobytes())
        if i == nframes - 1:
            out = np.dstack([rgb, np.full((H, W, 1), 255, np.uint8)])
            s2 = skia.Surface(W, H)
            s2.getCanvas().drawImage(skia.Image.fromarray(np.ascontiguousarray(out)), 0, 0)
            s2.makeImageSnapshot().save(stem + "_final.png", skia.kPNG)
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg encode failed")

    # 장면별 정착 프레임(잉크 검사용) — 정지 구간이 아니라 각 장면이 완성된 순간
    settles = {"list": 4.90, "s": SCENE_S["t0"] + 1.30, "f": SCENE_F["t0"] + 1.30,
               "cta": SCENE_CTA["t0"] + 1.30}
    stills = {k: render_still(p, tv, f"{stem}_settle_{k}.png") for k, tv in settles.items()}

    p.update(out=out_mp4, frames=nframes, still=stills["cta"], stills=stills, anim_pad=2.5,
             audio=dict(codec="aac", lufs_target=-14.0, mastered_lufs=integ,
                        mastered_tp=tp, aac_true_peak=aac_tp, limiter_ceiling_db=ceiling,
                        bpm=BPM, beat_s=BEAT))
    with open(stem + ".reel.layout.json", "w", encoding="utf-8") as f:
        json.dump(p, f, ensure_ascii=False, indent=1)
    for tmp in (norm,):
        try:
            os.remove(tmp)
        except OSError:
            pass
    return p


def make_cover(still_png, out_png, crop=(0, 240, 1080, 1680)):
    """3:4 피드 커버: 1080x1440 중앙 크롭(릴스 콘텐츠가 모두 이 안에 있다)."""
    im = PIL.Image.open(still_png).convert("RGB")
    im.crop(crop).save(out_png)
    return out_png


def extract_strip(mp4, out_png, step=0.5, cols=5, tile_h=640, label=True):
    """0.5초 간격 밀집 프레임 → 격자 스트립(검수용)."""
    import tempfile
    td = tempfile.mkdtemp(prefix=".strip_", dir=os.path.dirname(os.path.abspath(out_png)))
    subprocess.run([FFMPEG, "-y", "-v", "error", "-i", mp4,
                    "-vf", f"fps=1/{step}", "-frames:v", "60",
                    os.path.join(td, "f_%03d.png")], check=True)
    files = sorted(f for f in os.listdir(td) if f.endswith(".png"))
    ims = []
    for i, f in enumerate(files):
        im = PIL.Image.open(os.path.join(td, f)).convert("RGB")
        im = im.resize((int(im.width * tile_h / im.height), tile_h), PIL.Image.LANCZOS)
        if label:
            d = PIL.ImageDraw.Draw(im)
            d.rectangle([0, 0, 104, 34], fill=(0, 0, 0))
            d.text((8, 8), f"{i * step:.1f}s", font=PIL.ImageFont.truetype(
                os.path.join(__import__("matplotlib").get_data_path(), "fonts/ttf/DejaVuSans-Bold.ttf"),
                18), fill=(255, 150, 60))
        ims.append(im)
    rows = (len(ims) + cols - 1) // cols
    pw = max(i.width for i in ims)
    canvas = PIL.Image.new("RGB", (cols * (pw + 8) + 8, rows * (tile_h + 8) + 8), (14, 14, 16))
    for i, im in enumerate(ims):
        canvas.paste(im, (8 + (i % cols) * (pw + 8), 8 + (i // cols) * (tile_h + 8)))
    os.makedirs(os.path.dirname(os.path.abspath(out_png)) or ".", exist_ok=True)
    canvas.save(out_png)
    return out_png


def make_compare(stills, out_png, labels=None, panel_h=760):
    """여러 편의 장면 정착 프레임을 나란히 붙인 비교 시트(편 × 장면)."""
    keys = ["list", "s", "f", "cta"]
    cols = len(keys)
    rows = len(stills)
    ims = []
    for r, (tid, paths) in enumerate(stills.items()):
        for c, k in enumerate(keys):
            im = PIL.Image.open(paths[k]).convert("RGB")
            im = im.resize((int(im.width * panel_h / im.height), panel_h), PIL.Image.LANCZOS)
            d = PIL.ImageDraw.Draw(im)
            lab = f"{labels.get(tid, tid) if labels else tid} · {k.upper()}"
            d.rectangle([0, 0, im.width, 36], fill=(0, 0, 0))
            d.text((10, 9), lab, font=PIL.ImageFont.truetype(
                os.path.join(__import__("matplotlib").get_data_path(), "fonts/ttf/DejaVuSans-Bold.ttf"),
                20), fill=(255, 150, 60))
            ims.append(im)
    pw = max(i.width for i in ims)
    canvas = PIL.Image.new("RGB", (cols * (pw + 8) + 8, rows * (panel_h + 8) + 8), (14, 14, 16))
    for i, im in enumerate(ims):
        canvas.paste(im, (8 + (i % cols) * (pw + 8), 8 + (i // cols) * (panel_h + 8)))
    os.makedirs(os.path.dirname(os.path.abspath(out_png)) or ".", exist_ok=True)
    canvas.save(out_png)
    return out_png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", default=os.path.join(HERE, "topics.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "output", "tierlist_reel"))
    ap.add_argument("--ids", default="neck_posture")
    ap.add_argument("--dur", type=float, default=DUR)
    ap.add_argument("--handle", default="")
    ap.add_argument("--strip", default="")
    ap.add_argument("--strip-step", type=float, default=0.5)
    ap.add_argument("--copy-to", default="", help="렌더 결과를 복사할 파일명 접두 경로")
    a = ap.parse_args()

    qj = json.load(open(a.queue, encoding="utf-8"))
    topics = qj["topics"] if isinstance(qj, dict) else qj
    qh = qj.get("handle") if isinstance(qj, dict) else None
    want = [s for s in a.ids.split(",") if s]
    os.makedirs(a.out, exist_ok=True)
    for i, tp in enumerate(topics):
        if tp["id"] not in want:
            continue
        tp["index"] = i + 1
        tp["handle"] = a.handle or tp.get("handle") or qh or DEFAULT_HANDLE
        t0 = __import__("time").time()
        out = os.path.join(a.out, f"tierlist_reel_{tp['id']}.mp4")
        p = render_reel(tp, out, dur=a.dur)
        cost = __import__("time").time() - t0
        print(f"OK {tp['id']:14s} {cost:5.1f}s  {out}  frames={p['frames']} dur={p['dur']:.2f}s")
        print("  COVER", make_cover(p["still"], os.path.splitext(out)[0] + "_cover_3x4.png"))
        if a.strip:
            sp = a.strip.replace("{id}", tp["id"]) if "{id}" in a.strip else a.strip
            print("  STRIP", extract_strip(out, sp, step=a.strip_step))


if __name__ == "__main__":
    main()
