"""tierlist_reel — 티어리스트 주제 JSON → 9:16 인스타 릴스 MP4 (0토큰·오프라인).

정지 카드(tierlist_gen.py)의 타이포 문법을 그대로 쓰되, 릴스용으로 시간축을 얹는다.

  · 훅 타이틀 슬램   : 타이틀이 위에서 내려오며 좌→우 와이프로 드러난다
  · 티어별 순차 팝인 : S → A → B → C → F, 0.5초 간격(120 BPM)으로 한 줄씩 착지
                        + 착지 순간 행 전체를 훑는 하이라이트 스윕 + 타일 글로우
  · CTA 펄스         : SAVE THIS 팝 + 링 펄스, 핸들 페이드
  · 드라이 사운드    : 킥·햇·틱·임팩트·라이저만. 리버브 없음. -14 LUFS로 정규화

좌표는 **릴스 UI 세이프** 기준으로 잡는다(정지 카드와 다르다):
  · 9:16 UI 세이프 : x 64~940(우측 액션 아이콘), y 250~1648(상단 헤더/하단 캡션)
  · 3:4 피드 커버  : 1080x1440 중앙 크롭 → y 240~1680
이 두 사각형을 모든 텍스트·컨테이너가 지키는지 tierlist_reel_qc.py가 검사한다.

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
CTA_CY, HANDLE_Y = 1548, 1632

SAFE_UI = (64, 250, 940, 1648)        # 9:16 릴스 UI
SAFE_34 = (0, 240, W, 1680)           # 3:4 피드 커버 크롭

DUR, FPS = 6.0, 30
ROW_T0, ROW_STEP, ROW_DUR = 0.95, 0.50, 0.46
HEAD = {
    "kicker":       dict(t0=-0.12, dur=0.34, dy=14, wipe=False),
    "title_main":   dict(t0=-0.08, dur=0.46, dy=-26, wipe=True),
    "title_accent": dict(t0=0.04, dur=0.46, dy=-18, wipe=True),
    "subtitle":     dict(t0=0.26, dur=0.30, dy=12, wipe=False),
}
CTA_T0, CTA_DUR, HANDLE_T0, HANDLE_DUR = 3.90, 0.26, 4.12, 0.30


def clamp01(v):
    return 0.0 if v < 0 else 1.0 if v > 1 else v


def ease_out(p):
    return 1.0 - (1.0 - p) ** 3


def ease_out_back(p, s=1.5):
    p -= 1.0
    return 1.0 + p * p * ((s + 1) * p + s)


# ---------------------------------------------------------------- plan
def build_plan(topic):
    """정착 상태의 모든 요소 좌표 + 애니메이션 메타. 그리기와 QC가 같은 값을 쓴다."""
    texts, rows = [], []

    def add(key, text, x, y, font, size, tracking, align, color, container, group, role, anim=None):
        w = T.measure(font, size, text, tracking)
        ax = x - (w / 2 if align == "center" else w if align == "right" else 0)
        dx0, dy0, dx1, dy1 = ink_box(text, font, size, tracking)
        el = dict(key=key, text=text, x=round(x, 2), y=round(y, 2), font=font, size=float(size),
                  tracking=tracking, align=align, color=list(color), group=group, role=role,
                  rect=[round(ax + dx0, 2), round(y + dy0, 2), round(ax + dx1, 2), round(y + dy1, 2)],
                  container=[round(v, 2) for v in container], anim=anim)
        texts.append(el)
        return el

    # header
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

    # rows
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
            # 가능한 가장 큰 크기 우선: 1줄이든 2줄 줄바꿈이든, 잘리지 않는 최대 크기를 쓴다.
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

    # CTA + handle
    cta_txt = topic.get("cta") or "SAVE THIS"
    cwpx = T.measure("display", 34, cta_txt, 1.0) + 88
    add("cta", cta_txt, CENTER, CTA_CY + 34 * 0.36, "display", 34, 1.0, "center", (12, 12, 14),
        [CENTER - cwpx / 2, CTA_CY - 38, CENTER + cwpx / 2, CTA_CY + 38], "cta", "cta",
        dict(t0=CTA_T0, dur=CTA_DUR))
    add("handle", topic.get("handle") or DEFAULT_HANDLE, CENTER, HANDLE_Y, "bold", 24, 2.0, "center",
        T.DIM, [CENTER - 260, HANDLE_Y - 26, CENTER + 260, HANDLE_Y + 10], "cta", "handle",
        dict(t0=HANDLE_T0, dur=HANDLE_DUR))

    return dict(id=topic["id"], out=None, w=W, h=H, dur=DUR, fps=FPS, handle_px=cwpx,
                safe_ui=list(SAFE_UI), safe_34=list(SAFE_34), texts=texts, rows=rows)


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


def draw_header(c, p, t):
    for el in p["texts"]:
        if el["group"] != "head":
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
    # 타일 글로우(착지 순간) — 행 사각형 안으로 클립
    c.save()
    c.clipRect(skia.Rect.MakeLTRB(LEFT - 8, row["y"] - 6, RIGHT, row["y"] + ROW_H + 6))
    gp = skia.Paint(AntiAlias=True, Color=skia.Color(*row["color"], int(150 * (1 - e))))
    gp.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 16))
    c.drawRoundRect(skia.Rect.MakeXYWH(LEFT - 2, row["y"] - 2, TILE_W + 4, ROW_H + 4), 24, 24, gp)
    c.restore()
    # 티어 타일
    T.draw_round_rect(c, skia.Rect.MakeXYWH(*[row["tile"][0], row["tile"][1],
                                              TILE_W, ROW_H]), 22, fill=row["color"], alpha=int(255 * a))
    T.draw_text(c, row["grade"], LEFT + TILE_W / 2, row["y"] + ROW_H / 2 + 30, name="display",
                size=84, color=row["dark"], align="center", tracking=-2, alpha=int(255 * a))
    # 카드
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


def draw_cta(c, p, t):
    cta = next(e for e in p["texts"] if e["role"] == "cta")
    q = clamp01((t - CTA_T0) / CTA_DUR)
    if q > 0:
        e = ease_out_back(q, 1.5)
        s = 0.86 + 0.14 * e
        if t > 4.52:
            s *= 1.0 + 0.010 * math.sin((t - 4.52) * 2 * math.pi / 0.9)
        c.save()
        c.translate(CENTER, CTA_CY)
        c.scale(s, s)
        c.translate(-CENTER, -CTA_CY)
        T.draw_round_rect(c, skia.Rect.MakeXYWH(CENTER - p["handle_px"] / 2, CTA_CY - 38,
                                                p["handle_px"], 76), 38,
                          fill=(255, 106, 26), alpha=int(255 * clamp01(q * 2)))
        draw_text_el(c, cta, clamp01(q * 2))
        # 알약 위를 지나가는 하이라이트(꼬리 구간 정지감 제거)
        sq = clamp01((t - 4.48) / 0.40)
        if 0 < sq < 1:
            w0, w1 = CENTER - p["handle_px"] / 2, CENTER + p["handle_px"] / 2
            x = w0 - 70 + sq * (w1 - w0 + 140)
            sp = skia.Paint(AntiAlias=True)
            sp.setShader(skia.GradientShader.MakeLinear(
                [skia.Point(x - 46, 0), skia.Point(x + 46, 0)],
                [skia.Color(255, 255, 255, 0), skia.Color(255, 240, 225, 110), skia.Color(255, 255, 255, 0)],
                [0.0, 0.5, 1.0]))
            sp.setBlendMode(skia.BlendMode.kPlus)
            c.save()
            c.clipRect(skia.Rect.MakeXYWH(w0 + 2, CTA_CY - 36, (w1 - w0) - 4, 72))
            c.drawRect(skia.Rect.MakeXYWH(x - 50, CTA_CY - 40, 100, 80), sp)
            c.restore()
        c.restore()
        rq = clamp01((t - CTA_T0 + 0.02) / 0.50)
        if 0 < rq < 1:
            grow = 8 + 18 * ease_out(rq)
            gp = skia.Paint(AntiAlias=True,
                            Color=skia.Color(255, 118, 40, int(95 * (1 - rq) ** 1.5)))
            gp.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 16))
            c.drawRoundRect(skia.Rect.MakeXYWH(CENTER - p["handle_px"] / 2 - grow,
                                               CTA_CY - 38 - grow,
                                               p["handle_px"] + 2 * grow, 76 + 2 * grow),
                            38 + grow * 0.7, 38 + grow * 0.7, gp)
    for el in p["texts"]:
        if el["role"] == "handle":
            a = el["anim"]
            draw_text_el(c, el, clamp01((t - a["t0"]) / a["dur"]))


def draw_s_pulse(c, p, t):
    """마지막 행이 착지한 뒤 CTA 전까지: S 타일을 천천히 호흡시키며 시선을 되돌린다."""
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


def draw_scan(c, t):
    """카드 전체를 위→아래로 훑는 얇은 라이트 밴드 (마무리 구간 정지감 제거)."""
    q = clamp01((t - 4.94) / 0.66)
    if not (0 < q < 1):
        return
    yy = 600 + ease_out(q) * 900
    p = skia.Paint(AntiAlias=True)
    p.setShader(skia.GradientShader.MakeLinear(
        [skia.Point(0, yy - 190), skia.Point(0, yy + 40)],
        [skia.Color(255, 255, 255, 0), skia.Color(255, 236, 222, 18), skia.Color(255, 255, 255, 0)],
        [0.0, 0.82, 1.0]))
    p.setBlendMode(skia.BlendMode.kPlus)
    c.save()
    c.clipRect(skia.Rect.MakeLTRB(LEFT, 320, RIGHT, 1500))
    c.drawRect(skia.Rect.MakeLTRB(LEFT, yy - 190, RIGHT, yy + 40), p)
    c.restore()


def beat_bounce(t, amp=2.2, period=0.5, decay=0.075):
    """120 BPM 킥마다 콘텐츠를 2px 정도 눌러주는 미세 바운스(리듬감).
    세이프영역 안쪽으로만 움직인다(±2.2px)."""
    if t < 0.3:
        return 0.0
    ph = t % period
    d = min(ph, period - ph)
    return -amp * math.exp(-(d / decay) ** 2)


def draw_frame(c, p, t):
    draw_bg(c, t)
    c.save()
    c.translate(0, beat_bounce(t))
    draw_header(c, p, t)
    for row in p["rows"]:
        draw_row(c, row, [e for e in p["texts"] if e["group"] == row["group"]], t)
    draw_cta(c, p, t)
    draw_s_pulse(c, p, t)
    c.restore()
    draw_scan(c, t)


# ---------------------------------------------------------------- audio
def synth(dur=DUR, sr=48000):
    """드라이 퍼커션만: 킥 · 햇 · 틱 · 임팩트 · 라이저 (리버브 없음)."""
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

    # beat: 120 BPM
    for bt, g in ((0.0, 0.55), (1.0, 0.6), (2.0, 0.6), (3.0, 0.6), (5.0, 0.45)):
        place(kick(), bt, g)
    place(impact(), 0.50, 0.95)          # 타이틀 슬램
    place(impact(), CTA_T0, 0.95)        # CTA 팝
    for k in range(16):                  # 0.25 간격 햇
        at = 0.25 + k * 0.25
        if at < 3.9:
            place(hat(), at, 0.20 if k % 2 else 0.12)
    for i in range(5):                   # 티어 착지 틱 (음정 상승)
        place(tick(920 + i * 95), ROW_T0 + i * ROW_STEP, 0.52)
    place(riser(0.48), CTA_T0 - 0.50, 0.5)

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


def master(st, sr, target=-14.0, ceiling_db=-2.0, iters=5, tmp_prefix="/tmp/_tl_master"):
    """게인 → 트루피크 리미터 → 실측(EBU R128) 반복으로 -14 LUFS / TP ≤ -1 dBTP에 수렴."""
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


def loudnorm(src, dst, target=-14.0, tp=-1.5, iters=4):
    """측정→게인→리미터를 반복해 통합 음량을 target LUFS ±0.2, 트루피크 ≤ tp 로 맞춘다.

    (ffmpeg loudnorm linear 모드만 쓰면 크레스트 팩터가 큰 소재에서 TP 한도에 걸려
     목표에 못 미치는 문제가 있어(실측 -16.4 LUFS), 게인+리미터 반복으로 대체.)"""
    lim = 10 ** (tp / 20)
    cur = src
    for i in range(iters):
        integ, peak = measure_lufs(cur)
        if integ is None:
            break
        gain = target - integ
        if abs(gain) < 0.15 and (peak is None or peak <= tp + 0.05):
            break
        nxt = dst if i == iters - 1 else dst + f".{i}.tmp.wav"
        subprocess.run([FFMPEG, "-y", "-v", "error", "-i", cur, "-af",
                        f"volume={gain:.2f}dB,alimiter=level_in=1:level_out=1:limit={lim:.4f}:"
                        f"attack=5:release=60:level=false", nxt], check=True)
        if cur != src and cur.endswith(".tmp.wav"):
            os.remove(cur)
        cur = nxt
    if cur != dst:
        os.replace(cur, dst)
    return dst


# ---------------------------------------------------------------- render
def render_reel(topic, out_mp4, dur=DUR, fps=FPS, workdir=None, seed=11):
    workdir = workdir or os.path.dirname(os.path.abspath(out_mp4))
    os.makedirs(workdir, exist_ok=True)
    stem = os.path.splitext(out_mp4)[0]
    p = build_plan(topic)

    st, sr = synth(dur)
    st, integ, tp = master(st, sr)
    norm = write_wav(stem + ".norm.wav", st, sr)
    raw = norm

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

    p.update(out=out_mp4, frames=nframes, still=stem + "_final.png", anim_pad=2.5,
             audio=dict(codec="aac", lufs_target=-14.0, mastered_lufs=integ,
                        mastered_tp=tp))
    with open(stem + ".reel.layout.json", "w", encoding="utf-8") as f:
        json.dump(p, f, ensure_ascii=False, indent=1)
    for tmp in (raw, norm):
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


def extract_strip(mp4, out_png, step=0.4, cols=5, tile_h=640, label=True):
    """0.4초 간격 프레임 → 격자 스트립(검수용)."""
    import tempfile
    td = tempfile.mkdtemp(prefix="strip_")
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
            d.rectangle([0, 0, 96, 34], fill=(0, 0, 0))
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", default=os.path.join(HERE, "topics.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "output", "tierlist_reel"))
    ap.add_argument("--ids", default="neck_posture")
    ap.add_argument("--dur", type=float, default=DUR)
    ap.add_argument("--handle", default="")
    ap.add_argument("--strip", default="")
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
        print(f"OK {tp['id']:14s} {cost:5.1f}s  {out}  frames={p['frames']}")
        print("  COVER", make_cover(p["still"], os.path.splitext(out)[0] + "_cover_3x4.png"))
        if a.strip:
            sp = a.strip.replace("{id}", tp["id"]) if "{id}" in a.strip else a.strip
            print("  STRIP", extract_strip(out, sp))


if __name__ == "__main__":
    main()
