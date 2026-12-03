"""render_duel — 대결 1편 JSON → 11.5초 9:16 인스타 릴스 MP4 (0토큰·오프라인).

`duels.json` 의 한 항목(포즈 짝 + 정답 + 한 줄 이유)이 1편이 된다. 그림은 `poses.py` 가
절차적으로 그리고, 타임라인·오디오·레이아웃 JSON 은 이 모듈이 만든다.

  0.0 ~ 4.5 s  QUESTION : 두 포즈 카드 팝인 + "WHICH REP / COUNTS?" + "COMMENT A OR B"
  4.5 ~ 7.5 s  PICK     : 카드 디밍 + 3·2·1 카운트다운 + 틱, "LOCK IT IN"
  7.5 ~ 11.5 s REVEAL   : 빨강 링+X / 초록 링+✓ + 정답 명패 + 한 줄 이유 → 루프용 페이드

규격: 1080×1920 · 30 fps · 11.5 s · h264 + AAC 48 kHz 스테레오 · -14 LUFS · 트루피크 ≤ -2 dBTP.
레이아웃은 `*.duel.layout.json` 으로 남겨 `duel_qc.py` 가 같은 값을 검사한다(그리기=검사).

사용:
  python3 avsb/render_duel.py --ids squat_heels --out output/avsb
  python3 avsb/render_duel.py --all --out output/avsb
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
import skia

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import avsb_lib as L                                                # noqa: E402
import poses                                                        # noqa: E402
import pose_bank                                                    # noqa: E402
import poses3d as P3                                               # noqa: E402
from toolpaths import find_tool                                     # noqa: E402

FFMPEG = find_tool("ffmpeg")
FFPROBE = find_tool("ffprobe")

W, H = L.W, L.H
SAFE_UI = L.SAFE_UI
SAFE_34 = L.SAFE_34
DUR, FPS = 11.5, 30
BPM = 120
BEAT = 60.0 / BPM

SCENES = [dict(key="question", t0=0.0, t1=4.5),
          dict(key="pick", t0=4.5, t1=7.5),
          dict(key="reveal", t0=7.5, t1=11.5)]

# ---- 지오메트리 (모두 SAFE_UI 안)
KICK_Y, BANK_Y = 292, 292
TITLE_Y, ACCENT_Y = 396, 496
CHIP_Y, CHIP_H = 540, 64
CARD_Y, CARD_H, CARD_W, CARD_GAP = 636, 570, 424, 28
CARD_X = (64, 64 + CARD_W + CARD_GAP)                    # 64, 516
LABEL_CY = 1246
ANSWER_Y, ANSWER_H = 1296, 118
HINT_Y, LOOP_Y, HANDLE_Y = 1478, 1526, 1580
BAR_Y, BAR_H = 1610, 6

FONT = dict(kicker=("semi", 28, 4.0), bank=("semi", 22, 3.2), title=("display", 96, -1.0),
            chip_n=("semi", 19, 2.0), chip_l=("black", 21, 1.0), chip_t=("semi", 16, 1.0),
            label=("black", 30, 0.8), pill=("black", 34, 0.6), reason=("bold", 33, 0.2),
            hint=("black", 36, 1.2), loop=("semi", 24, 3.0), handle=("semi", 30, 1.2),
            pick=("display", 88, -1.0), count=("display", 150, -2.0))


# ---------------------------------------------------------------- helpers
def clamp(v):
    return 0.0 if v < 0 else 1.0 if v > 1 else v


def ease(p):
    p = clamp(p)
    return 1.0 - (1.0 - p) ** 3


def ease_back(p, s=1.7):
    p = clamp(p)
    p -= 1.0
    return 1.0 + p * p * ((s + 1) * p + s)


def load_duels(path=None):
    path = path or os.path.join(HERE, "duels.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- plan
class Plan:
    """그리기와 QC 가 **같은 좌표**를 쓰도록 텍스트·카드·장면을 한 곳에 모은다."""

    def __init__(self, duel, bank_n, handle):
        self.id = duel["id"]
        self.duel = duel
        self.handle = handle
        self.bank_n = bank_n
        self.texts = []
        self.cards = {}
        self.scenes = [dict(s) for s in SCENES]

    def add(self, role, text, x, y, *, font="bold", size=34, color=L.WHITE, align="left",
            tracking=0.0, container=None, scene="question", vis=None, max_w=None,
            min_size=12, group=None, glow=None):
        if vis is None:
            win = next((sc for sc in self.scenes if sc["key"] == scene), None)
            vis = (win["t0"], win["t1"]) if win else (0.0, DUR)
        if max_w is not None:
            size = L.fit_size(font, text, max_w, size, min_size, tracking)
        truncated = bool(max_w is not None and L.typo.measure(font, size, text, tracking) > max_w + 0.5)
        adv = L.typo.measure(font, size, text, tracking)
        ax = x - (adv / 2 if align == "center" else adv if align == "right" else 0)
        dx0, dy0, dx1, dy1 = L.ink_box(text, font, size, tracking)
        rect = [ax + dx0, y + dy0, ax + dx1, y + dy1]
        el = dict(role=role, text=text, font=font, size=round(size, 1), tracking=tracking,
                  x=ax, y=y, color=list(color), align=align, rect=[round(v, 1) for v in rect],
                  container=list(container or SAFE_UI), scene=scene,
                  vis=[round(float(vis[0]), 3), round(float(vis[1]), 3)], truncated=truncated,
                  group=group, glow=glow)
        self.texts.append(el)
        return el

    def by_role(self, role):
        return [e for e in self.texts if e["role"] == role]

    def to_json(self, out_mp4, stills, audio, pose_info):
        return dict(id=self.id, kind="avsb_duel", out=out_mp4, dur=DUR, fps=FPS,
                    size=[W, H], scenes=self.scenes, safe_ui=list(SAFE_UI), safe_34=list(SAFE_34),
                    cards=self.cards, texts=self.texts, stills=stills, audio=audio,
                    pose=pose_info, handle=self.handle, bank_n=self.bank_n,
                    answer=self.duel["answer"], anim_pad=1.5)


def build_plan(duel, handle, bank_n, *, drop_answer=False):
    p = Plan(duel, bank_n, handle)
    ans = duel["answer"]
    q, pk, rv = (s["key"] for s in SCENES)

    # 카드 기하 (QC·그리기 공용)
    for slot, x in zip(("A", "B"), CARD_X):
        p.cards[slot] = dict(x=x, y=CARD_Y, w=CARD_W, h=CARD_H,
                             pose=duel["slots"][slot]["pose"],
                             variant=duel["slots"][slot]["variant"],
                             label=duel["slots"][slot]["label"],
                             fill=list(poses.card_fill((duel["slots"][slot]["pose"],
                                                        duel["slots"][slot]["variant"]))),
                             verdict=("v" if slot == ans else "x"))

    # ---- 모든 장면 공통
    for sc in (q, pk, rv):
        p.add("kicker", duel["kicker"], SAFE_UI[0], KICK_Y, font="semi",
              size=FONT["kicker"][1], color=L.DIM, tracking=FONT["kicker"][2],
              scene=sc, max_w=548, min_size=20)
        p.add("bank", f"POSE BANK · {bank_n} POSES", SAFE_UI[2], BANK_Y, font="semi",
              size=FONT["bank"][1], color=(120, 124, 132), tracking=FONT["bank"][2],
              align="right", scene=sc, max_w=300, min_size=16)
        for slot in ("A", "B"):
            p.add("label", p.cards[slot]["label"], CARD_X[0 if slot == "A" else 1] + 84,
                  LABEL_CY + 10, font="black", size=FONT["label"][1], tracking=FONT["label"][2],
                  scene=sc, max_w=CARD_W - 96, min_size=20, group=f"label_{slot}")
        p.add("handle", handle, (SAFE_UI[0] + SAFE_UI[2]) / 2, HANDLE_Y, font="semi",
              size=FONT["handle"][1], color=(120, 124, 132), align="center",
              tracking=FONT["handle"][2], scene=sc)

    # ---- 질문
    p.add("title_top", duel["title_top"], SAFE_UI[0], TITLE_Y, font="display",
          size=FONT["title"][1], color=L.WHITE, tracking=FONT["title"][2], scene=q,
          max_w=SAFE_UI[2] - SAFE_UI[0], min_size=56)
    p.add("title_accent", duel["title_accent"], SAFE_UI[0], ACCENT_Y, font="display",
          size=FONT["title"][1], color=L.ORANGE, tracking=FONT["title"][2], scene=q,
          max_w=SAFE_UI[2] - SAFE_UI[0], min_size=56)
    for i, (n, label, t) in enumerate((("01", "QUESTION", "0-4.5s"), ("02", "PICK", "4.5-7.5s"),
                                       ("03", "REVEAL", "7.5-11.5s"))):
        x = SAFE_UI[0] + i * 298
        p.add("chip_n", n, x + 18, CHIP_Y + 26, font="semi", size=FONT["chip_n"][1],
              color=L.ORANGE, tracking=FONT["chip_n"][2], scene=q, max_w=44, min_size=14,
              group=f"chip{i}")
        p.add("chip_l", label, x + 54, CHIP_Y + 28, font="black", size=FONT["chip_l"][1],
              color=L.WHITE, tracking=FONT["chip_l"][2], scene=q, max_w=170, min_size=14,
              group=f"chip{i}")
        p.add("chip_t", t, x + 266, CHIP_Y + 26, font="semi", size=FONT["chip_t"][1],
              color=L.DIM, align="right", tracking=FONT["chip_t"][2], scene=q, max_w=110,
              min_size=12, group=f"chip{i}")
    # A/B 선택 바 (질문·픽 장면에서 정답 바 자리를 채운다 — 빈 공간 0)
    for sc, pill_txt, line_txt in ((q, "YOUR PICK", "A OR B IN THE COMMENTS"),
                                   (pk, "LAST CALL", "REPLY BEFORE THE FLIP")):
        pw = L.typo.measure("black", FONT["pill"][1], pill_txt, 0.6) + 52
        p.add("pick_pill", pill_txt, SAFE_UI[0] + 34 + pw / 2, ANSWER_Y + ANSWER_H / 2 + 12,
              font="black", size=FONT["pill"][1], color=L.ORANGE, align="center", tracking=0.6,
              container=[SAFE_UI[0], ANSWER_Y, SAFE_UI[0] + 34 + pw, ANSWER_Y + ANSWER_H],
              scene=sc, max_w=pw, min_size=20)
        p.add("pick_or", "OR", SAFE_UI[0] + 34 + pw + 96, ANSWER_Y + ANSWER_H / 2 + 8,
              font="black", size=24, color=L.DIM, align="center", tracking=1.0,
              container=[SAFE_UI[0], ANSWER_Y, SAFE_UI[2], ANSWER_Y + ANSWER_H], scene=sc,
              max_w=40, min_size=16)

    p.add("hint", duel.get("hint_question", "COMMENT A OR B BEFORE THE FLIP"), SAFE_UI[0], HINT_Y,
          font="black", size=FONT["hint"][1], color=L.HOT, tracking=FONT["hint"][2], scene=q,
          max_w=SAFE_UI[2] - SAFE_UI[0], min_size=22)

    # ---- 픽
    p.add("pick_title", "LOCK IT IN", SAFE_UI[0], 456, font="display", size=FONT["pick"][1],
          color=L.WHITE, tracking=FONT["pick"][2], scene=pk, max_w=520, min_size=48)
    for i, digit in enumerate(("3", "2", "1")):
        t0 = 4.5 + i
        p.add("count", digit, SAFE_UI[2] - 84, 464, font="display", size=FONT["count"][1],
              color=L.ORANGE, align="center", tracking=FONT["count"][2], scene=pk,
              vis=(t0, t0 + 1.0), max_w=180, min_size=90, group="count")
    for i, (n, label, t) in enumerate((("01", "QUESTION", "0-4.5s"), ("02", "PICK", "4.5-7.5s"),
                                       ("03", "REVEAL", "7.5-11.5s"))):
        x = SAFE_UI[0] + i * 298
        active = i == 1
        p.add("chip_n", n, x + 18, CHIP_Y + 26, font="semi", size=FONT["chip_n"][1],
              color=L.ORANGE if active else (92, 96, 104), tracking=FONT["chip_n"][2],
              scene=pk, max_w=44, min_size=14, group=f"chip{i}")
        p.add("chip_l", label, x + 54, CHIP_Y + 28, font="black", size=FONT["chip_l"][1],
              color=L.WHITE if active else (110, 114, 122), tracking=FONT["chip_l"][2],
              scene=pk, max_w=170, min_size=14, group=f"chip{i}")
        p.add("chip_t", t, x + 266, CHIP_Y + 26, font="semi", size=FONT["chip_t"][1],
              color=L.DIM if active else (92, 96, 104), align="right",
              tracking=FONT["chip_t"][2], scene=pk, max_w=110, min_size=12, group=f"chip{i}")
    p.add("hint", duel.get("hint_pick", "REPLY BEFORE THE FLIP"), SAFE_UI[0], HINT_Y,
          font="black", size=FONT["hint"][1], color=L.HOT, tracking=FONT["hint"][2], scene=pk,
          max_w=SAFE_UI[2] - SAFE_UI[0], min_size=22)

    # ---- 공개
    p.add("title_top", "THE ANSWER", SAFE_UI[0], TITLE_Y, font="display",
          size=min(96, FONT["title"][1]), color=L.WHITE, tracking=FONT["title"][2], scene=rv,
          max_w=SAFE_UI[2] - SAFE_UI[0], min_size=56)
    p.add("title_accent", f"IS {ans}", SAFE_UI[0], ACCENT_Y, font="display",
          size=FONT["title"][1], color=L.GREEN, tracking=FONT["title"][2], scene=rv,
          max_w=SAFE_UI[2] - SAFE_UI[0], min_size=56)
    for i, (n, label, t) in enumerate((("01", "QUESTION", "0-4.5s"), ("02", "PICK", "4.5-7.5s"),
                                       ("03", "REVEAL", "7.5-11.5s"))):
        x = SAFE_UI[0] + i * 298
        active = i == 2
        p.add("chip_n", n, x + 18, CHIP_Y + 26, font="semi", size=FONT["chip_n"][1],
              color=L.ORANGE if active else (92, 96, 104), tracking=FONT["chip_n"][2],
              scene=rv, max_w=44, min_size=14, group=f"chip{i}")
        p.add("chip_l", label, x + 54, CHIP_Y + 28, font="black", size=FONT["chip_l"][1],
              color=L.WHITE if active else (110, 114, 122), tracking=FONT["chip_l"][2],
              scene=rv, max_w=170, min_size=14, group=f"chip{i}")
        p.add("chip_t", t, x + 266, CHIP_Y + 26, font="semi", size=FONT["chip_t"][1],
              color=L.DIM if active else (92, 96, 104), align="right",
              tracking=FONT["chip_t"][2], scene=rv, max_w=110, min_size=12, group=f"chip{i}")
    if not drop_answer:
        pill_w = L.typo.measure("black", FONT["pill"][1], f"ANSWER {ans}", 0.6) + 52
        p.add("pill", f"ANSWER {ans}", SAFE_UI[0] + 34 + pill_w / 2, ANSWER_Y + ANSWER_H / 2 + 12,
              font="black", size=FONT["pill"][1], color=(8, 10, 9), align="center",
              tracking=0.6, container=[SAFE_UI[0], ANSWER_Y, SAFE_UI[0] + 34 + pill_w,
                                       ANSWER_Y + ANSWER_H], scene=rv, max_w=pill_w, min_size=20)
        p.add("reason", duel["reason"], SAFE_UI[0] + 34 + pill_w + 30,
              ANSWER_Y + ANSWER_H / 2 + 11, font="bold", size=FONT["reason"][1], color=L.WHITE,
              tracking=FONT["reason"][2], container=[SAFE_UI[0], ANSWER_Y - 2, SAFE_UI[2],
                                                     ANSWER_Y + ANSWER_H + 2], scene=rv,
              max_w=SAFE_UI[2] - (SAFE_UI[0] + 34 + pill_w + 30) - 26, min_size=22)
    p.add("loop", duel.get("bank_call", "SAME BANK · NEW PAIR EVERY EPISODE"), SAFE_UI[0], LOOP_Y,
          font="semi", size=FONT["loop"][1], color=(148, 152, 160), tracking=FONT["loop"][2],
          scene=rv, max_w=SAFE_UI[2] - SAFE_UI[0], min_size=16)
    return p


# ---------------------------------------------------------------- drawing
def _text(c, el, t, dy=0.0, alpha=255):
    L.typo.draw_text(c, el["text"], el["x"], el["y"] + dy, name=el["font"], size=el["size"],
                     color=tuple(el["color"]), tracking=el["tracking"], align="left",
                     alpha=alpha, glow=el.get("glow"))


def _env(t, vis, fin=0.20, fout=0.18):
    a = clamp((t - vis[0]) / fin)
    b = clamp((vis[1] - t) / fout)
    return min(a, b)


def draw_bg(c, t):
    L.bg(c, W, H, color=L.INK, glow=(30, 31, 36))
    # 아주 옅은 대각 하이라이트 (정지 그림 느낌 방지)
    p = skia.Paint(AntiAlias=True)
    shift = 0.5 + 0.5 * math.sin(t * 0.6)
    p.setShader(skia.GradientShader.MakeLinear(
        [skia.Point(0, H * (0.62 + 0.05 * shift)), skia.Point(W, H * (0.90 + 0.05 * shift))],
        [skia.Color(255, 106, 26, 0), skia.Color(255, 106, 26, 12), skia.Color(255, 106, 26, 0)],
        [0.0, 0.5, 1.0]))
    c.drawRect(skia.Rect.MakeWH(W, H), p)


def draw_card(c, plan, slot, t, phase, alpha=255, scale=1.0, border=None, border_w=3):
    card = plan.cards[slot]
    cx, cy = card["x"] + card["w"] / 2, card["y"] + card["h"] / 2
    c.save()
    c.translate(cx, cy)
    c.scale(scale, scale)
    c.translate(-cx, -cy)
    L.card(c, card["x"], card["y"], card["w"], card["h"], r=26,
           fill=tuple(card.get("fill", L.PAPER)), alpha=alpha)
    if border:
        L.typo.draw_round_rect(c, skia.Rect.MakeXYWH(card["x"], card["y"], card["w"], card["h"]),
                               26, stroke=border, stroke_w=border_w, alpha=alpha)
    c.restore()


def draw_poses(c, plan, alpha=255):
    a = (plan.cards["A"]["pose"], plan.cards["A"]["variant"])
    b = (plan.cards["B"]["pose"], plan.cards["B"]["variant"])
    poses.draw_pair(c, a, b, box=(CARD_X[0], CARD_Y, CARD_W * 2 + CARD_GAP, CARD_H),
                    gap=CARD_GAP, pad=18, alpha=alpha)


def draw_question(c, p, t):
    # 선택 바 (정답 바 자리)
    kb = ease(clamp((t - 0.92) / 0.28))
    if kb > 0:
        pw = L.typo.measure("black", FONT["pill"][1], "YOUR PICK", 0.6) + 52
        L.card(c, SAFE_UI[0], ANSWER_Y, SAFE_UI[2] - SAFE_UI[0], ANSWER_H, r=24,
               fill=L.CARD2, stroke=L.LINE, sw=2, alpha=int(255 * kb))
        L.typo.draw_round_rect(c, skia.Rect.MakeXYWH(SAFE_UI[0], ANSWER_Y, 8, ANSWER_H), 4,
                               fill=L.ORANGE, alpha=int(255 * kb))
        L.typo.draw_pill(c, SAFE_UI[0] + 34 + pw / 2, ANSWER_Y + ANSWER_H / 2, "YOUR PICK",
                         size=FONT["pill"][1], pad=26, h=74, fill=(34, 36, 42), txt=L.HOT,
                         alpha=int(255 * kb))
        for i, slot in enumerate(("A", "B")):
            L.plate(c, SAFE_UI[0] + 34 + pw + 148 + i * 84, ANSWER_Y + ANSWER_H / 2, 56, slot,
                    fill=(238, 238, 240), r=12, alpha=int(255 * kb))

    a_kick = _env(t, (0.0, 4.5), 0.24, 0.20)
    a_title = _env(t, (0.05, 4.78), 0.34, 0.10)     # 컷 순간까지 타이틀 유지(빈 프레임 0)
    for el in p.texts:
        if el["scene"] != "question":
            continue
        role = el["role"]
        if role == "kicker":
            _text(c, el, t, dy=(1 - a_kick) * 12, alpha=int(255 * a_kick))
        elif role == "bank":
            _text(c, el, t, dy=(1 - a_kick) * 12, alpha=int(190 * a_kick))
        elif role in ("title_top", "title_accent"):
            k = ease(a_title)
            _text(c, el, t, dy=(1 - k) * -22, alpha=int(255 * k))
        elif role.startswith("chip"):
            k = ease(clamp((t - 0.30) / 0.28))
            _text(c, el, t, dy=(1 - k) * 10, alpha=int(235 * k))
        elif role == "label":
            k = ease(clamp((t - 0.60) / 0.26))
            _text(c, el, t, dy=(1 - k) * 14, alpha=int(255 * k))
        elif role in ("pick_pill", "pick_text", "pick_or"):
            k = ease(clamp((t - 0.95) / 0.26))
            _text(c, el, t, dy=(1 - k) * 8, alpha=int(255 * k))
        elif role == "hint":
            k = ease(clamp((t - 3.55) / 0.30))
            pulse = 0.5 + 0.5 * math.sin((t - 3.55) * 15.0)
            _text(c, el, t, dy=(1 - k) * 12, alpha=int((190 + 65 * pulse) * k))
        elif role == "handle":
            _text(c, el, t, alpha=150)

    # 카드 팝인
    for i, slot in enumerate(("A", "B")):
        p0 = 0.18 + i * 0.10
        k = clamp((t - p0) / 0.34)
        sc = 0.90 + 0.10 * ease_back(k)
        draw_card(c, p, slot, t, "q", alpha=int(255 * ease(k)), scale=sc, border=L.LINE, border_w=2)
    pose_a = ease(clamp((t - 0.22) / 0.34))          # 카드와 함께 떠야 포즈만 남지 않는다
    draw_poses(c, p, alpha=int(255 * pose_a))

    # A/B 명패
    for i, slot in enumerate(("A", "B")):
        k = ease(clamp((t - 0.60 - i * 0.06) / 0.24))
        x = CARD_X[i] + 46
        L.plate(c, x, LABEL_CY, 52, slot, fill=(238, 238, 240), r=12, alpha=int(255 * k))
    # 카드 하단 얇은 바 (라벨과 카드 연결)
    for i, slot in enumerate(("A", "B")):
        k = ease(clamp((t - 0.60) / 0.24))
        L.typo.draw_round_rect(c, skia.Rect.MakeXYWH(CARD_X[i] + 84, LABEL_CY - 34,
                                                     CARD_W - 96, 3), 2,
                               fill=(70, 72, 78), alpha=int(255 * k))


def draw_pick(c, p, t):
    # 선택 바 (픽: 남은 시간이 줄어드는 필)
    kb = ease(clamp((t - 4.5) / 0.22))
    if kb > 0:
        pw = L.typo.measure("black", FONT["pill"][1], "LAST CALL", 0.6) + 52
        L.card(c, SAFE_UI[0], ANSWER_Y, SAFE_UI[2] - SAFE_UI[0], ANSWER_H, r=24,
               fill=L.CARD2, stroke=L.ORANGE, sw=3, alpha=int(255 * kb))
        L.typo.draw_round_rect(c, skia.Rect.MakeXYWH(SAFE_UI[0], ANSWER_Y, 8, ANSWER_H), 4,
                               fill=L.ORANGE, alpha=int(255 * kb))
        L.typo.draw_pill(c, SAFE_UI[0] + 34 + pw / 2, ANSWER_Y + ANSWER_H / 2, "LAST CALL",
                         size=FONT["pill"][1], pad=26, h=74, fill=(34, 36, 42), txt=L.HOT,
                         alpha=int(255 * kb))
        left = clamp((7.5 - t) / 3.0)
        L.typo.draw_round_rect(c, skia.Rect.MakeXYWH(SAFE_UI[0] + 34 + pw + 240,
                                                     ANSWER_Y + ANSWER_H / 2 - 6,
                                                     (SAFE_UI[2] - SAFE_UI[0] - 34 - pw - 290) * left,
                                                     12), 6, fill=L.ORANGE, alpha=int(230 * kb))
        for i, slot in enumerate(("A", "B")):
            beat = 0.5 + 0.5 * math.sin((t - 4.5) * 2 * math.pi * 2.0 - i * 0.7)
            L.plate(c, SAFE_UI[0] + 34 + pw + 148 + i * 84, ANSWER_Y + ANSWER_H / 2, 56, slot,
                    fill=(238, 238, 240), r=12, alpha=int((190 + 65 * beat) * kb))

    a = _env(t, (4.5, 7.5), 0.22, 0.16)
    for el in p.texts:
        if el["scene"] != "pick":
            continue
        role = el["role"]
        if role == "kicker":
            _text(c, el, t, alpha=int(220 * a))
        elif role == "bank":
            _text(c, el, t, alpha=int(150 * a))
        elif role == "pick_title":
            k = ease(clamp((t - 4.5) / 0.22))
            _text(c, el, t, dy=(1 - k) * -18, alpha=255)      # 컷과 동시에 100% — 비는 프레임 없음
        elif role == "count":
            k = _env(t, tuple(el["vis"]), 0.10, 0.16)
            sc = ease_back(clamp((t - el["vis"][0]) / 0.18))
            c.save()
            c.translate(el["x"], 400)
            c.scale(0.82 + 0.18 * sc, 0.82 + 0.18 * sc)
            c.translate(-el["x"], -400)
            _text(c, el, t, alpha=int(255 * k))
            c.restore()
        elif role.startswith("chip"):
            _text(c, el, t, alpha=int(230 * a))
        elif role == "label":
            _text(c, el, t, alpha=int(255 * a))
        elif role in ("pick_pill", "pick_text", "pick_or"):
            k = ease(clamp((t - 4.55) / 0.24))
            _text(c, el, t, dy=(1 - k) * 8, alpha=int(255 * k))
        elif role == "hint":
            k = ease(clamp((t - 4.60) / 0.30))
            _text(c, el, t, alpha=int(230 * k))
        elif role == "handle":
            _text(c, el, t, alpha=140)

    # 카드: 디밍 + 맥박 테두리
    for i, slot in enumerate(("A", "B")):
        beat = 0.5 + 0.5 * math.sin((t - 4.5) * 2 * math.pi * 2.0 - i * 0.7)
        draw_card(c, p, slot, t, "p", alpha=255, scale=1.0)
    draw_poses(c, p, alpha=255)
    # 어둡게 덮기
    for i, slot in enumerate(("A", "B")):
        card = p.cards[slot]
        beat = 0.5 + 0.5 * math.sin((t - 4.5) * 2 * math.pi * 2.0 - i * 0.7)
        L.card(c, card["x"], card["y"], card["w"], card["h"], r=26, fill=(12, 12, 14),
               alpha=int(96 + 26 * beat))
        L.typo.draw_round_rect(c, skia.Rect.MakeXYWH(card["x"], card["y"], card["w"], card["h"]),
                               26, stroke=L.ORANGE, stroke_w=3 + 2 * beat,
                               alpha=int(120 + 90 * beat))
    for i, slot in enumerate(("A", "B")):
        k = ease(clamp((t - 4.5) / 0.22))
        L.plate(c, CARD_X[i] + 46, LABEL_CY, 52, slot, fill=(238, 238, 240), r=12,
                alpha=int(255 * k))
    # 카운트다운 링
    for i, digit in enumerate(("3", "2", "1")):
        t0 = 4.5 + i
        if not (t0 <= t < t0 + 1.0):
            continue
        k = clamp((t - t0) / 1.0)
        cx, cy = SAFE_UI[2] - 84, 400
        L.ring(c, cx, cy, 84, L.ORANGE, 5, alpha=int(120 * (1 - k)))
        arc = skia.Path()
        arc.addArc(skia.Rect.MakeLTRB(cx - 84, cy - 84, cx + 84, cy + 84), -90, 360 * (1 - k))
        c.drawPath(arc, L.alpha_paint(L.ORANGE, 235))
    # 진행 바
    draw_progress(c, t)


def draw_reveal(c, p, t):
    ans = p.duel["answer"]
    loser = "A" if ans == "B" else "B"
    a = _env(t, (7.5, DUR + 1.0), 0.22, 0.2)
    # 정답 바 배경을 텍스트보다 먼저 깔아야 이유 문장이 가려지지 않는다
    pill_w0 = L.typo.measure("black", FONT["pill"][1], f"ANSWER {ans}", 0.6) + 52
    if p.by_role("pill"):
        kb = ease(clamp((t - 7.62) / 0.24))
        L.card(c, SAFE_UI[0], ANSWER_Y, SAFE_UI[2] - SAFE_UI[0], ANSWER_H, r=24,
               fill=L.CARD2, stroke=L.GREEN, sw=3, alpha=int(255 * kb))
    for el in p.texts:
        if el["scene"] != "reveal":
            continue
        role = el["role"]
        if role == "kicker":
            _text(c, el, t, alpha=int(210 * a))
        elif role == "bank":
            _text(c, el, t, alpha=int(150 * a))
        elif role == "title_top":
            k = ease(clamp((t - 7.5) / 0.24))
            _text(c, el, t, dy=(1 - k) * -16, alpha=255)      # 컷과 동시에 100%
        elif role == "title_accent":
            k = ease_back(clamp((t - 7.5) / 0.30))
            c.save()
            c.translate(el["x"], ACCENT_Y - 26)
            c.scale(0.88 + 0.12 * k, 0.88 + 0.12 * k)
            c.translate(-el["x"], -(ACCENT_Y - 26))
            _text(c, el, t, alpha=int(255 * clamp(k)))
            c.restore()
        elif role.startswith("chip"):
            _text(c, el, t, alpha=int(220 * a))
        elif role == "label":
            _text(c, el, t, alpha=int(255 * a))
        elif role == "pill":
            k = ease_back(clamp((t - 7.66) / 0.26))
            c.save()
            c.translate(0, (1 - k) * 18)
            _text(c, el, t, alpha=int(255 * clamp((t - 7.66) / 0.16)))
            c.restore()
        elif role == "reason":
            k = ease(clamp((t - 7.78) / 0.24))
            _text(c, el, t, dy=(1 - k) * 10, alpha=int(255 * k))
        elif role == "loop":
            k = ease(clamp((t - 8.10) / 0.28))
            _text(c, el, t, dy=(1 - k) * 10, alpha=int(200 * k))
        elif role == "handle":
            _text(c, el, t, alpha=140)

    # 카드: 승자 확대 + 초록 / 패자 디밍 + 빨강
    for i, slot in enumerate(("A", "B")):
        win = slot == ans
        k = ease_back(clamp((t - 7.52) / 0.30))
        sc = (1.0 + 0.030 * k) if win else (1.0 - 0.012 * k)
        draw_card(c, p, slot, t, "r", alpha=255, scale=sc,
                  border=(L.GREEN if win else L.RED), border_w=(7 if win else 4))
    draw_poses(c, p, alpha=255)
    # 패자 어둡게
    card = p.cards[loser]
    k = clamp((t - 7.62) / 0.24)
    L.card(c, card["x"], card["y"], card["w"], card["h"], r=26, fill=(12, 12, 14),
           alpha=int(120 * k))
    # 판정 배지
    for i, slot in enumerate(("A", "B")):
        card = p.cards[slot]
        k = ease_back(clamp((t - 7.66 - i * 0.06) / 0.26))
        r = 0.0 + 26 * k
        if r > 1:
            L.verdict_badge(c, card["x"] + 48, card["y"] + 48, r, "v" if slot == ans else "x")
        L.plate(c, CARD_X[i] + 46, LABEL_CY, 52, slot, fill=(238, 238, 240), r=12, alpha=255)
    # 정답 명패
    if p.by_role("pill"):
        k = ease(clamp((t - 7.66) / 0.24))
        L.typo.draw_pill(c, SAFE_UI[0] + 34 + pill_w0 / 2, ANSWER_Y + ANSWER_H / 2, f"ANSWER {ans}",
                         size=FONT["pill"][1], pad=26, h=74, fill=L.GREEN, txt=(6, 20, 12),
                         alpha=int(255 * k))
    draw_progress(c, t)


def draw_progress(c, t):
    k = clamp(t / DUR)
    y = BAR_Y
    L.typo.draw_round_rect(c, skia.Rect.MakeXYWH(SAFE_UI[0], y, SAFE_UI[2] - SAFE_UI[0], BAR_H),
                           BAR_H / 2, fill=(44, 46, 52))
    L.typo.draw_round_rect(c, skia.Rect.MakeXYWH(SAFE_UI[0], y, (SAFE_UI[2] - SAFE_UI[0]) * k,
                                                 BAR_H), BAR_H / 2, fill=L.ORANGE)


def draw_frame(c, p, t):
    draw_bg(c, t)
    # 0.4px/frame 수준의 미세 드리프트 — 정지 그림이 아니라 "살아 있는 화면"으로 만든다
    drift_x = 2.6 * math.sin(t * 0.62)
    drift_y = 1.8 * math.cos(t * 0.47)
    zoom = 1.0
    if 4.5 <= t < 7.5:
        zoom = 1.0 + 0.012 * (t - 4.5) / 3.0
    c.save()
    c.clipRect(skia.Rect.MakeLTRB(*SAFE_UI))       # 드리프트가 세이프 밖으로 새지 않게
    c.translate(W / 2 + drift_x, H / 2 + drift_y)
    c.scale(zoom, zoom)
    c.translate(-W / 2, -H / 2)
    if t < 4.5:
        draw_question(c, p, t)
    elif t < 7.5:
        draw_pick(c, p, t)
    else:
        draw_reveal(c, p, t)
    c.restore()
    # 루프 마무리: 마지막 0.5초 어둡게
    if t > DUR - 0.55:
        a = clamp((t - (DUR - 0.55)) / 0.55)
        c.drawRect(skia.Rect.MakeWH(W, H), L.alpha_paint((8, 8, 9), int(255 * a ** 1.4)))


# ---------------------------------------------------------------- audio
def synth(dur=DUR, sr=48000):
    """드라이 사운드: 킥·햇·클랩·틱·카운트 틱·임팩트·정답 차임 (리버브 없음)."""
    rng = np.random.default_rng(7)
    n = int(dur * sr)
    buf = np.zeros(n + sr // 2)

    def place(sig, at, gain=1.0):
        i = int(at * sr)
        if i < 0 or i >= len(buf):
            return
        m = min(len(sig), len(buf) - i)
        buf[i:i + m] += sig[:m] * gain

    def kick(f0=118.0, f1=44.0, dec=11.0, click=0.20):
        tt = np.arange(int(0.26 * sr)) / sr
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
        return s * np.exp(-tt * 42) * (1 + 0.4 * np.exp(-tt * 220)) * 1.2

    def tick(freq, dec=55.0, gain=0.7):
        tt = np.arange(int(0.06 * sr)) / sr
        s = np.sin(2 * np.pi * freq * tt) * np.exp(-tt * dec)
        nz = np.diff(np.concatenate([[0.0], rng.normal(0, 1, tt.size)])) * np.exp(-tt * 170) * 0.4
        return (s + nz) * gain

    def impact():
        tt = np.arange(int(0.5 * sr)) / sr
        f = 34 + 96 * np.exp(-tt * 13)
        body = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-tt * 7.5)
        nz = np.diff(np.concatenate([[0.0], rng.normal(0, 1, tt.size)])) * np.exp(-tt * 42) * 0.5
        return body * 0.9 + nz

    def riser(dur_=0.55):
        tt = np.arange(int(dur_ * sr)) / sr
        f = 180 * np.exp(tt / dur_ * 2.3)
        s = np.sin(2 * np.pi * np.cumsum(f) / sr) * 0.26
        nz = np.diff(np.concatenate([[0.0], rng.normal(0, 1, tt.size)])) * 0.20
        return (s + nz) * (tt / dur_) ** 2

    def chime(base=660.0):
        out = np.zeros(int(0.9 * sr))
        for i, (ratio, g) in enumerate(((1.0, 0.55), (1.5, 0.35), (2.0, 0.22))):
            tt = np.arange(int(0.9 * sr)) / sr
            out += np.sin(2 * np.pi * base * ratio * tt) * np.exp(-tt * (5.5 + i * 2)) * g
        return out

    # 120 BPM 그리드
    for i in range(int(round(dur / BEAT))):
        at = i * BEAT
        down = i % 4 == 0
        place(kick(), at, 0.52 if down else 0.34)
        if i % 4 in (1, 3):
            place(clap(), at, 0.16)
    for k in range(int(round(dur / 0.25))):
        place(hat(), k * 0.25, 0.18 if k % 2 else 0.10)
    # 카드 팝 / 라벨 착지
    for at, f in ((0.18, 880), (0.28, 980), (0.60, 1180), (0.72, 1260), (0.84, 1320)):
        place(tick(f, gain=0.5), at, 0.42)
    # 카운트다운: 3·2·1 (음정 상승) + 마지막 라이저
    for i, at in enumerate((4.5, 5.5, 6.5)):
        place(tick(760 + i * 150, dec=42, gain=0.85), at, 0.62)
        place(kick(104, 40, 14), at, 0.34)
    place(riser(0.52), 6.96, 0.42)
    # 공개: 임팩트 + 차임
    place(impact(), 7.5, 0.95)
    place(chime(700.0), 7.52, 0.5)
    place(tick(1400, gain=0.5), 7.66, 0.34)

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


def limit_tp(st, sr, ceiling_db=-2.0, look_ms=3.0, os_=4):
    ceil = 10 ** (ceiling_db / 20)
    from numpy.lib.stride_tricks import sliding_window_view
    peak = np.abs(st).max()
    if peak <= ceil:
        return st
    win = max(1, int(sr * look_ms / 1000))
    env = np.abs(st).max(axis=1)
    pad = np.pad(env, (win, win), mode="edge")
    env = sliding_window_view(pad, win * 2 + 1).max(axis=1)
    gain = np.minimum(1.0, ceil / np.maximum(env, 1e-9))
    # 부드럽게
    k = int(sr * 0.004) or 1
    kern = np.ones(k) / k
    gain = np.convolve(gain, kern, mode="same")
    return st * gain[:, None]


def master(st, sr, target=-14.0, ceiling_db=-3.0, iters=8, tmp_prefix=None):
    base = st / max(np.abs(st).max(), 1e-9)
    g, y, integ, tp = 1.0, st, None, None
    for i in range(iters):
        y = limit_tp(base * g, sr, ceiling_db)
        path = f"{tmp_prefix}{i}.wav"
        write_wav(path, y, sr)
        integ, tp = measure_lufs(path)
        os.remove(path)
        if integ is None:
            break
        err = target - integ
        if abs(err) < 0.12:
            break
        g *= 10 ** (err / 20)
    return y, integ, tp


def master_for_aac(st, sr, workdir, target=-14.0, aac_tp_limit=-2.2, rounds=4):
    """AAC 인코딩 뒤 실측 트루피크까지 맞춘다(인코딩 오버슈트 보정)."""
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
    c.clear(skia.Color(8, 8, 9))
    draw_frame(c, p, t)
    surf.makeImageSnapshot().save(path, skia.kPNG)
    return path


def render_duel(duel, out_mp4, *, handle=None, bank_n=None, workdir=None, seed=11,
                static=False):
    workdir = workdir or os.path.dirname(os.path.abspath(out_mp4))
    os.makedirs(workdir, exist_ok=True)
    stem = os.path.splitext(out_mp4)[0]
    data = load_duels()
    handle = handle or data["handle"]
    bank_n = bank_n or (P3.pose_count() or pose_bank.pose_count())
    p = build_plan(duel, handle, bank_n)

    st, sr = synth(DUR)
    st, integ, tp, aac_tp, ceiling = master_for_aac(st, sr, workdir)
    norm = write_wav(stem + ".norm.wav", st, sr)

    nframes = int(round(DUR * FPS))
    rng = np.random.default_rng(seed)
    grain = L.grain_frames(seed, 12)

    cmd = [FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", norm,
           "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart",
           "-shortest", out_mp4]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    surf = skia.Surface(W, H)
    for i in range(nframes):
        t = i / FPS
        c = surf.getCanvas()
        c.clear(skia.Color(8, 8, 9))
        draw_frame(c, p, 0.0 if static else t)
        rgb = L.snapshot_rgb(surf).astype(np.int16) + grain[i % len(grain)]
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        proc.stdin.write(rgb.tobytes())
        if i == nframes - 1:
            L.image_from_rgb(rgb).save(stem + "_final.png", skia.kPNG)
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg encode failed")

    settles = {"question": 3.95, "pick": 6.20, "reveal": 10.35}
    stills = {k: render_still(p, tv, f"{stem}_settle_{k}.png") for k, tv in settles.items()}
    pose_info = {slot: dict(pose=c["pose"], variant=c["variant"], label=c["label"])
                 for slot, c in p.cards.items()}
    audio = dict(codec="aac", lufs_target=-14.0, mastered_lufs=integ, mastered_tp=tp,
                 aac_true_peak=aac_tp, limiter_ceiling_db=ceiling, bpm=BPM, beat_s=BEAT)
    layout = p.to_json(out_mp4, stills, audio, pose_info)
    with open(stem + ".duel.layout.json", "w", encoding="utf-8") as f:
        json.dump(layout, f, ensure_ascii=False, indent=1)
    try:
        os.remove(norm)
    except OSError:
        pass
    return layout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", default=os.path.join(HERE, "duels.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "output", "avsb"))
    ap.add_argument("--ids", default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--handle", default="")
    ap.add_argument("--static", action="store_true", help="음성 대조군: 움직임 없는 1프레임 고정")
    a = ap.parse_args()

    data = load_duels(a.queue)
    duels = data["duels"]
    want = [s for s in a.ids.split(",") if s]
    if want:
        duels = [d for d in duels if d["id"] in want]
    elif a.all:
        pass
    else:
        duels = duels[:1]
    if a.limit:
        duels = duels[:a.limit]
    os.makedirs(a.out, exist_ok=True)
    bank_n = P3.pose_count() or pose_bank.pose_count()
    for d in duels:
        out = os.path.join(a.out, f"avsb_{d['id']}.mp4")
        t0 = __import__("time").time()
        layout = render_duel(d, out, handle=a.handle or data["handle"], bank_n=bank_n,
                             static=a.static)
        print(f"OK {d['id']:16s} {__import__('time').time() - t0:5.1f}s  {out}  "
              f"frames={layout['texts'] and int(round(DUR * FPS))} dur={DUR}s "
              f"audio={layout['audio']['aac_true_peak']}dBTP")


if __name__ == "__main__":
    main()
