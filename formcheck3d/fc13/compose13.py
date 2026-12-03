"""compose13 — 13번 카프 레이즈 검수 시트 + 카드.

    python3 fc13/compose13.py
    → /workspace/downloads/formcheck_13_calf_raise.png        4400×2600
    → /workspace/downloads/formcheck_13_calf_raise_card.png   1080×1920

수치는 specs_13.json(솔버)과 **렌더 매니페스트**(메시 실측 · QC)에서만 읽는다.
"""
import json
import os
import shutil

from PIL import Image, ImageDraw, ImageFont

HERE = "/workspace/work/avsb/fc13"
FB = "/workspace/work/avsb/fc03/NotoSansKR-Bold.otf"
FR = "/workspace/work/avsb/fc03/NotoSansKR-Regular.otf"

BG = (11, 12, 14)
PANEL = (17, 19, 23)
LINE = (46, 49, 58)
WHITE = (234, 237, 243)
GRAY = (152, 158, 170)
DIM = (110, 118, 132)
GREEN = (86, 220, 140)
AMBER = (240, 178, 74)
RED = (238, 96, 80)
CYAN = (80, 210, 235)

OUT_SHEET = "/workspace/downloads/formcheck_13_calf_raise.png"
OUT_CARD = "/workspace/downloads/formcheck_13_calf_raise_card.png"


def f(sz, bold=True):
    return ImageFont.truetype(FB if bold else FR, sz)


def text(d, xy, s, size, col=WHITE, bold=True, anchor="la"):
    d.text(xy, s, font=f(size, bold), fill=col, anchor=anchor)


def rrect(d, box, r, fill=None, outline=None, width=2):
    d.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=width)


def put(canvas, path, box, fill=False, margin=4, ybias=0.5, crop=None):
    im = Image.open(path).convert("RGBA")
    if crop:
        im = im.crop(crop)
    x0, y0, x1, y1 = box
    if fill:
        bw, bh = (x1 - x0), (y1 - y0)
        ar_t, ar_s = bw / bh, im.width / im.height
        if ar_s > ar_t:
            nw = int(im.height * ar_t)
            im = im.crop(((im.width - nw) // 2, 0, (im.width - nw) // 2 + nw, im.height))
        else:
            nh = int(im.width / ar_t)
            yo = int((im.height - nh) * ybias)
            im = im.crop((0, yo, im.width, yo + nh))
        canvas.alpha_composite(im.resize((bw, bh), Image.LANCZOS), (x0, y0))
        return
    sc = min((x1 - x0 - 2 * margin) / im.width, (y1 - y0 - 2 * margin) / im.height)
    im = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), Image.LANCZOS)
    canvas.alpha_composite(im, (int(x0 + (x1 - x0 - im.width) / 2), int(y0 + (y1 - y0 - im.height) / 2)))


def last(tag, variant):
    path = f"{HERE}/_manifest_{variant}.jsonl"
    hit = None
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("tag") == tag:
                hit = r
    return hit


SPECS = json.load(open(f"{HERE}/specs_13.json"))
A, B = SPECS["13A"], SPECS["13B"]
QA, QB = A["measured"], B["measured"]
RA, RB = last("side", "13A"), last("side", "13B")
FA, FB_ = last("foot", "13A"), last("foot", "13B")


def mesh_of(rec, key, default=0.0):
    return ((rec or {}).get("mesh") or {}).get(key, default)


def qc_of(rec):
    return (rec or {}).get("qc") or {}


HA = mesh_of(FA, "heel_lift_mm", 0.0)
HB = mesh_of(FB_, "heel_lift_mm", 0.0)
TA = mesh_of(FA, "toe_gap_mm", 0.0)
TB = mesh_of(FB_, "toe_gap_mm", 0.0)
QCA, QCB = qc_of(RA), qc_of(RB)

# ================================================================== 시트
W, H = 4400, 2600
canvas = Image.new("RGBA", (W, H), BG + (255,))
d = ImageDraw.Draw(canvas)

text(d, (64, 28), "13 / 35 · STANDING CALF RAISE", 34, DIM)
text(d, (64, 72), "카프 레이즈 — 가동범위 부족  vs  끝 범위", 62, WHITE)
text(d, (64, 168), "무릎·몸통·발 위치·카메라를 같게 두고 발목 폄 각만 바꾼다 — "
                   "A 는 끝 범위에 못 미치고, B 는 발끝까지 밀어 뒤꿈치가 선다.", 25, GRAY, False)
rrect(d, (3460, 38, 4336, 104), 14, fill=(22, 38, 28), outline=(48, 96, 66), width=2)
text(d, (3898, 71), "13 · A/B 단일변수", 29, GREEN, True, "mm")
text(d, (4336, 128), "@formcheck.ink · A vs B 해부 마네킹", 23, DIM, False, "ra")
text(d, (4336, 162), "2026-12-03 · v1 (발목 폄 · 뒤꿈치 여유를 메시로 실측)", 21, DIM, False, "ra")

PW, PH = 1032, 940
PANELS = [
    ("13A_side", "A · PARTIAL ROM", "발목 폄 %.1f° · 뒤꿈치 %+.0f mm" % (QA["plantar_deg"], HA), RED),
    ("13A_foot", "A · 발 1:1", "뒤꿈치 여유 %+.0f mm — 끝 범위에 못 미친다" % HA, RED),
    ("13B_side", "B · FULL ROM", "발목 폄 %.1f° · 뒤꿈치 %+.0f mm" % (QB["plantar_deg"], HB), GREEN),
    ("13B_foot", "B · 발 1:1", "발끝까지 밀어 뒤꿈치가 %+.0f mm 선다" % HB, GREEN),
]
for i, (tag, cap, sub, col) in enumerate(PANELS):
    x = 64 + i * (PW + 24)
    y = 228
    rrect(d, (x - 6, y - 6, x + PW + 6, y + PH + 6), 16, fill=PANEL)
    src = f"{HERE}/shots/{tag}.png"
    put(canvas, src, (x, y, x + PW, y + PH - 92), fill=False, margin=2)
    text(d, (x + 12, y + PH - 84), cap, 30, col)
    text(d, (x + 12, y + PH - 48), sub, 20, GRAY, False)

RY = 1236


def section(xx, yy, w, title, col=WHITE, sz=30):
    text(d, (xx, yy), title, sz, col)
    d.line([(xx, yy + 42), (xx + w, yy + 42)], fill=LINE, width=2)
    return yy + 58


def rows(xx, yy, w, items, rh=44, fs=22, vs=25, sub_fs=17, sub_gap=26):
    for lab, val, col, sub in items:
        text(d, (xx, yy), lab, fs, GRAY, False)
        text(d, (xx + w, yy), val, vs, col, True, "ra")
        yy += rh
        if sub:
            text(d, (xx, yy - 8), sub, sub_fs, DIM, False)
            yy += sub_gap
    return yy


C1, CW = 64, 2100
y = section(C1, RY, CW, "A/B 단일변수 — 발목 폄 하나만 바뀐다")
y = rows(C1, y, CW, [
    ("발목 폄 각", "A %.1f°   ·   B %.1f°" % (QA["plantar_deg"], QB["plantar_deg"]), GREEN,
     "카탈로그 A 4~8° · B 38~45° — 이 편의 단일 변수(발목만 폄다)"),
    ("뒤꿈치 여유", "A %+.0f mm   ·   B %+.0f mm" % (HA, HB), GREEN,
     "발끝은 바닥, 뒤꿈치는 %+.0f mm 차이 — 카프 레이즈의 증거(발 1:1 컷)" % (HB - HA)),
    ("발끝 접지", "A %+.1f mm   ·   B %+.1f mm" % (TA, TB), WHITE,
     "발가락 sole 이 바닥에 평평 — 두 편 같은 발 위치(고정)"),
    ("무릎 · 몸통", "A %.1f°·%.1f°   ·   B %.1f°·%.1f°" % (QA["knee_flexion"], QA["torso"],
                                                          QB["knee_flexion"], QB["torso"]), WHITE,
     "무릎은 편 상태(비복근) · 몸통 수직 — 반동 없음(고정)"),
], rh=44, fs=22, vs=25)

C2 = 2232
y2 = section(C2, RY, W - 64 - C2, "실측 · QC", CYAN)
y2 = rows(C2, y2, W - 64 - C2, [
    ("발목 폄(실측)", "B %.1f°" % QB["plantar_deg"], GREEN, "발 sole 기울기 = 뒤꿈치–발허리 선"),
    ("뒤꿈치 여유(메시)", "A %+.0f · B %+.0f mm" % (HA, HB), GREEN,
     "렌더 메시 발뒤꿈치 살 최저점 — 카탈로그 B 50~70 mm 와 같은 정의(아래 여유)"),
    ("발허리 높이(참고)", "A %+.0f · B %+.0f mm" % (mesh_of(FA, "ball_gap_mm"), mesh_of(FB_, "ball_gap_mm")), WHITE,
     "발끝으로 딛으면 발허리는 뜬다 — Seedman 'tips and base of the toes'"),
    ("QC", "A %s · B %s" % (QCA.get("verdict", "?"), QCB.get("verdict", "?")), GREEN,
     "렌더 메시 %d항목(qc.calf_checks) — 발목 폄·뒤꿈치·발끝·무릎·몸통" % len(QCB.get("checks", []))),
], rh=44, fs=22, vs=25)

text(d, (64, 1690), "스펙 근거 — 왜 '끝 범위'인가", 24, WHITE)
text(d, (64, 1726), "· 카탈로그 13 calf_raise: 발 앞부분(발끝·발허리 앞)으로 딛고 뒤꿈치를 끝까지 내렸다 올린다.", 19, DIM, False)
text(d, (64, 1752), "· Physiopedia MMT plantarflexion: 40° 안팎의 발목 폄이 정상 가동범위 — A 6° 는 그 절반에도 못 미친다.", 19, DIM, False)
text(d, (64, 1778), "· 부분 가동범위는 비복근·가자미근이 짧은 길이에서만 부하를 받아, 힘-길이 곡선의 끝 구간을 쓰지 못한다.", 19, DIM, False)
text(d, (64, 1804), "· 뒤꿈치는 화면에서 가장 큰 증거 — 같은 카메라로 발 1:1 컷을 나란히 둔다(아래·오른쪽).", 19, DIM, False)

BY = 1874
text(d, (64, BY), "체크 — 이 자세에서 실제로 볼 것", 30, WHITE)
d.line([(64, BY + 42), (2164, BY + 42)], fill=LINE, width=2)
CHECKS = [
    "발 앞부분을 지지면에 두고 뒤꿈치는 아래로 (발판·계단 끝을 쓰면 더 깊다)",
    "발끝을 끝까지 밀어 뒤꿈치를 최대로 올린 뒤 1초 정지",
    "무릎은 편 채로(비복근) — 굽히면 가자미근 카프 레이즈",
    "몸통은 수직, 반동·발목 흔들림 없이",
]
for i, s in enumerate(CHECKS):
    text(d, (68, BY + 62 + i * 34), "· " + s, 21, GRAY, False)

text(d, (64, 2124), "발목 폄 — 어떻게 쟀나", 26, WHITE)
d.line([(64, 2162), (2164, 2162)], fill=LINE, width=2)
text(d, (64, 2178), "발바닥 sole 모델의 뒤꿈치점 → 발허리점 선이 지면과 이루는 각. 뒤꿈치 여유는 렌더 메시의 뒤꿈치 살 최저점 z.", 19, GRAY, False)
text(d, (64, 2210), "A %.1f° · 뒤꿈치 %+.0f mm    ·    B %.1f° · 뒤꿈치 %+.0f mm" % (
    QA["plantar_deg"], HA, QB["plantar_deg"], HB), 21, GREEN)

text(d, (4336, 2300), "formcheck.ink · 13 · 공용 모듈(pose_v4 · skeleton.ground · qc.calf_checks)", 19, DIM, False, "ra")
canvas.convert("RGB").save(OUT_SHEET, quality=95)
print("SAVED", OUT_SHEET)

# ================================================================== 카드
CW_, CH_ = 1080, 1920
card = Image.new("RGBA", (CW_, CH_), (10, 11, 13, 255))
c = ImageDraw.Draw(card)
text(c, (48, 44), "CALF RAISE", 58, WHITE)
text(c, (48, 114), "가동범위 부족  vs  끝 범위", 30, GRAY, False)
text(c, (1032, 62), "13/14", 30, DIM, False, "ra")

for i, (tag, lab, col) in enumerate((("13A_side", "A · PARTIAL ROM", RED), ("13B_side", "B · FULL ROM", GREEN))):
    y0 = 176 + i * 360
    put(card, f"{HERE}/shots/{tag}.png", (40, y0, 640, y0 + 318), fill=False)
    text(c, (48, y0 + 322), lab, 26, col)
    put(card, f"{HERE}/shots/{tag.replace('side', 'foot')}.png", (652, y0, 1040, y0 + 318), fill=False, margin=0)
    text(c, (656, y0 + 322), "발 1:1 · 뒤꿈치 %+.0f mm" % (HA if tag.startswith("13A") else HB), 17,
         col, False)

rrect(c, (40, 900, 1040, 1120), 16, fill=(15, 17, 21), outline=LINE, width=2)
text(c, (64, 916), "같은 발, 다른 발목 폄", 27, WHITE)
text(c, (64, 962), "발목 폄", 22, GRAY, False)
text(c, (1016, 960), "A %.1f°   ·   B %.1f°" % (QA["plantar_deg"], QB["plantar_deg"]), 25, GREEN, True, "ra")
text(c, (64, 1006), "뒤꿈치 여유", 22, GRAY, False)
text(c, (1016, 1004), "A %+.0f mm   ·   B %+.0f mm" % (HA, HB), 25, WHITE, True, "ra")
text(c, (64, 1050), "발끝 접지", 22, GRAY, False)
text(c, (1016, 1048), "A %+.1f mm  ·  B %+.1f mm" % (TA, TB), 24, WHITE, True, "ra")
text(c, (64, 1086), "QC  A %s · B %s" % (QCA.get("verdict", "?"), QCB.get("verdict", "?")), 22, GREEN)

text(c, (48, 1136), "체크", 28, WHITE)
for i, s in enumerate([
    "발 앞부분으로 딛고 뒤꿈치를 끝까지 올린다",
    "1초 정지 후 천천히 내린다",
    "무릎은 편 채로(비복근)",
    "몸통 수직 · 반동 없이",
]):
    text(c, (52, 1174 + i * 34), "· " + s, 21, GRAY, False)

rrect(c, (40, 1320, 1040, 1440), 16, fill=(18, 40, 30), outline=(48, 106, 72), width=2)
text(c, (64, 1338), "정답은 B — 끝 범위까지", 29, GREEN)
text(c, (64, 1386), "A 는 %+.0f mm 만 뜬다 — 비복근·가자미근을 끝까지 못 쓴다" % HA, 21, GRAY, False)

for i, (lab, col) in enumerate((("A  부분 범위 — 빨강: 아킬레스·비복근", RED), ("B  끝 범위 — 초록: 비복근·가자미근", GREEN))):
    text(c, (48, 1454 + i * 26), lab, 18, col, False)
text(c, (1032, 1500), "formcheck.ink · 13 · 맨몸 카프 레이즈", 16, DIM, False, "ra")
card.convert("RGB").save(OUT_CARD, quality=95)
print("SAVED", OUT_CARD)
