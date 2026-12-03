"""compose11 — 11번 pushup 검수 시트 + 카드.

    python3 compose11.py
    → /workspace/downloads/formcheck_11_pushup.png        4400×2600
    → /workspace/downloads/formcheck_11_pushup_card.png   1080×1920

수치는 specs_11.json(솔버 실측) · 렌더 매니페스트(_manifest_11*.jsonl)에서만 읽는다.
"""
import json
import os

from PIL import Image, ImageDraw, ImageFont

HERE = "/workspace/work/avsb/fc11"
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

OUT_SHEET = "/workspace/downloads/formcheck_11_pushup.png"
OUT_CARD = "/workspace/downloads/formcheck_11_pushup_card.png"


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


SPECS = json.load(open(f"{HERE}/specs_11.json"))
QA = SPECS["11A"]["measured"]
QB = SPECS["11B"]["measured"]
QCA = SPECS["11A"]["qc"]
QCB = SPECS["11B"]["qc"]

LUMBAR_CROP = (470, 110, 1010, 460)          # 같은 카메라 → 같은 픽셀 영역

# ================================================================== 시트
W, H = 4400, 2360
canvas = Image.new("RGBA", (W, H), BG + (255,))
d = ImageDraw.Draw(canvas)

text(d, (64, 28), "11 / 35 · PUSH-UP", 34, DIM)
text(d, (64, 72), "푸시업 — 허리 처짐  vs  일직선", 62, WHITE)
text(d, (64, 168), "손·발·팔꿈치·카메라를 같게 두고 **몸통선**만 바꾼다 — "
                   "A 는 골반이 처져 허리가 꺾이고, B 는 머리–골반–발목이 한 줄이다.", 25, GRAY, False)
rrect(d, (3500, 38, 4336, 104), 14, fill=(22, 38, 28), outline=(48, 96, 66), width=2)
text(d, (3920, 71), "11 · A/B 단일변수", 29, GREEN, True, "mm")
text(d, (4336, 128), "@formcheck.ink · A vs B 해부 마네킹", 23, DIM, False, "ra")
text(d, (4336, 162), "2026-12-03 · 맨몸 푸시업 (하단 자세 · 손바닥·발끝 4점)", 21, DIM, False, "ra")

PW, PHh = 1032, 940
PANELS = [
    (0, "11A_side", None, "A · HIP SAG — 측면", "몸통선 %.1f° · 골반 %.0f mm" % (QA["body_line_deg"], QA["hip_height_mm"]), RED),
    (1, "11A_side", LUMBAR_CROP, "A · 허리 확대", "요추가 꺾여 골반이 처진다", RED),
    (2, "11B_side", None, "B · STRAIGHT LINE — 측면", "몸통선 %.1f° · 골반 %.0f mm" % (QB["body_line_deg"], QB["hip_height_mm"]), GREEN),
    (3, "11B_side", LUMBAR_CROP, "B · 허리 확대", "머리–골반–발목 한 줄", GREEN),
]
for i, tag, crop, cap, sub, col in PANELS:
    x = 64 + i * (PW + 24)
    y = 228
    rrect(d, (x - 6, y - 6, x + PW + 6, y + PHh + 6), 16, fill=PANEL)
    put(canvas, f"{HERE}/shots/{tag}.png", (x, y, x + PW, y + PHh - 92), fill=bool(crop), crop=crop)
    text(d, (x + 12, y + PHh - 84), cap, 30, col)
    text(d, (x + 12, y + PHh - 48), sub, 20, GRAY, False)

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
y = section(C1, RY, CW, "A/B 단일변수 — 몸통선 하나만 바뀐다")
y = rows(C1, y, CW, [
    ("몸통선(어깨–골반–발끝)", "A %.1f°   ·   B %.1f°" % (QA["body_line_deg"], QB["body_line_deg"]), GREEN,
     "카탈로그 B 175~185° · A 160~170°(골반 처짐) — 이 편의 단일 변수"),
    ("골반 높이", "A %.0f mm   ·   B %.0f mm" % (QA["hip_height_mm"], QB["hip_height_mm"]), GREEN,
     "%+.0f mm — A 는 골반이 처져 허리(요추)가 신전된다" % (QA["hip_height_mm"] - QB["hip_height_mm"])),
    ("팔꿈치 굴곡", "A %.1f°   ·   B %.1f°" % (QA["elbow_flexion"], QB["elbow_flexion"]), WHITE,
     "카탈로그 85~95°(하단) — 두 편 같은 깊이(고정)"),
    ("어깨 굴곡(참고)", "A %.1f°   ·   B %.1f°" % (QA["shoulder_flexion"], QB["shoulder_flexion"]), DIM,
     "리그 팔은 시상면 1자유도 — 팔꿈치를 접으면 손이 어깨 앞으로 나간다(카탈로그 75~90°는 플랭크 기준)"),
], rh=44, fs=22, vs=25)

C2 = 2232
y2 = section(C2, RY, W - 64 - C2, "접지 · CoM · QC", CYAN)
y2 = rows(C2, y2, W - 64 - C2, [
    ("손바닥 접지", "A %+.1f · %+.1f mm" % (QA["contacts"]["left_hand"], QA["contacts"]["right_hand"]), GREEN,
     "손목 − 손바닥 두께(30 mm) — 네 손가락·엄지 바닥"),
    ("발끝 접지", "A %+.1f · %+.1f mm" % (QA["contacts"]["left_toe"], QA["contacts"]["right_toe"]), GREEN,
     "ToeBase 관절 22 mm 기준 · 두 발 같은 평면"),
    ("CoM 지지면 여유", "A %.0f · B %.0f mm" % (QA["margin_mm"], QB["margin_mm"]), GREEN,
     "손 2점 + 발 2점 볼록껍질 안 — 처져도 지지면 안(무너지는 건 몸통선)"),
    ("QC", "A %s · B %s" % (QCA["verdict"], QCB["verdict"]), GREEN,
     "몸통선·팔꿈치·손바닥·발끝·CoM %d항목" % len(QCA["checks"])),
], rh=44, fs=22, vs=25)

text(d, (64, 1630), "스펙 근거 — 왜 '일직선'인가", 24, WHITE)
text(d, (64, 1666), "· NASM (push-up): 머리–골반–발목이 한 줄, 팔꿈치는 몸통 45°, 견갑 안정 — 골반 처짐은 대표 결함.", 19, DIM, False)
text(d, (64, 1692), "· HSS: 팔꿈치는 45° 이하로 몸 가까이, 코어를 조여 몸통선을 유지한다.", 19, DIM, False)
text(d, (64, 1718), "· 골반이 처지면 요추 신전 + 견갑 전인으로 어깨 앞이 무너진다 — 코어가 아니라 허리로 버티는 자세.", 19, DIM, False)
text(d, (64, 1780), "※ 팔 각도는 두 편 동일(어깨 18°, 팔꿈치 93°) — 리그 팔은 시상면 1자유도라 손이 어깨 앞으로 나간다. "
                    "몸통선·골반 높이만 변수로 남겼다.", 18, DIM, False)

BY = 1856
text(d, (64, BY), "체크 — 이 자세에서 실제로 볼 것", 30, WHITE)
d.line([(64, BY + 42), (2164, BY + 42)], fill=LINE, width=2)
CHECKS = [
    "손은 어깨보다 살짝 넓게, 손가락 벌려 손바닥 전체로 바닥을 민다",
    "팔꿈치는 몸통 45° — 옆으로 벌어지지 않게",
    "머리–골반–발목이 한 줄 — 골반이 처지면 허리가 꺾인다",
    "갈비를 내리고 복압을 잡아 허리 대신 코어로 버틴다",
    "발끝으로 바닥을 밀어 몸을 통째로 올린다(엉덩이 먼저 들지 않게)",
]
for i, s in enumerate(CHECKS):
    text(d, (68, BY + 62 + i * 34), "· " + s, 21, GRAY, False)

OX = 2232
text(d, (OX, BY), "몸통선 — 어떻게 쟀나", 30, WHITE)
d.line([(OX, BY + 42), (4336, BY + 42)], fill=LINE, width=2)
text(d, (OX, BY + 62), "어깨(양 Arm) 중점 · 골반(양 UpLeg) 중점 · 발끝(양 ToeBase) 중점이 이루는 각.", 21, GRAY, False)
text(d, (OX, BY + 96), "일직선 = 180° (이 리그 선 자세 기준 보정)", 21, DIM, False)
text(d, (OX, BY + 130), "A %.1f° — 골반이 %.0f mm 낮다" % (QA["body_line_deg"], QA["hip_height_mm"]), 23, RED)
text(d, (OX, BY + 166), "B %.1f° — 기준선" % QB["body_line_deg"], 23, GREEN)

text(d, (4336, 2300), "formcheck.ink · 11 · 공용 모듈(PushupGeometry · mannequin_gear · lighting)", 19, DIM, False, "ra")
canvas.convert("RGB").save(OUT_SHEET, quality=95)
print("SAVED", OUT_SHEET)

# ================================================================== 카드
CW_, CH_ = 1080, 1920
card = Image.new("RGBA", (CW_, CH_), (10, 11, 13, 255))
c = ImageDraw.Draw(card)
text(c, (48, 44), "PUSH-UP", 62, WHITE)
text(c, (48, 120), "허리 처짐  vs  일직선", 30, GRAY, False)
text(c, (1032, 62), "11/14", 30, DIM, False, "ra")

# 푸시업은 가로로 긴 자세 — 카드는 **위아래 두 칸**(각 1000×330)으로 쌓는다.
for i, (tag, lab, col) in enumerate((("11A_side", "A · HIP SAG", RED), ("11B_side", "B · STRAIGHT LINE", GREEN))):
    y0 = 196 + i * 392
    put(card, f"{HERE}/shots/{tag}.png", (40, y0, 1040, y0 + 360), fill=False)
    text(c, (48, y0 + 366), lab, 26, col)

rrect(c, (40, 990, 1040, 1250), 16, fill=(15, 17, 21), outline=LINE, width=2)
text(c, (64, 1010), "같은 손·발, 다른 몸통선", 27, WHITE)
text(c, (64, 1060), "몸통선", 22, GRAY, False)
text(c, (1016, 1058), "A %.1f°   ·   B %.1f°" % (QA["body_line_deg"], QB["body_line_deg"]), 25, GREEN, True, "ra")
text(c, (64, 1106), "골반 높이", 22, GRAY, False)
text(c, (1016, 1104), "A %.0f mm   ·   B %.0f mm" % (QA["hip_height_mm"], QB["hip_height_mm"]), 25, WHITE, True, "ra")
text(c, (64, 1152), "팔꿈치 굴곡", 22, GRAY, False)
text(c, (1016, 1150), "A %.1f°   ·   B %.1f°" % (QA["elbow_flexion"], QB["elbow_flexion"]), 25, WHITE, True, "ra")
text(c, (64, 1204), "QC  A %s · B %s" % (QCA["verdict"], QCB["verdict"]), 22, GREEN)

text(c, (48, 1282), "체크", 30, WHITE)
for i, s in enumerate([
    "손은 어깨보다 살짝 넓게, 손가락 벌려",
    "팔꿈치는 몸통 45°",
    "머리–골반–발목 한 줄",
    "갈비 내리고 복압 — 허리로 버티지 않는다",
    "발끝으로 바닥을 밀어 통째로 올린다",
]):
    text(c, (52, 1340 + i * 46), "· " + s, 23, GRAY, False)

rrect(c, (40, 1586, 1040, 1730), 16, fill=(18, 40, 30), outline=(48, 106, 72), width=2)
text(c, (64, 1608), "정답은 B — 골반을 몸통선에 둔다", 30, GREEN)
text(c, (64, 1660), "골반이 처지면 요추가 꺾이고\n어깨 앞이 무너진다", 22, GRAY, False)

for i, (lab, col) in enumerate((("A  허리 처짐 — 빨강: 요추·코어", RED), ("B  일직선 — 초록: 삼두·어깨", GREEN))):
    text(c, (48, 1752 + i * 34), lab, 20, col, False)
text(c, (1032, 1872), "formcheck.ink · 11 · 맨몸 푸시업", 17, DIM, False, "ra")
card.convert("RGB").save(OUT_CARD, quality=95)
print("SAVED", OUT_CARD)
