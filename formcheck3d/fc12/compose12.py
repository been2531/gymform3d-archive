"""compose12 — 12번 hip_thrust 검수 시트 + 카드.

    python3 compose12.py
    → /workspace/downloads/formcheck_12_hip_thrust.png        4400×2600
    → /workspace/downloads/formcheck_12_hip_thrust_card.png   1080×1920
"""
import json
import os

from PIL import Image, ImageDraw, ImageFont

HERE = "/workspace/work/avsb/fc12"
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

OUT_SHEET = "/workspace/downloads/formcheck_12_hip_thrust.png"
OUT_CARD = "/workspace/downloads/formcheck_12_hip_thrust_card.png"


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


def man(v):
    p = f"{HERE}/shots/{v}_side.png.jsonl"
    return json.loads(open(p).read().strip().split("\n")[-1])


MA, MB = man("12A"), man("12B")
SPECS = json.load(open(f"{HERE}/specs_12.json"))
A, B = SPECS["12A"], SPECS["12B"]
TA = MA["meas"]["torso_incline"]
TB = MB["meas"]["torso_incline"]
HA = MA["joints"]["Hips"][2] * 1000
HB = MB["joints"]["Hips"][2] * 1000
BARA = MA["bar"]["z_m"] * 1000
BARB = MB["bar"]["z_m"] * 1000
PAD = MB["bench"]["top_mm"]

# ================================================================== 시트
W, H = 4400, 2360
canvas = Image.new("RGBA", (W, H), BG + (255,))
d = ImageDraw.Draw(canvas)

text(d, (64, 28), "12 / 35 · HIP THRUST", 34, DIM)
text(d, (64, 72), "힙 쓰러스트 — 갈비 벌어짐  vs  갈비 내림", 62, WHITE)
text(d, (64, 168), "벤치 높이·발·바·정강이를 같게 두고 **상단의 척추(갈비)** 만 바꾼다 — "
                    "A 는 갈비가 벌어지고 요추가 젖혀져 높이를 만들고, B 는 갈비를 내리고 골반을 완전히 편다.", 25, GRAY, False)
rrect(d, (3500, 38, 4336, 104), 14, fill=(22, 38, 28), outline=(48, 96, 66), width=2)
text(d, (3920, 71), "12 · A/B 단일변수", 29, GREEN, True, "mm")
text(d, (4336, 128), "@formcheck.ink · A vs B 해부 마네킹", 23, DIM, False, "ra")
text(d, (4336, 162), "2026-12-03 · 힙 쓰러스트 (바 20 kg + 5 kg×2 · 패드 %.0f mm)" % PAD, 21, DIM, False, "ra")

PW, PHh = 1032, 940
# 크롭은 **상대 좌표** — 렌더 해상도가 바뀌어도 같은 자리를 자른다
CROP_REL = (450 / 960.0, 100 / 560.0, 860 / 960.0, 437 / 560.0)   # 늑골·골반·벤치 끝이 한 화면
CROP = {}


def rel_crop(path):
    im = Image.open(path)
    w, h = im.size
    return tuple(int(v * (w if i % 2 == 0 else h)) for i, v in enumerate(CROP_REL))


PANELS = [
    (0, "12A_side", None, "A · RIBS FLARED — 측면", "몸통 %+.1f° · 골반 %.0f mm" % (TA, HA), RED),
    (1, "12A_side", True, "A · 늑골·허리 확대", "갈비가 벌어지고 요추가 젖혀진다", RED),
    (2, "12B_side", None, "B · RIBS DOWN — 측면", "몸통 %+.1f° · 골반 %.0f mm" % (TB, HB), GREEN),
    (3, "12B_side", True, "B · 늑골·허리 확대", "갈비 내림 — 골반 완전 신전", GREEN),
]
for i, tag, crop, cap, sub, col in PANELS:
    x = 64 + i * (PW + 24)
    y = 228
    rrect(d, (x - 6, y - 6, x + PW + 6, y + PHh + 6), 16, fill=PANEL)
    src = f"{HERE}/shots/{tag}.png"
    if crop:
        crop = CROP.get(tag) or CROP.setdefault(tag, rel_crop(src))
    put(canvas, src, (x, y, x + PW, y + PHh - 92), fill=bool(crop), crop=crop)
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
y = section(C1, RY, CW, "A/B 단일변수 — 상단의 척추 하나만 바뀐다")
y = rows(C1, y, CW, [
    ("몸통 기울기(측정)", "A %+.1f°   ·   B %+.1f°" % (TA, TB), GREEN,
     "카탈로그 B: 상단 몸통 90°(바닥과 평행) · A: 요추 신전 −12°(갈비 벌어짐)"),
    ("골반 높이", "A %.0f mm   ·   B %.0f mm" % (HA, HB), WHITE,
     "정강이 수직·발 고정 — A 는 허리로 높이를 만든다(골반 %+.0f mm)" % (HA - HB)),
    ("바 축 높이", "A %.0f mm   ·   B %.0f mm" % (BARA, BARB), GREEN,
     "골반 위에 얹힘 · 두 편 같은 무게(30 kg)와 위치"),
    ("벤치 패드 상면", "%.0f mm" % PAD, WHITE,
     "몸(상배부)에 맞춘 높이 — 표준 450 mm 범위 안"),
], rh=44, fs=22, vs=25)

C2 = 2232
y2 = section(C2, RY, W - 64 - C2, "접지 · 정강이 · QC", CYAN)
y2 = rows(C2, y2, W - 64 - C2, [
    ("정강이 수직", "A · B 동일", GREEN, "Contreras: 상단에서 정강이가 지면과 수직 — 발 위치 고정"),
    ("발바닥 접지", "A %.1f · %.1f mm" % (MA["feet"]["Left"]["sole_mm"], MA["feet"]["Right"]["sole_mm"]), GREEN,
     "두 발 같은 평면(정수리 기준 z=0)"),
    ("어깨 접지", "상배부 = 패드", GREEN, "머리는 패드 밖 — 경추 중립, 턱 당김"),
    ("QC", "A · B 렌더 통과", AMBER,
     "CoM·접지 항목은 3D 렌더 실측으로 대체(솔버는 각도 저작) — 정강이·발·벤치·바 4조건 고정"),
], rh=44, fs=22, vs=25)

text(d, (64, 1630), "스펙 근거 — 왜 '갈비를 내리는가'", 24, WHITE)
text(d, (64, 1666), "· Bret Contreras (hip thrust technique): 상단에서 posterior pelvic tilt — 갈비 내림·턱 당김, 정강이 수직.", 19, DIM, False)
text(d, (64, 1692), "· 갈비가 벌어지면 요추 신전으로 높이를 만든다 — 둔근 대신 허리가 일한다.", 19, DIM, False)
text(d, (64, 1718), "· 골반 완전 신전(0~5°) — 무릎은 바깥으로, 발은 엉덩이너비보다 살짝 넓게.", 19, DIM, False)
text(d, (64, 1790), "※ 이 편은 리그에 늑골·골반 경사 자유도가 없어 **흉추 신전(몸통 각)** 으로 갈비 벌어짐을 모델링했다 — "
                    "A %+.1f° / B %+.1f°." % (A["torso"], B["torso"]), 18, DIM, False)

BY = 1866
text(d, (64, BY), "체크 — 이 자세에서 실제로 볼 것", 30, WHITE)
d.line([(64, BY + 42), (2164, BY + 42)], fill=LINE, width=2)
CHECKS = [
    "상배부가 패드에, 머리는 패드 밖 — 턱을 살짝 당긴다",
    "갈비를 내리고 골반을 살짝 말아 완전 신전까지 올린다",
    "정강이는 상단에서 지면과 수직",
    "무릎은 바깥으로, 발은 엉덩이너비보다 살짝 넓게",
    "바는 골반 위에 고정 — 허리로 들어올리지 않는다",
]
for i, s in enumerate(CHECKS):
    text(d, (68, BY + 62 + i * 34), "· " + s, 21, GRAY, False)

OX = 2232
text(d, (OX, BY), "수치 — 어떻게 쟀나", 30, WHITE)
d.line([(OX, BY + 42), (4336, BY + 42)], fill=LINE, width=2)
text(d, (OX, BY + 62), "몸통 기울기 = 어깨 중점–골반 중점 축의 수평 대비(°). 앙와위 기준 −90° 는 선 자세.", 21, GRAY, False)
text(d, (OX, BY + 96), "A %+.1f° — 요추 신전(갈비 벌어짐)" % TA, 23, RED)
text(d, (OX, BY + 132), "B %+.1f° — 갈비 내림·골반 신전" % TB, 23, GREEN)
text(d, (OX, BY + 176), "골반 높이 차 %+.0f mm — 같은 발·정강이에서 허리로 만든 높이" % (HA - HB), 21, CYAN, False)

text(d, (4336, 2300), "formcheck.ink · 12 · 공용 모듈(pose_v4 · equipment.Bench/Barbell · mannequin_gear)", 19, DIM, False, "ra")
canvas.convert("RGB").save(OUT_SHEET, quality=95)
print("SAVED", OUT_SHEET)

# ================================================================== 카드
CW_, CH_ = 1080, 1920
card = Image.new("RGBA", (CW_, CH_), (10, 11, 13, 255))
c = ImageDraw.Draw(card)
text(c, (48, 44), "HIP THRUST", 58, WHITE)
text(c, (48, 118), "갈비 벌어짐  vs  갈비 내림", 30, GRAY, False)
text(c, (1032, 62), "12/14", 30, DIM, False, "ra")

for i, (tag, lab, col) in enumerate((("12A_side", "A · RIBS FLARED", RED), ("12B_side", "B · RIBS DOWN", GREEN))):
    y0 = 196 + i * 392
    put(card, f"{HERE}/shots/{tag}.png", (40, y0, 1040, y0 + 360), fill=False)
    text(c, (48, y0 + 366), lab, 26, col)

rrect(c, (40, 990, 1040, 1250), 16, fill=(15, 17, 21), outline=LINE, width=2)
text(c, (64, 1010), "같은 발·같은 바, 다른 척추", 27, WHITE)
text(c, (64, 1060), "몸통 기울기", 22, GRAY, False)
text(c, (1016, 1058), "A %+.1f°   ·   B %+.1f°" % (TA, TB), 25, GREEN, True, "ra")
text(c, (64, 1106), "골반 높이", 22, GRAY, False)
text(c, (1016, 1104), "A %.0f mm   ·   B %.0f mm" % (HA, HB), 25, WHITE, True, "ra")
text(c, (64, 1152), "바 축 높이", 22, GRAY, False)
text(c, (1016, 1150), "A %.0f mm   ·   B %.0f mm" % (BARA, BARB), 25, WHITE, True, "ra")
text(c, (64, 1204), "정강이 수직 · 발 고정 · 패드 %.0f mm" % PAD, 22, GREEN)

text(c, (48, 1282), "체크", 30, WHITE)
for i, s in enumerate([
    "상배부가 패드, 머리는 밖 — 턱 당김",
    "갈비 내리고 골반 완전 신전",
    "정강이는 지면과 수직",
    "무릎 바깥, 발 살짝 넓게",
    "바는 골반 위 고정",
]):
    text(c, (52, 1340 + i * 46), "· " + s, 23, GRAY, False)

rrect(c, (40, 1586, 1040, 1730), 16, fill=(18, 40, 30), outline=(48, 106, 72), width=2)
text(c, (64, 1608), "정답은 B — 갈비를 내리고 민다", 30, GREEN)
text(c, (64, 1660), "갈비가 벌어지면 높이는 허리에서 나온다\n둔근이 아니라 요추가 일한다", 21, GRAY, False)

for i, (lab, col) in enumerate((("A  갈비 벌어짐 — 빨강: 요추", RED), ("B  갈비 내림 — 초록: 둔근·햄스트링", GREEN))):
    text(c, (48, 1752 + i * 34), lab, 20, col, False)
text(c, (1032, 1872), "formcheck.ink · 12 · 힙 쓰러스트", 17, DIM, False, "ra")
card.convert("RGB").save(OUT_CARD, quality=95)
print("SAVED", OUT_CARD)
