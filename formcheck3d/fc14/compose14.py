"""compose14 — 14번 풀업 검수 시트 + 카드.

    python3 fc14/compose14.py
    → /workspace/downloads/formcheck_14_pullup.png        4400×2600
    → /workspace/downloads/formcheck_14_pullup_card.png   1080×1920
"""
import json
import os

from PIL import Image, ImageDraw, ImageFont

HERE = "/workspace/work/avsb/fc14"
FB = "/workspace/work/avsb/fc03/NotoSansKR-Bold.otf"
FR = "/workspace/work/avsb/fc03/NotoSansKR-Regular.otf"

BG = (11, 12, 14)
PANEL = (17, 19, 23)
LINE = (46, 49, 58)
WHITE = (234, 237, 243)
GRAY = (152, 158, 170)
DIM = (110, 118, 132)
GREEN = (86, 220, 140)
RED = (238, 96, 80)
CYAN = (80, 210, 235)

OUT_SHEET = "/workspace/downloads/formcheck_14_pullup.png"
OUT_CARD = "/workspace/downloads/formcheck_14_pullup_card.png"


def f(sz, bold=True):
    return ImageFont.truetype(FB if bold else FR, sz)


def text(d, xy, s, size, col=WHITE, bold=True, anchor="la"):
    d.text(xy, s, font=f(size, bold), fill=col, anchor=anchor)


def rrect(d, box, r, fill=None, outline=None, width=2):
    d.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=width)


def put(canvas, path, box, fill=False, margin=4, ybias=0.5):
    im = Image.open(path).convert("RGBA")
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


SPECS = json.load(open(f"{HERE}/specs_14.json"))
A, B = SPECS["14A"], SPECS["14B"]
QA, QB = A["measured"], B["measured"]
RA, RB = last("three", "14A"), last("three", "14B")


def mesh_of(rec, key, default=0.0):
    return ((rec or {}).get("mesh") or {}).get(key, default)


def qc_of(rec):
    return (rec or {}).get("qc") or {}


CHA = mesh_of(RA, "chin_to_bar_mm", QA["chin_to_bar_mm"])
CHB = mesh_of(RB, "chin_to_bar_mm", QB["chin_to_bar_mm"])
QCA, QCB = qc_of(RA), qc_of(RB)

W, H = 4400, 2600
canvas = Image.new("RGBA", (W, H), BG + (255,))
d = ImageDraw.Draw(canvas)

text(d, (64, 28), "14 / 35 · PULL-UP", 34, DIM)
text(d, (64, 72), "풀업 — 턱이 바 아래  vs  턱이 바를 넘는다", 62, WHITE)
text(d, (64, 168), "바 높이·그립 폭·카메라를 같게 두고 끝 범위만 바꾼다 — "
                   "A 는 턱이 바 아래에서 멈추고, B 는 견갑을 내려 턱이 바를 넘는다.", 25, GRAY, False)
rrect(d, (3460, 38, 4336, 104), 14, fill=(22, 38, 28), outline=(48, 96, 66), width=2)
text(d, (3898, 71), "14 · A/B 단일변수", 29, GREEN, True, "mm")
text(d, (4336, 128), "@formcheck.ink · A vs B 해부 마네킹", 23, DIM, False, "ra")
text(d, (4336, 162), "2026-12-03 · v1 (바 Ø32 · 그립 600 mm · 턱–바를 메시로 실측)", 21, DIM, False, "ra")

PW, PH = 2064, 960
for i, (tag, cap, sub, col) in enumerate((
        ("14A_three", "A · CHIN BELOW BAR", "턱 %+.0f mm — 바 아래에서 멈춘다 · 팔꿈치 %.0f°" % (CHA, QA["elbow_flexion"]), RED),
        ("14B_three", "B · CHIN OVER BAR", "턱 %+.0f mm — 바를 넘고 견갑이 내려간다 · 팔꿈치 %.0f°" % (CHB, QB["elbow_flexion"]), GREEN))):
    x = 64 + i * (PW + 24)
    y = 228
    rrect(d, (x - 6, y - 6, x + PW + 6, y + PH + 6), 16, fill=PANEL)
    put(canvas, f"{HERE}/shots/{tag}.png", (x, y, x + PW, y + PH - 92), fill=False)
    text(d, (x + 12, y + PH - 84), cap, 30, col)
    text(d, (x + 12, y + PH - 48), sub, 20, GRAY, False)

RY = 1256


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
y = section(C1, RY, CW, "A/B 단일변수 — 끝 범위 하나만 바뀐다")
y = rows(C1, y, CW, [
    ("턱–바 거리", "A %+.0f mm   ·   B %+.0f mm" % (CHA, CHB), GREEN,
     "카탈로그 A −120~−80 · B +20~+60 — 이 편의 단일 변수"),
    ("팔꿈치 굴곡", "A %.0f°   ·   B %.0f°" % (QA["elbow_flexion"], QB["elbow_flexion"]), WHITE,
     "턱이 바에 가까울수록 팔꿈치가 더 굽는다(이 리그 실측 — 카탈로그 120/90 은 내각 표기 혼용)"),
    ("어깨–바", "A %+.0f mm   ·   B %+.0f mm" % (QA["shoulder_to_bar_mm"], QB["shoulder_to_bar_mm"]), WHITE,
     "B 는 견갑을 내려 어깨가 바에 %+.0f mm 더 가깝다" % (QB["shoulder_to_bar_mm"] - QA["shoulder_to_bar_mm"])),
    ("그립 폭 · 바", "%.0f mm · Ø%.0f · %.0f mm" % (QA["grip_width_mm"], 32, 2400), CYAN,
     "어깨너비 +10 cm(카탈로그 1.5× 견봉간) — 두 편 고정"),
], rh=44, fs=22, vs=25)

C2 = 2232
y2 = section(C2, RY, W - 64 - C2, "실측 · QC", CYAN)
y2 = rows(C2, y2, W - 64 - C2, [
    ("턱–바(메시)", "A %+.0f · B %+.0f mm" % (CHA, CHB), GREEN, "머리 최저점(턱) z − 바 축 z"),
    ("팔꿈치(메시)", "A %.1f° · B %.1f°" % (QA["elbow_flexion"], QB["elbow_flexion"]), GREEN,
     "위팔·전완 사이 각(0 = 완전 신전)"),
    ("매달림", "발끝 바닥에서 %+.0f · %+.0f mm" % (QA["foot_clearance_mm"], QB["foot_clearance_mm"]), WHITE,
     "무릎 굽힌 매달림 — 두 편 같은 다리 자세(고정)"),
    ("QC", "A %s · B %s" % (QCA.get("verdict", "?"), QCB.get("verdict", "?")), GREEN,
     "렌더 메시 %d항목(qc.pullup_checks) — 턱–바·팔꿈치·그립폭·매달림·몸통" % len(QCB.get("checks", []))),
], rh=44, fs=22, vs=25)

text(d, (64, 1710), "스펙 근거 — 왜 '턱이 바 위'인가", 24, WHITE)
text(d, (64, 1746), "· StrongLifts·NASM: 상단은 턱이 바를 넘고(가슴이 바에 가깝게), 하강은 팔을 펴 데드행까지.", 19, DIM, False)
text(d, (64, 1772), "· Seedman: 상단 팔꿈치 약 90°(내각) · 바는 얼굴 중간 높이 — 과도한 범위로 목을 앞으로 빼지 않는다.", 19, DIM, False)
text(d, (64, 1798), "· 광배·중부 승모·능형근이 견갑을 내리고 후인해야 턱이 바를 넘는다 — A 는 이두로 먼저 지친다.", 19, DIM, False)

BY = 1868
text(d, (64, BY), "체크 — 이 자세에서 실제로 볼 것", 30, WHITE)
d.line([(64, BY + 42), (2164, BY + 42)], fill=LINE, width=2)
for i, s in enumerate([
    "그립은 어깨너비 +10 cm, 손등이 위(오버핸드) · 엄지 감아 쥔다",
    "시작은 팔을 편 데드행, 견갑을 먼저 내린 뒤 당긴다",
    "턱이 바를 넘을 때까지 — 가슴을 바 쪽으로",
    "반동·발차기 없이 내려온다",
]):
    text(d, (68, BY + 62 + i * 34), "· " + s, 21, GRAY, False)

text(d, (64, 2124), "턱–바 거리 — 어떻게 쟀나", 26, WHITE)
d.line([(64, 2162), (2164, 2162)], fill=LINE, width=2)
text(d, (64, 2178), "머리 버텍스(Head 그룹) 최저점 z − 바 축 z. 바는 equipment.PullupBar(Ø32 · 2400 mm) 규격 그대로 세웠다.", 19, GRAY, False)
text(d, (64, 2210), "A %+.0f mm (바 아래)    ·    B %+.0f mm (바 위)" % (CHA, CHB), 21, GREEN)

text(d, (4336, 2300), "formcheck.ink · 14 · 공용 모듈(pose_v4 2본 IK · equipment.PullupBar · qc.pullup_checks)", 19, DIM, False, "ra")
canvas.convert("RGB").save(OUT_SHEET, quality=95)
print("SAVED", OUT_SHEET)

# ================================================================== 카드
CW_, CH_ = 1080, 1920
card = Image.new("RGBA", (CW_, CH_), (10, 11, 13, 255))
c = ImageDraw.Draw(card)
text(c, (48, 44), "PULL-UP", 58, WHITE)
text(c, (48, 114), "턱이 바 아래  vs  바를 넘는다", 30, GRAY, False)
text(c, (1032, 62), "14/14", 30, DIM, False, "ra")

for i, (tag, lab, col) in enumerate((("14A_three", "A · CHIN BELOW BAR", RED), ("14B_three", "B · CHIN OVER BAR", GREEN))):
    y0 = 176 + i * 470
    put(card, f"{HERE}/shots/{tag}.png", (40, y0, 1040, y0 + 420), fill=True, ybias=0.10)
    text(c, (48, y0 + 424), lab, 26, col)

rrect(c, (40, 1130, 1040, 1350), 16, fill=(15, 17, 21), outline=LINE, width=2)
text(c, (64, 1146), "같은 바, 다른 끝 범위", 27, WHITE)
text(c, (64, 1192), "턱–바 거리", 22, GRAY, False)
text(c, (1016, 1190), "A %+.0f mm   ·   B %+.0f mm" % (CHA, CHB), 25, GREEN, True, "ra")
text(c, (64, 1236), "팔꿈치 굴곡", 22, GRAY, False)
text(c, (1016, 1234), "A %.0f°   ·   B %.0f°" % (QA["elbow_flexion"], QB["elbow_flexion"]), 25, WHITE, True, "ra")
text(c, (64, 1280), "어깨–바", 22, GRAY, False)
text(c, (1016, 1278), "A %+.0f mm  ·  B %+.0f mm" % (QA["shoulder_to_bar_mm"], QB["shoulder_to_bar_mm"]), 24, WHITE, True, "ra")
text(c, (64, 1316), "QC  A %s · B %s" % (QCA.get("verdict", "?"), QCB.get("verdict", "?")), 22, GREEN)

text(c, (48, 1366), "체크", 28, WHITE)
for i, s in enumerate([
    "그립 어깨너비 +10 cm · 엄지 감아 쥔다",
    "견갑을 먼저 내리고 당긴다",
    "턱이 바를 넘을 때까지 · 가슴을 바 쪽으로",
    "반동 없이 내려온다",
]):
    text(c, (52, 1404 + i * 34), "· " + s, 21, GRAY, False)

rrect(c, (40, 1550, 1040, 1670), 16, fill=(18, 40, 30), outline=(48, 106, 72), width=2)
text(c, (64, 1568), "정답은 B — 턱이 바를 넘는다", 29, GREEN)
text(c, (64, 1616), "A 는 턱이 %+.0f mm 아래 — 광배가 끝 범위를 못 쓴다" % CHA, 21, GRAY, False)

for i, (lab, col) in enumerate((("A  턱이 바 아래 — 빨강: 광배·이두", RED), ("B  턱이 바 위 — 초록: 광배·이두", GREEN))):
    text(c, (48, 1684 + i * 26), lab, 18, col, False)
text(c, (1032, 1740), "formcheck.ink · 14 · 풀업", 16, DIM, False, "ra")
card.convert("RGB").save(OUT_CARD, quality=95)
print("SAVED", OUT_CARD)
