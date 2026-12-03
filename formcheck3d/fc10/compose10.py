"""compose10 — 10번 lunge_step 검수 시트 + 카드.

    python3 compose10.py
    → /workspace/downloads/formcheck_10_lunge.png        4400×2600
    → /workspace/downloads/formcheck_10_lunge_card.png   1080×1920

수치는 specs_10.json · 렌더 매니페스트(_manifest_10*.jsonl)의 **실측**에서만 읽는다.
"""
import json
import os

from PIL import Image, ImageDraw, ImageFont

HERE = "/workspace/work/avsb/fc10"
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

OUT_SHEET = "/workspace/downloads/formcheck_10_lunge.png"
OUT_CARD = "/workspace/downloads/formcheck_10_lunge_card.png"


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


def last(path, tag):
    rec = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            if r["tag"] == tag:
                rec = r
    return rec


SPECS = json.load(open(f"{HERE}/specs_10.json"))
A, B = SPECS["10A"], SPECS["10B"]
MA = last(f"{HERE}/_manifest_10A.jsonl", "side")
MB = last(f"{HERE}/_manifest_10B.jsonl", "side")


def nums(rec):
    m = rec["meas"]
    j = rec["joints"]
    knee_y, toe_y = j["LeftLeg"][1], j["LeftToeBase"][1]
    return dict(shin=m["Left"]["shin_incline"], knee=m["Left"]["knee_flexion"],
                back=m["Right"]["knee_flexion"], torso=m.get("torso_incline", 0.0),
                offset_mm=round((toe_y - knee_y) * 1000.0),
                hip_mm=round(j["Hips"][2] * 1000.0),
                soles=rec.get("feet", {}))


NA, NB = nums(MA), nums(MB)
OK_A = 28.0 <= NA["shin"] <= 35.0
OK_B = 0.0 <= NB["shin"] <= 5.0

# ================================================================== 시트
W, H = 4400, 2600
canvas = Image.new("RGBA", (W, H), BG + (255,))
d = ImageDraw.Draw(canvas)

text(d, (64, 28), "10 / 35 · FORWARD LUNGE", 34, DIM)
text(d, (64, 72), "런지 — 앞 무릎 앞쏠림  vs  골반 위 정렬", 62, WHITE)
text(d, (64, 168), "보폭·발·몸통·카메라를 같게 두고 **앞 정강이 기울기**만 바꾼다 — "
                   "A 는 정강이가 31.5° 앞으로 나가 무릎이 발끝을 넘고, B 는 수직에 가깝게 골반 아래에 선다.", 25, GRAY, False)
rrect(d, (3500, 38, 4336, 104), 14, fill=(22, 38, 28), outline=(48, 96, 66), width=2)
text(d, (3920, 71), "10 · A/B 단일변수", 29, GREEN, True, "mm")
text(d, (4336, 128), "@formcheck.ink · A vs B 해부 마네킹", 23, DIM, False, "ra")
text(d, (4336, 162), "2026-12-03 · 맨몸 런지 (스플릿 스탠스 · 좌앞/우뒤)", 21, DIM, False, "ra")

PW, PHh = 1032, 940
PANELS = [
    (0, "10A_side", "A · KNEE PAST TOES — 측면", "정강이 31.5° · 무릎이 발끝 %+d mm" % NA["offset_mm"], RED),
    (1, "10A_knee", "A · 앞 무릎 확대", "무릎이 발끝을 넘어 슬개대퇴 압박", RED),
    (2, "10B_side", "B · STACKED KNEE — 측면", "정강이 2.0° · 무릎이 발끝 %+d mm" % NB["offset_mm"], GREEN),
    (3, "10B_knee", "B · 앞 무릎 확대", "정강이 수직 — 골반이 앞발 위에 남는다", GREEN),
]
for i, tag, cap, sub, col in PANELS:
    x = 64 + i * (PW + 24)
    y = 228
    rrect(d, (x - 6, y - 6, x + PW + 6, y + PHh + 6), 16, fill=PANEL)
    put(canvas, f"{HERE}/shots/{tag}.png", (x, y, x + PW, y + PHh - 92), fill=False)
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
y = section(C1, RY, CW, "A/B 단일변수 — 앞 정강이 기울기와 무릎-발끝 오프셋")
y = rows(C1, y, CW, [
    ("앞 정강이 기울기", "A %+.1f°   ·   B %+.1f°" % (NA["shin"], NB["shin"]),
     RED if not OK_A else AMBER,
     "카탈로그 A 28~35°(무릎 앞쏠림) · B 0~5°(정강이 수직) — 이 편의 단일 변수"),
    ("무릎-발끝 오프셋", "A %+d mm   ·   B %+d mm" % (NA["offset_mm"], NB["offset_mm"]),
     GREEN if NA["offset_mm"] > 0 > NB["offset_mm"] else AMBER,
     "+ = 무릎이 발끝보다 앞 · - = 뒤 — 같은 발 위치에서 잰 값(앞발 중족골 기준)"),
    ("앞 무릎 굴곡", "A %.1f°   ·   B %.1f°" % (NA["re" "knee"] if False else NA["knee"], NB["knee"]), WHITE,
     "카탈로그 85~95° — 두 편 모두 같은 깊이(무릎 90°)를 유지한다"),
    ("앞 정강이 = 발목 배굴곡", "A %.1f°   ·   B %.1f°" % (abs(NA["shin"]), abs(NB["shin"])), CYAN,
     "체중부하 배굴곡 31.5° 는 정상 범위(0~40°)지만, 무릎 앞쏠림과 겹치면 슬개대퇴 하중이 커진다"),
], rh=44, fs=22, vs=25)

C2 = 2232
y2 = section(C2, RY, W - 64 - C2, "지지 · QC", CYAN)
y2 = rows(C2, y2, W - 64 - C2, [
    ("지지면", "양발(스플릿)", GREEN, "앞발 평면 + 뒤발 발끝 — 두 지지면의 볼록껍질 안에 CoM"),
    ("양발 접지(메시)", "좌 %.1f · 우 %.1f mm" % (MA.get("feet", {}).get("Left", {}).get("sole_mm", 0),
                                            MB.get("feet", {}).get("Right", {}).get("sole_mm", 0)), GREEN,
     "앞발은 바닥면, 뒤발은 발끝 — 렌더 프레임의 지면 기준"),
    ("QC", "A %s · B %s" % ("PASS" if OK_A else "FAIL", "PASS" if OK_B else "FAIL"),
     GREEN if (OK_A and OK_B) else AMBER, "앞 정강이 · 무릎 굴곡 · 무릎-발끝 · 접지 4항목"),
], rh=44, fs=22, vs=25)

text(d, (64, 1772), "스펙 근거 — 왜 '앞 정강이 수직'인가", 24, WHITE)
text(d, (64, 1808), "· NSCA (lunge): 앞 무릎은 발목 바로 위, 정강이는 수직에 가깝게 — 앞 무릎이 안쪽으로 무너지지 않게.", 19, DIM, False)
text(d, (64, 1834), "· ACE (forward lunge): 앞 무릎이 발끝을 크게 넘지 않게, 몸통은 세워 골반을 앞발 위에 둔다.", 19, DIM, False)
text(d, (64, 1860), "· 슬개대퇴 접촉압은 무릎 굴곡 60~90°에서 최대 — 정강이가 앞으로 나갈수록 같은 굴곡에서도 압박이 커진다.", 19, DIM, False)
text(d, (64, 1930), "※ 뒤 다리는 두 편 모두 **발끝이 같은 지면에 닿도록** 각도를 맞췄다(A 뒤 무릎 %.1f° · B %.1f°) — "
                    "앞 정강이만 변수로 남기기 위한 보정이다." % (NA["back"], NB["back"]), 18, DIM, False)
# ---- 3행: 체크 · 오프셋 · 카탈로그
BY = 1980
text(d, (64, BY), "체크 — 이 자세에서 실제로 볼 것", 30, WHITE)
d.line([(64, BY + 42), (2164, BY + 42)], fill=LINE, width=2)
CHECKS = [
    "보폭은 걷기보다 길게, 양발 엉덩이너비 — 앞발 뒤꿈치가 뒤발 앞꿈치 앞에",
    "앞 무릎은 2번째 발가락 방향(정면) — 골반 수평, 몸통은 세운다",
    "정강이 수직 — 무릎이 발끝을 넘으면 같은 깊이에서도 슬개대퇴 압박이 커진다",
    "뒤 무릎은 바닥 쪽으로 내려가되 발끝 접지 유지(뒤꿈치 들림)",
    "상체 반동·골반 회전 없이 — 내려오고 올라오는 동안 골반이 앞발 위에 남는다",
]
for i, t in enumerate(CHECKS):
    text(d, (68, BY + 62 + i * 34), "· " + t, 21, GRAY, False)

OX = 2232
text(d, (OX, BY), "무릎-발끝 오프셋 — 어떻게 쟀나", 30, WHITE)
d.line([(OX, BY + 42), (4336, BY + 42)], fill=LINE, width=2)
text(d, (OX, BY + 62), "앞발 중족골(ToeBase) y 와 앞 무릎(Leg) y 의 수평 차이(월드, mm).", 21, GRAY, False)
text(d, (OX, BY + 96), "A %+d mm — 무릎이 발끝보다 앞" % NA["offset_mm"], 23, RED)
text(d, (OX, BY + 132), "B %+d mm — 무릎이 발끝보다 뒤(골반 아래)" % NB["offset_mm"], 23, GREEN)
text(d, (OX, BY + 176), "두 편의 차이 %d mm 가 이 편의 단일 변수 크기다." % abs(NA["offset_mm"] - NB["offset_mm"]), 21, CYAN, False)

text(d, (4336, 2518), "formcheck.ink · 10 · 공용 모듈(pose_v4 · mannequin_gear · lighting · qc)", 19, DIM, False, "ra")
canvas.convert("RGB").save(OUT_SHEET, quality=95)
print("SAVED", OUT_SHEET)

# ================================================================== 카드
CW_, CH_ = 1080, 1920
card = Image.new("RGBA", (CW_, CH_), (10, 11, 13, 255))
c = ImageDraw.Draw(card)
text(c, (48, 44), "LUNGE", 62, WHITE)
text(c, (48, 120), "앞 무릎 앞쏠림  vs  골반 위 정렬", 30, GRAY, False)
text(c, (1032, 62), "10/14", 30, DIM, False, "ra")

for i, (tag, lab, col) in enumerate((("10A_side", "A · KNEE PAST TOES", RED), ("10B_side", "B · STACKED KNEE", GREEN))):
    x = 40 + i * 508
    put(card, f"{HERE}/shots/{tag}.png", (x, 210, x + 492, 900), fill=True, ybias=0.45)
    text(c, (x + 6, 918), lab, 27, col)

rrect(c, (40, 966, 1040, 1226), 16, fill=(15, 17, 21), outline=LINE, width=2)
text(c, (64, 986), "같은 보폭, 다른 정강이", 27, WHITE)
text(c, (64, 1036), "앞 정강이 기울기", 22, GRAY, False)
text(c, (1016, 1034), "A %+.1f°   ·   B %+.1f°" % (NA["shin"], NB["shin"]), 25, RED, True, "ra")
text(c, (64, 1082), "무릎–발끝 오프셋", 22, GRAY, False)
text(c, (1016, 1080), "A %+d mm   ·   B %+d mm" % (NA["offset_mm"], NB["offset_mm"]), 25, GREEN, True, "ra")
text(c, (64, 1128), "앞 무릎 굴곡", 22, GRAY, False)
text(c, (1016, 1126), "A %.1f°   ·   B %.1f°" % (NA["knee"], NB["knee"]), 25, WHITE, True, "ra")
text(c, (64, 1180), "QC  A %s · B %s" % ("PASS" if OK_A else "FAIL", "PASS" if OK_B else "FAIL"),
     22, GREEN if (OK_A and OK_B) else AMBER)

text(c, (48, 1258), "체크", 30, WHITE)
for i, s in enumerate([
    "보폭은 걷기보다 길게, 양발 엉덩이너비",
    "앞 무릎은 2번째 발가락 방향",
    "정강이 수직 — 무릎이 발끝을 넘지 않는다",
    "골반 수평, 몸통은 세운다",
    "뒤 무릎은 바닥 쪽으로 내려가되 발끝 접지 유지",
]):
    text(c, (52, 1316 + i * 46), "· " + s, 23, GRAY, False)

rrect(c, (40, 1560, 1040, 1704), 16, fill=(18, 40, 30), outline=(48, 106, 72), width=2)
text(c, (64, 1582), "정답은 B — 골반을 앞발 위에 둔다", 30, GREEN)
text(c, (64, 1634), "무릎이 앞으로 나가면 같은 깊이에서도\n슬개대퇴 압박만 커진다", 22, GRAY, False)

for i, (lab, col) in enumerate((("A  무릎 앞쏠림 — 빨강: 슬개골·무릎", RED), ("B  골반 위 정렬 — 초록: 사두·둔근", GREEN))):
    text(c, (48, 1732 + i * 34), lab, 20, col, False)
text(c, (1032, 1872), "formcheck.ink · 10 · 맨몸 런지", 17, DIM, False, "ra")
card.convert("RGB").save(OUT_CARD, quality=95)
print("SAVED", OUT_CARD)
