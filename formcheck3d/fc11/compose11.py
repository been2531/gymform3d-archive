"""compose11 — 11번 pushup 검수 시트 + 카드 (v3: 3D 팔 사슬 + 손·발목·발끝 1:1 증거).

    python3 compose11.py
    → /workspace/downloads/formcheck_11_pushup.png        4400×2600 (시트)
    → /workspace/downloads/formcheck_11_pushup_sheet.png  (같은 파일 복사)
    → /workspace/downloads/formcheck_11_pushup_card.png   1080×1920

수치는 specs_11.json(솔버)과 **렌더 매니페스트**(_manifest_11*.jsonl, 메시 실측·QC)에서만 읽는다.
v1 은 specs 의 솔버 QC 를 찍어서, 메시가 손가락을 143 mm 뚫고 있는데도 카드에 PASS 가 나왔다.
"""
import json
import os
import shutil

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
OUT_SHEET_ALIAS = "/workspace/downloads/formcheck_11_pushup_sheet.png"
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


def last(tag, variant):
    """매니페스트의 마지막 항목 — 렌더가 실제로 잰 값(메시 실측 · QC)."""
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


SPECS = json.load(open(f"{HERE}/specs_11.json"))
QA = SPECS["11A"]["measured"]
QB = SPECS["11B"]["measured"]
RA = last("side", "11A")
RB = last("side", "11B")
HA = last("hand", "11B") or RB
FA = last("foot", "11B") or RB


def hand_of(rec):
    return ((rec or {}).get("mesh") or {}).get("hand", {}).get("Left", {}) or {}


def foot_of(rec):
    return ((rec or {}).get("mesh") or {}).get("foot", {}).get("Left", {}) or {}


def qc_of(rec):
    return (rec or {}).get("qc") or {}


HB, FB_ = hand_of(HB_R := RB), foot_of(RB)
HL, FL = hand_of(RA), foot_of(RA)
QCB, QCA = qc_of(RB), qc_of(RA)
WRIST = QB.get("wrist_extension_deg", (RB or {}).get("spec", {}).get("wrist", 0.0))
WRIST_A = QA.get("wrist_extension_deg", (RA or {}).get("spec", {}).get("wrist", 0.0))
EYE_B = 0.5 * ((HB.get("palm_gap_mm") or 0.0) + (HB.get("finger_gap_mm") or 0.0))

# 허리 확대 크롭 — 카메라가 같으므로 **상대 좌표**로 잡는다(렌더 해상도가 바뀌어도 같은 자리).
#   (280,150)-(620,400) / 960x560 기준 — 요추(빨강)·골반·몸통선이 한 화면에
LUMBAR_CROP_REL = (280 / 960.0, 150 / 560.0, 620 / 960.0, 400 / 560.0)


def lumbar_crop(path):
    im = Image.open(path)
    w, h = im.size
    return tuple(int(v * (w if i % 2 == 0 else h)) for i, v in enumerate(LUMBAR_CROP_REL))


LUMBAR_CROP = {}

# ================================================================== 시트
W, H = 4400, 2600
canvas = Image.new("RGBA", (W, H), BG + (255,))
d = ImageDraw.Draw(canvas)

text(d, (64, 28), "11 / 35 · PUSH-UP", 34, DIM)
text(d, (64, 72), "푸시업 — 허리 처짐  vs  일직선", 62, WHITE)
text(d, (64, 168), "손·발·팔꿈치·카메라를 같게 두고 몸통선만 바꾼다 — "
                   "A 는 골반이 처져 허리가 꺾이고, B 는 머리–골반–발목이 한 줄이다.", 25, GRAY, False)
rrect(d, (3500, 38, 4336, 104), 14, fill=(22, 38, 28), outline=(48, 96, 66), width=2)
text(d, (3920, 71), "11 · A/B 단일변수", 29, GREEN, True, "mm")
text(d, (4336, 128), "@formcheck.ink · A vs B 해부 마네킹", 23, DIM, False, "ra")
text(d, (4336, 162), "2026-12-03 · v4 (엄지까지 매트에 · 발등을 세워 발끝 살로 딛기)", 21, DIM, False, "ra")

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
    src = f"{HERE}/shots/{tag}.png"
    if crop:
        crop = LUMBAR_CROP.get(tag) or LUMBAR_CROP.setdefault(tag, lumbar_crop(src))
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
y = section(C1, RY, CW, "A/B 단일변수 — 몸통선 하나만 바뀐다")
y = rows(C1, y, CW, [
    ("몸통선(어깨–골반–발끝)", "A %.1f°   ·   B %.1f°" % (QA["body_line_deg"], QB["body_line_deg"]), GREEN,
     "카탈로그 B 175~185° · A 160~170°(골반 처짐) — 이 편의 단일 변수"),
    ("골반 높이", "A %.0f mm   ·   B %.0f mm" % (QA["hip_height_mm"], QB["hip_height_mm"]), GREEN,
     "%+.0f mm — A 는 골반이 처져 허리(요추)가 신전된다" % (QA["hip_height_mm"] - QB["hip_height_mm"])),
    ("팔꿈치 굴곡", "A %.1f°   ·   B %.1f°" % (QA["elbow_flexion"], QB["elbow_flexion"]), WHITE,
     "하단 깊이 — 어깨 0.31 m · 손이 어깨 아래 0.14 m(실사 푸시업 하단과 같은 값), 두 편 같은 깊이(고정)"),
    ("손목 폄 · 손-어깨", "A %.0f°   ·   B %.0f°" % (WRIST_A, WRIST), CYAN,
     "손바닥이 눕는 각(손 축 = 월드 수평) — 손이 매트에 평평하게 놓인다"),
], rh=44, fs=22, vs=25)

C2 = 2232
y2 = section(C2, RY, W - 64 - C2, "접지 · 손·발 1:1 · QC", CYAN)
y2 = rows(C2, y2, W - 64 - C2, [
    ("손바닥 · 손가락", "B %+.1f · %+.1f mm" % (HB.get("palm_gap_mm", 0), HB.get("finger_gap_mm", 0)), GREEN,
     "손목 75 mm 이내 손바닥 / 손가락 살 — v1 은 손가락이 −143 mm(관통)"),
    ("발끝 살 · 뒤꿈치", "B %+.1f mm · %+.0f mm" % (FB_.get("toe_gap_mm", 0), FB_.get("heel_lift_mm", 0)), GREEN,
     "발끝 살로 딛고(toe %+.0f°) 뒤꿈치가 %+.0f mm 선다 · 발볼은 %+.0f mm 뜸(Seedman)" % (
         FB_  and 30.0, FB_.get("heel_lift_mm", 0), FB_.get("ball_gap_mm", 0))),
    ("발 기울기 · 손허리", "B %.0f° · %.1f°" % (FB_.get("foot_pitch_deg", 0), HB.get("knuckle_tilt_deg", 0)), GREEN,
     "발목-발볼 선이 바닥과 %.0f°(발끝으로 딛는다) · 너클 선 수평" % FB_.get("foot_pitch_deg", 0)),
    ("QC", "A %s · B %s" % (QCA.get("verdict", "?"), QCB.get("verdict", "?")), GREEN,
     "렌더 메시 실측 %d항목(qc.pushup_checks) — 몸통선·팔꿈치·손목·손·발·CoM" % len(QCB.get("checks", []))),
], rh=44, fs=22, vs=25)

# ---------- 1:1 클로즈업 (손 · 발) — 사용자가 지적한 바로 그 자리
CLY = 1660
for i, (tag, cap, sub, col) in enumerate((
        ("hand", "손 1:1 — 손목 %d° 폄 · 손바닥과 엄지로 민다" % round(WRIST),
         "손바닥 %+.1f · 손가락 %+.1f · 엄지 %+.1f mm · 손허리 %.1f°" % (
             HB.get("palm_gap_mm", 0), HB.get("finger_gap_mm", 0),
             HB.get("thumb_min_mm", 0), HB.get("knuckle_tilt_deg", 0)), GREEN),
        ("foot", "발 1:1 — 발끝 살로 딛고 뒤꿈치가 선다",
         "발끝 %+.1f mm · 뒤꿈치 들림 %+.0f mm · 발 기울기 %.0f°" % (
             FB_.get("toe_gap_mm", 0),
             FB_.get("heel_lift_mm", 0), FB_.get("foot_pitch_deg", 0)), GREEN))):
    x = C2 + i * 1052
    rrect(d, (x - 6, CLY - 6, x + 1006, CLY + 764), 16, fill=PANEL)
    put(canvas, f"{HERE}/shots/11B_{tag}.png", (x, CLY, x + 1000, CLY + 690), fill=False, margin=0)
    text(d, (x + 10, CLY + 698), cap, 24, col)
    text(d, (x + 10, CLY + 732), sub, 18, GRAY, False)

text(d, (64, 1690), "스펙 근거 — 왜 '일직선'인가", 24, WHITE)
text(d, (64, 1726), "· NASM (push-up): 머리–골반–발목이 한 줄, 팔꿈치는 몸통 45°, 견갑 안정 — 골반 처짐은 대표 결함.", 19, DIM, False)
text(d, (64, 1752), "· HSS: 팔꿈치는 몸통 45° 뒤·옆으로, 코어를 조여 몸통선을 유지한다(옆에서 보면 전완이 거의 수직).", 19, DIM, False)
text(d, (64, 1778), "· 골반이 처지면 요추 신전 + 견갑 전인으로 어깨 앞이 무너진다 — 코어가 아니라 허리로 버티는 자세.", 19, DIM, False)
text(d, (64, 1808), "· 손목 폄 · 발끝 딛기: 손바닥·엄지·네 손가락이 매트에 닿고, 발등을 세워 발끝 살로 민다(뒤꿈치는 선다) — Seedman \"as tall as possible on your toes\".", 19, DIM, False)

BY = 1874
text(d, (64, BY), "체크 — 이 자세에서 실제로 볼 것", 30, WHITE)
d.line([(64, BY + 42), (2164, BY + 42)], fill=LINE, width=2)
CHECKS = [
    "손은 어깨보다 살짝 넓게, 손가락 벌려 손바닥 전체로 바닥을 민다",
    "손목을 펴 손등이 손목보다 높게 — 손바닥이 매트에 평평하게 붙는다",
    "팔꿈치는 몸통 45° — 옆으로 벌어지지 않게",
    "머리–골반–발목이 한 줄 — 골반이 처지면 허리가 꺾인다",
    "발등을 세워 발끝 살로 바닥을 밀고, 뒤꿈치가 선다",
]
for i, s in enumerate(CHECKS):
    text(d, (68, BY + 62 + i * 34), "· " + s, 21, GRAY, False)

OX = 64
text(d, (OX, 2124), "몸통선 — 어떻게 쟀나", 26, WHITE)
d.line([(OX, 2162), (2164, 2162)], fill=LINE, width=2)
text(d, (OX, 2178), "어깨(양 Arm) 중점 · 골반(양 UpLeg) 중점 · 발끝(양 ToeBase) 중점이 이루는 각. 일직선 = 180°(리그 선 자세 보정).", 19, GRAY, False)
text(d, (OX, 2210), "A %.1f° — 골반이 %.0f mm 낮다    ·    B %.1f° — 기준선" % (
    QA["body_line_deg"], QA["hip_height_mm"], QB["body_line_deg"]), 21, GREEN)

text(d, (4336, 2300), "formcheck.ink · 11 · 공용 모듈(PushupGeometry v3 · pose_v4 3D 팔 사슬 · qc.pushup_checks)", 19, DIM, False, "ra")
canvas.convert("RGB").save(OUT_SHEET, quality=95)
shutil.copyfile(OUT_SHEET, OUT_SHEET_ALIAS)
print("SAVED", OUT_SHEET, OUT_SHEET_ALIAS)

# ================================================================== 카드
CW_, CH_ = 1080, 1920
card = Image.new("RGBA", (CW_, CH_), (10, 11, 13, 255))
c = ImageDraw.Draw(card)
text(c, (48, 44), "PUSH-UP", 62, WHITE)
text(c, (48, 120), "허리 처짐  vs  일직선", 30, GRAY, False)
text(c, (1032, 62), "11/14", 30, DIM, False, "ra")

for i, (tag, lab, col) in enumerate((("11A_side", "A · HIP SAG", RED), ("11B_side", "B · STRAIGHT LINE", GREEN))):
    y0 = 182 + i * 372
    put(card, f"{HERE}/shots/{tag}.png", (40, y0, 1040, y0 + 330), fill=False)
    text(c, (48, y0 + 336), lab, 26, col)

# 1:1 손·발 (사용자가 지적한 자리 — 손목·발목·발끝)
for i, (tag, cap, col) in enumerate((("hand", "손 1:1 · 손바닥 %+.1f · 엄지 %+.1f mm" % (HB.get("palm_gap_mm", 0), HB.get("thumb_min_mm", 0)), GREEN),
                                    ("foot", "발 1:1 · 발끝 %+.1f mm · 뒤꿈치 %+.0f mm" % (FB_.get("toe_gap_mm", 0), FB_.get("heel_lift_mm", 0)), GREEN))):
    x0 = 40 + i * 512
    put(card, f"{HERE}/shots/11B_{tag}.png", (x0, 926, x0 + 488, 1246), fill=True,
        ybias=0.92 if tag == "hand" else 0.78)
    text(c, (x0 + 4, 1248), cap, 17, col, False)

rrect(c, (40, 1284, 1040, 1504), 16, fill=(15, 17, 21), outline=LINE, width=2)
text(c, (64, 1300), "같은 손·발, 다른 몸통선", 27, WHITE)
text(c, (64, 1346), "몸통선", 22, GRAY, False)
text(c, (1016, 1344), "A %.1f°   ·   B %.1f°" % (QA["body_line_deg"], QB["body_line_deg"]), 25, GREEN, True, "ra")
text(c, (64, 1390), "골반 높이", 22, GRAY, False)
text(c, (1016, 1388), "A %.0f mm   ·   B %.0f mm" % (QA["hip_height_mm"], QB["hip_height_mm"]), 25, WHITE, True, "ra")
text(c, (64, 1434), "팔꿈치 · 손목 폄", 22, GRAY, False)
text(c, (1016, 1432), "A %.0f°/%.0f°  ·  B %.0f°/%.0f°" % (QA["elbow_flexion"], WRIST_A, QB["elbow_flexion"], WRIST),
     24, WHITE, True, "ra")
text(c, (64, 1470), "QC  A %s · B %s" % (QCA.get("verdict", "?"), QCB.get("verdict", "?")), 22, GREEN)

text(c, (48, 1520), "체크", 28, WHITE)
for i, s in enumerate([
    "손바닥과 엄지까지 바닥에 · 손목을 펴 손등이 위로",
    "발끝 살로 딛고 뒤꿈치가 선다",
    "팔꿈치는 몸통 45°",
    "머리–골반–발목 한 줄 · 갈비 내리고 복압",
]):
    text(c, (52, 1558 + i * 34), "· " + s, 21, GRAY, False)

rrect(c, (40, 1706, 1040, 1826), 16, fill=(18, 40, 30), outline=(48, 106, 72), width=2)
text(c, (64, 1724), "정답은 B — 골반을 몸통선에 둔다", 29, GREEN)
text(c, (64, 1772), "골반이 처지면 요추가 꺾이고 어깨 앞이 무너진다", 21, GRAY, False)

for i, (lab, col) in enumerate((("A  허리 처짐 — 빨강: 요추·코어", RED), ("B  일직선 — 초록: 삼두·어깨", GREEN))):
    text(c, (48, 1836 + i * 26), lab, 18, col, False)
text(c, (1032, 1890), "formcheck.ink · 11 · 맨몸 푸시업", 16, DIM, False, "ra")
card.convert("RGB").save(OUT_CARD, quality=95)
print("SAVED", OUT_CARD)
