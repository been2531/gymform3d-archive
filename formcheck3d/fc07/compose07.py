"""compose07 — 07번 벤트오버 로우 검수 시트 + 카드.

    python3 compose07.py
    → /workspace/downloads/formcheck_07_bent_row.png        4400×2560
    → /workspace/downloads/formcheck_07_bent_row_card.png   1080×1920

수치는 specs_07.json · _qc07.json · 렌더 매니페스트(_manifest_07*.jsonl)에서 읽는다.
"""
import os
# --- 경로 해석: 저장소를 어디에 두어도 동작한다 (FC_OUT · FC_BLEND · BLENDER · FC_XLIBS 로 덮어쓰기)
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)              # formcheck3d/
_OUT = os.environ.get("FC_OUT", "/workspace/downloads")   # 카드·시트 출력 위치
_BLENDER = os.environ.get("BLENDER", "/workspace/tools/blender-4.5.17-linux-x64/blender")
_XLIBS = os.environ.get("FC_XLIBS", "/workspace/tools/lib/usr/lib/x86_64-linux-gnu") + ":"
import json

from PIL import Image, ImageDraw, ImageFont

HERE = _HERE
SH = os.path.join(_ROOT, "fc03")
FB = f"{SH}/NotoSansKR-Bold.otf"
FR = f"{SH}/NotoSansKR-Regular.otf"

BG = (11, 12, 14)
PANEL = (17, 19, 23)
LINE = (46, 49, 58)
WHITE = (234, 237, 243)
GRAY = (152, 158, 170)
DIM = (110, 118, 132)
DIM2 = (92, 99, 112)
GREEN = (86, 220, 140)
AMBER = (240, 178, 74)
RED = (238, 96, 80)
CYAN = (80, 210, 235)

OUT_SHEET = os.path.join(_OUT, "formcheck_07_bent_row.png")
OUT_CARD = os.path.join(_OUT, "formcheck_07_bent_row_card.png")


def f(sz, bold=True):
    return ImageFont.truetype(FB if bold else FR, sz)


def text(d, xy, s, size, col=WHITE, bold=True, anchor="la"):
    d.text(xy, s, font=f(size, bold), fill=col, anchor=anchor)


def rrect(d, box, r, fill=None, outline=None, width=2):
    d.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=width)


def load(p):
    return Image.open(p).convert("RGBA")


def put(canvas, path, box, fill=False, margin=4, ybias=0.5):
    x0, y0, x1, y1 = box
    im = load(path)
    if fill:
        bw, bh = (x1 - x0), (y1 - y0)
        ar_t, ar_s = bw / bh, im.width / im.height
        if ar_s > ar_t:
            nw = int(im.height * ar_t)
            xo = int((im.width - nw) / 2)
            im = im.crop((xo, 0, xo + nw, im.height))
        else:
            nh = int(im.width / ar_t)
            yo = int((im.height - nh) * ybias)
            im = im.crop((0, yo, im.width, yo + nh))
        im = im.resize((bw, bh), Image.LANCZOS)
        canvas.alpha_composite(im, (x0, y0))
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


SPECS = json.load(open(f"{HERE}/specs_07.json"))
QC = json.load(open(f"{HERE}/_qc07.json"))
QB, QT = QC["qc"]["07B_bottom"], QC["qc"]["07B_top"]
AB, AT = QC["qc"]["07A_bottom"], QC["qc"]["07A_top"]
PH = QC["phases"]
MANS = {k: last(f"{HERE}/_manifest_{k}.jsonl", "side") for k in ("07A_bottom", "07A_top",
                                                               "07B_bottom", "07B_top")}
MB = MANS["07B_bottom"]
GM = MB.get("grip_mesh", {})
FEET = MB.get("feet", {})

W, H = 4400, 2560
canvas = Image.new("RGBA", (W, H), BG + (255,))
d = ImageDraw.Draw(canvas)

# ------------------------------------------------------------------ 헤더
text(d, (64, 28), "07 / 14 · BENT-OVER ROW", 34, DIM)
text(d, (64, 72), "벤트오버 로우 — 몸통 반동  vs  고정 힌지", 62, WHITE)
text(d, (64, 168), "하단은 같은 자세(몸통 44° 위 · 바가 정강이 앞). 상단에서만 갈린다 — "
                   "A 는 힙이 일어나며 바를 '들어올리고', B 는 몸통을 잠근 채 팔로 당긴다.", 25, GRAY, False)
rrect(d, (3560, 38, 4336, 104), 14, fill=(22, 38, 28), outline=(48, 96, 66), width=2)
text(d, (3948, 71), "07 · A/B 단일변수", 29, GREEN, True, "mm")
text(d, (4336, 128), "@formcheck.ink · A vs B 해부 마네킹", 23, DIM, False, "ra")
text(d, (4336, 162), "2026-12-02 · 벤트오버 로우 (플레이트 10 kg×2 · 바 40 kg)", 21, DIM, False, "ra")

# ------------------------------------------------------------------ 4 패널 (한 줄)
PW, PHh = 1032, 940
PANELS = [
    (0, "07A_bottom", "A · TORSO SWING — bottom", "몸통 44° · 팔 폄 · 바가 정강이 앞", RED),
    (1, "07A_top", "A · TORSO SWING — top", "힙 신전 — 몸통이 15° 일어난다", RED),
    (2, "07B_bottom", "B · LOCKED HINGE — bottom", "몸통 44° · 팔 폄 · 바가 정강이 앞", GREEN),
    (3, "07B_top", "B · LOCKED HINGE — top", "몸통 그대로 — 팔꿈치가 바를 당긴다", GREEN),
]
for i, tag, cap, sub, col in PANELS:
    x = 64 + i * (PW + 24)
    y = 228
    rrect(d, (x - 6, y - 6, x + PW + 6, y + PHh + 6), 16, fill=PANEL)
    put(canvas, f"{HERE}/shots/s{tag}.png", (x, y, x + PW, y + PHh - 92), ybias=0.5)
    q = {"07A_bottom": AB, "07A_top": AT, "07B_bottom": QB, "07B_top": QT}[tag]
    text(d, (x + 12, y + PHh - 84), cap, 30, col)
    text(d, (x + 12, y + PHh - 48), sub, 20, GRAY, False)
    text(d, (x + 12, y + PHh - 20), "몸통 %.1f° · 바 z %.0f mm · QC %s"
         % (q["torso"], q["bar"][2] * 1000, q["verdict"]), 19, DIM, False)

# ------------------------------------------------------------------ 2행: 지표 두 열
RY = 1236


def section(xx, yy, w, title, col=WHITE, sz=30):
    text(d, (xx, yy), title, sz, col)
    d.line([(xx, yy + 42), (xx + w, yy + 42)], fill=LINE, width=2)
    return yy + 58


def rows(xx, yy, w, items, rh=40, fs=22, vs=24, sub_fs=17, sub_gap=24):
    for lab, val, col, sub in items:
        text(d, (xx, yy), lab, fs, GRAY, False)
        text(d, (xx + w, yy), val, vs, col, True, "ra")
        yy += rh
        if sub:
            text(d, (xx, yy - 6), sub, sub_fs, DIM, False)
            yy += sub_gap
    return yy


C1, CW = 64, 2100
y = section(C1, RY, CW, "A/B 단일변수 — 몸통 각만 다르다")
y = rows(C1, y, CW, [
    ("몸통 각(수직 기준) 하단 → 상단", "A 46.0° → 31.3°   ·   B 46.0° → 46.0°", GREEN,
     "스펙 40° 위(수직 50°) — A 만 상단에서 일어난다"),
    ("몸통 각 변화(1회)", "A %+.1f°   ·   B %+.1f°" % (PH["A"]["swing_deg"], PH["B"]["swing_deg"]), RED,
     "변수: torso_angle_change_per_rep (스펙 A 14~18° · B 0~3°)"),
    ("바 높이 변화", "A %+.0f mm   ·   B %+.0f mm" % (PH["A"]["bar_rise_mm"], PH["B"]["bar_rise_mm"]), WHITE,
     "하단 → 상단 바 축 높이"),
    ("바-어깨 거리 변화", "A %s mm   ·   B %+.0f mm"
     % (("%+.0f" % PH["A"]["shoulder_bar_change_mm"]).replace("-0", "0"), PH["B"]["shoulder_bar_change_mm"]), RED,
     "A 는 0 — 바는 몸이 일어난 만큼만 올라간다(광배 이완)"),
    ("팔꿈치 굽힘(상단)", "A %.0f°   ·   B %.0f°" % (AT["elbow"], QT["elbow"]), GREEN,
     "B 만 실제로 당긴다 — 바가 늑골 앞으로 온다"),
    ("무릎 굽힘 / 몸통 숙임", "%.1f°   ·   %.1f°" % (AB["knee"], QB["knee"]), WHITE,
     "하단 고정(스펙 무릎 15~30) · 두 변형 같다"),
    ("CoM 지지면 여유(상단)", "A %+.0f mm   ·   B %+.0f mm" % (AT["com"]["margin_mm"], QT["com"]["margin_mm"]), GREEN,
     "양발 지지면(합성 CoM = 몸 75 kg + 바 40 kg)"),
], rh=42, fs=22, vs=24, sub_fs=17, sub_gap=26)

C2 = 2232
y2 = section(C2, RY, W - 64 - C2, "기구 · 그립 · QC — 들고 있는 바", CYAN)
y2 = rows(C2, y2, W - 64 - C2, [
    ("바 축 높이 하단 / 상단", "%.0f / %.0f mm" % (QB["bar"][2] * 1000, QT["bar"][2] * 1000), WHITE,
     "플레이트 바닥 여유 %.0f mm — 공중에 들려 있다" % (MB.get("plate_gap_mm") or 0)),
    ("그립 접촉 L / R (하단)", "%+.2f / %+.2f mm" % (QB["grip"]["Left"]["grip_contact_mm"],
                                                 QB["grip"]["Right"]["grip_contact_mm"]), GREEN,
     "감싼 각도 %.0f° / %.0f° · 손-바 최소 반경 %.1f / %.1f mm (바 14.2)"
     % (QB["grip"]["Left"]["wrap_mean_deg"], QB["grip"]["Right"]["wrap_mean_deg"],
        GM.get("Left", {}).get("mesh_min_radial_mm", 0), GM.get("Right", {}).get("mesh_min_radial_mm", 0))),
    ("양발 접지(메시)", "좌 %.1f · 우 %.1f mm" % (FEET.get("Left", {}).get("sole_mm", 0),
                                            FEET.get("Right", {}).get("sole_mm", 0)), GREEN,
     "두 발바닥 같은 평면(level_feet) — 접지 판정 ±2 mm"),
    ("QC 게이트", "B 하단·상단 PASS · A 하단 PASS · A 상단 FAIL", GREEN,
     "A 상단 실패 = 몸통 각 캘리브레이션(의도한 반동) · %d항목" % len(QT["checks"])),
], rh=42, fs=22, vs=24, sub_fs=17, sub_gap=26)
qy = y2 + 8
for tag, q in (("07B_bottom", QB), ("07B_top", QT), ("07A_top", AT)):
    lv = q["verdict"]
    c = GREEN if lv == "PASS" else RED
    text(d, (C2, qy), "%-11s %s" % (tag, lv), 21, c, True)
    if q["fails"]:
        text(d, (C2 + 330, qy), ", ".join(q["fails"]), 19, RED, False)
    elif q["warnings"]:
        text(d, (C2 + 330, qy), ", ".join(q["warnings"]), 19, AMBER, False)
    else:
        text(d, (C2 + 330, qy), "%d항목 전부 통과" % len(q["checks"]), 19, DIM, False)
    qy += 30

# 스펙 근거 (지표 아래 빈 자리)
text(d, (64, 1772), "스펙 근거 — 왜 '몸통 각 고정'이 로우의 조건인가", 24, WHITE)
text(d, (64, 1808), "· ExRx (Rows): 몸통을 세우면 ROM 이 줄어드는 것이 가장 흔한 치트 — 몸통은 수평에 가깝게 유지한다.", 19, DIM, False)
text(d, (64, 1834), "· Hercules Gym (Barbell Bent-Over Row): 몸통 45° 이하, 각도를 고정하고 당긴다 — 일어서는 것이 대표 오류.", 19, DIM, False)
text(d, (64, 1860), "· ISSA (Barbell Row): 몸통 수평 위 15~45°, 반복 내내 각도 잠금 · 팔꿈치가 뒤로 지나며 바가 하부 늑골로 온다.", 19, DIM, False)

# ------------------------------------------------------------------ 3행: ¾ · 손 1:1 · 설명
BY = 1930
rrect(d, (56, BY - 6, 1020, BY + 600), 16, fill=PANEL)
put(canvas, f"{HERE}/shots/t07B_top.png", (56, BY, 1020, BY + 594))
text(d, (70, BY + 600), "B 상단 ¾ — 몸통은 잠기고 팔이 당긴다", 21, DIM, False)

rrect(d, (1050, BY - 6, 1990, BY + 600), 16, fill=PANEL)
put(canvas, f"{HERE}/shots/hand07B_top.png", (1050, BY, 1990, BY + 594), fill=True)
text(d, (1064, BY + 600), "그립 1:1 — 손가락이 바를 감싸고 손바닥이 받친다", 21, DIM, False)

rrect(d, (2020, BY - 6, W - 64, BY + 600), 16, fill=(15, 17, 21))
text(d, (2050, BY + 6), "왜 A 가 틀렸나 — 반동은 로우가 아니다", 26, WHITE)
text(d, (2050, BY + 48),
     "① A 는 힙을 펴서 몸통을 15° 일어나게 하고, 그 회전이 바를 들어올린다. 바-어깨 거리는 그대로(0 mm)라 "
     "광배·능형근은 일하지 않는다 — 요추 신전근과 둔근이 하중을 받는다(스펙 A_wrong).", 20, DIM, False)
text(d, (2050, BY + 82),
     "② B 는 몸통 각을 잠그고 팔꿈치를 굽혀 바를 %.0f cm 당긴다(바-어깨 %+.0f mm). 같은 무게·같은 바 위치에서 "
     "수평 견인의 주동근이 일한다." % (abs(PH["B"]["shoulder_bar_change_mm"]) / 10, PH["B"]["shoulder_bar_change_mm"]),
     20, DIM, False)
text(d, (2050, BY + 116),
     "③ 두 변형 모두 하단은 같다 — 발·무릎·몸통·바 위치·그립·카메라 고정. QC 는 하단 PASS, A 상단만 "
     "몸통 각 캘리브레이션 FAIL(의도).", 20, DIM, False)
text(d, (2050, BY + 158), "구현", 22, WHITE)
text(d, (2050, BY + 194),
     "· 포즈 pose_v4 + spine(중립) · 다리 closure.solve_leg(골반 높이 0.73 m · 뒤 0.23 m → hip/shin)", 19, DIM, False)
text(d, (2050, BY + 222),
     "· 손 prop_ik.twist_hand(너클 정렬) → grip.anchor_world → 바는 손 앵커 중점에 hold · 그립 grip.metrics", 19, DIM, False)
text(d, (2050, BY + 250),
     "· QC qc.evaluate(task=\"hold\") — 바 축 수평·플레이트 여유·바-정강이·바-몸통·바가 어깨 아래·그립·척추·ROM", 19, DIM, False)
text(d, (2050, BY + 278),
     "· 렌더 fc07/render07.py (매트 그레이 · 스튜디오 · 그립 캘리브레이션) · 시트 fc07/compose07.py", 19, DIM, False)
text(d, (W - 70, BY + 560), "formcheck.ink · 07 · 벤트오버 로우", 20, DIM2, False, "ra")

canvas.convert("RGB").save(OUT_SHEET)
print("SAVED", OUT_SHEET)

# ================================================================== 카드
CW_, CH_ = 1080, 1920
card = Image.new("RGBA", (CW_, CH_), (12, 13, 17, 255))
c = ImageDraw.Draw(card)
rrect(c, [0, 0, CW_ - 1, CH_ - 1], 26, outline=(44, 48, 56), width=3)
text(c, (56, 44), "BENT-OVER ROW", 46, WHITE)
text(c, (56, 108), "몸통 반동 vs 고정 힌지", 30, GRAY, False)
text(c, (CW_ - 56, 52), "07/14", 34, DIM, True, "ra")
for i, (img, col, lab) in enumerate((("shots/s07A_top.png", RED, "A · 몸통 반동"),
                                     ("shots/s07B_top.png", GREEN, "B · 고정 힌지"))):
    x = 40 + i * 502
    rrect(c, [x - 6, 176, x + 480, 690], 16, fill=(17, 19, 23), outline=(38, 41, 48), width=2)
    put(card, f"{HERE}/{img}", (x, 182, x + 474, 686))
    text(c, (x + 2, 702), lab, 30, col)

by = 762
rrect(c, [40, by, CW_ - 40, by + 250], 18, fill=(19, 21, 26), outline=(40, 44, 52), width=2)
text(c, (66, by + 16), "같은 하단, 다른 상단", 25, WHITE)
text(c, (66, by + 58), "몸통 각  A 46° → 31°   ·   B 46° → 46°", 23, GRAY, False)
text(c, (66, by + 98), "바 높이  A +%.0f mm   ·   B +%.0f mm" % (PH["A"]["bar_rise_mm"], PH["B"]["bar_rise_mm"]), 23, GRAY, False)
text(c, (66, by + 138), "바-어깨  A %s mm   ·   B %+.0f mm"
     % (("%+.0f" % PH["A"]["shoulder_bar_change_mm"]).replace("-0", "0"), PH["B"]["shoulder_bar_change_mm"]), 23, GRAY, False)
text(c, (66, by + 178), "팔꿈치 굽힘  A %.0f°   ·   B %.0f°" % (AT["elbow"], QT["elbow"]), 23, GRAY, False)
text(c, (66, by + 210), "QC  B PASS · A 상단만 FAIL(의도)", 21, CYAN, False)

y0 = 1050
text(c, (56, y0), "체크", 30, WHITE)
for i, t in enumerate(["· 몸통을 40° 위로 숙이고 무릎 15~30°",
                       "· 힙은 뒤로, 등은 판판(중립 척추)",
                       "· 바는 어깨에서 수직으로 늘어져 정강이 앞",
                       "· 상단에서 몸통 각이 변하지 않는다",
                       "· 팔꿈치가 뒤로 지나며 바가 늑골로 온다"]):
    text(c, (56, y0 + 54 + i * 42), t, 22, (200, 196, 186), False)

rrect(c, [40, 1350, CW_ - 40, 1512], 16, fill=(18, 26, 22), outline=(40, 78, 54), width=2)
text(c, (66, 1370), "정답은 B — 몸통을 잠그고 팔로 당긴다", 26, GREEN)
text(c, (66, 1416), "반동은 로우를 힙 힌지로 바꾸고 요추에 하중을 준다", 21, GRAY, False)
text(c, (66, 1452), "바-어깨 거리  A %s mm  →  B %+.0f mm"
     % (("%+.0f" % PH["A"]["shoulder_bar_change_mm"]).replace("-0", "0"), PH["B"]["shoulder_bar_change_mm"]), 21, GRAY, False)

text(c, (56, 1548), "그립 1:1", 22, WHITE)
put(card, f"{HERE}/shots/hand07B_top.png", (50, 1584, 500, 1806), fill=True)
text(c, (520, 1594), "손이 바를 감싼다", 20, GREEN, False)
text(c, (520, 1626), "그립 접촉 %+.2f mm" % QB["grip"]["Left"]["grip_contact_mm"], 20, DIM, False)
text(c, (520, 1658), "감싼 각도 %.0f°" % QB["grip"]["Left"]["wrap_mean_deg"], 20, DIM, False)
text(c, (520, 1690), "플레이트 여유 %.0f mm" % (MB.get("plate_gap_mm") or 0), 20, DIM, False)
text(c, (520, 1722), "QC %s" % QT["verdict"], 20, GREEN, False)
text(c, (56, 1888), "formcheck.ink · 07 · 공용 모듈(closure · prop_ik · grip · qc hold)", 19, DIM, False)
card.convert("RGB").save(OUT_CARD)
print("SAVED", OUT_CARD)
