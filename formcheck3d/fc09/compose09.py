"""compose09 — 09번 루마니안 데드리프트 검수 시트 + 카드.

    python3 compose09.py
    → /workspace/downloads/formcheck_09_rdl.png        4400×2560
    → /workspace/downloads/formcheck_09_rdl_card.png   1080×1920
"""
import json
import os

from PIL import Image, ImageDraw, ImageFont

HERE = "/workspace/work/avsb/fc09"
SH = "/workspace/work/avsb/fc03"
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

OUT_SHEET = "/workspace/downloads/formcheck_09_rdl.png"
OUT_CARD = "/workspace/downloads/formcheck_09_rdl_card.png"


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


QC = json.load(open(f"{HERE}/_qc09.json"))
QA, QB = QC["qc"]["09A_bottom"], QC["qc"]["09B_bottom"]
PH = QC["phases"]
DA = PH["delta"]
MA = last(f"{HERE}/shots/s09A_bottom.png.jsonl", "side")
MBB = last(f"{HERE}/shots/s09B_bottom.png.jsonl", "side")
GM = MBB.get("grip_mesh", {})
FEET = MBB.get("feet", {})

W, H = 4400, 2560
canvas = Image.new("RGBA", (W, H), BG + (255,))
d = ImageDraw.Draw(canvas)

# ------------------------------------------------------------------ 헤더
text(d, (64, 28), "09 / 35 · ROMANIAN DEADLIFT", 34, DIM)
text(d, (64, 72), "루마니안 데드리프트 — 무릎 굽힘(스쿼트)  vs  힙 힌지", 62, WHITE)
text(d, (64, 168), "깊이(바 높이)·바-넙다리 거리·발·척추·카메라를 같게 두고, 무릎 굽힘과 골반 후방 이동만 바꾼다 — "
                   "A 는 앉아 내리고, B 는 엉덩이를 뒤로 보낸다.", 25, GRAY, False)
rrect(d, (3560, 38, 4336, 104), 14, fill=(22, 38, 28), outline=(48, 96, 66), width=2)
text(d, (3948, 71), "09 · A/B 단일변수", 29, GREEN, True, "mm")
text(d, (4336, 128), "@formcheck.ink · A vs B 해부 마네킹", 23, DIM, False, "ra")
text(d, (4336, 162), "2026-12-02 · RDL (바 20 kg + 10 kg×4 = 60 kg · 325 mm 판)", 21, DIM, False, "ra")

# ------------------------------------------------------------------ 4 패널 (한 줄)
PW, PHh = 1032, 940
PANELS = [
    (0, "09A_bottom", "side", "A · KNEE BEND / SQUAT — 측면", "무릎 45° · 골반 뒤 52 mm · 몸통 22°", RED),
    (1, "09A_bottom", "three", "A · KNEE BEND / SQUAT — ¾", "정강이가 앞으로 — 대퇴사두가 일한다", RED),
    (2, "09B_bottom", "side", "B · HIP HINGE — 측면", "무릎 19° · 골반 뒤 179 mm · 몸통 29°", GREEN),
    (3, "09B_bottom", "three", "B · HIP HINGE — ¾", "정강이 수직 — 엉덩이가 뒤로", GREEN),
]
for i, tag, kind, cap, sub, col in PANELS:
    x = 64 + i * (PW + 24)
    y = 228
    rrect(d, (x - 6, y - 6, x + PW + 6, y + PHh + 6), 16, fill=PANEL)
    fname = {"side": f"s{tag}.png", "three": f"t{tag}.png"}[kind]
    put(canvas, f"{HERE}/shots/{fname}", (x, y, x + PW, y + PHh - 92), ybias=0.5)
    q = QA if tag.startswith("09A") else QB
    text(d, (x + 12, y + PHh - 84), cap, 30, col)
    text(d, (x + 12, y + PHh - 48), sub, 20, GRAY, False)
    text(d, (x + 12, y + PHh - 20), "무릎 %.1f° · 골반 뒤 %.0f mm · 바 z %.0f mm · QC %s"
         % (q["knee"], q["hip_back_mm"], q["bar"][2] * 1000, q["verdict"]), 19, DIM, False)

# ------------------------------------------------------------------ 2행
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
y = section(C1, RY, CW, "A/B 단일변수 — 무릎과 골반, 둘 다 바뀐다(한 동작의 두 짝)")
y = rows(C1, y, CW, [
    ("무릎 굴곡", "A %.1f°   ·   B %.1f°" % (QA["knee"], QB["knee"]), RED,
     "카탈로그 A 40~50°(스쿼트화) · B 15~22°(살짝 굽힌 채 고정)"),
    ("골반 후방 이동", "A %+.0f mm   ·   B %+.0f mm" % (QA["hip_back_mm"], QB["hip_back_mm"]), GREEN,
     "카탈로그 A 40~70 mm · B 150~210 mm — 엉덩이가 뒤로 가야 햄스트링이 늘어난다"),
    ("몸통 기울기(측정)", "A %.1f°   ·   B %.1f°" % (QA["torso"], QB["torso"]), WHITE,
     "깊이를 같게 두면 B 가 %+.0f° 더 숙는다 — 무릎 대신 고관절이 깊이를 만든다" % DA["torso_deg"]),
    ("바 축 높이", "A %.0f mm   ·   B %.0f mm" % (QA["bar"][2] * 1000, QB["bar"][2] * 1000), WHITE,
     "공통 깊이(고정) · 플레이트 바닥 여유 %.0f mm" % (MBB.get("plate_gap_mm") or 0)),
    ("바-넙다리 거리", "A %+.0f mm   ·   B %+.0f mm" % (QA["thigh_gap_mm"], QB["thigh_gap_mm"]), GREEN,
     "공통(고정) — 바가 다리에 붙어 내려간다(넙다리 뼈선에서 잰 값, 표면 여유 ~10 mm)"),
    ("CoM 지지면 여유", "A %+.0f mm   ·   B %+.0f mm" % (QA["com"]["margin_mm"], QB["com"]["margin_mm"]), GREEN,
     "몸 75 kg + 바 60 kg · A 는 바가 앞으로 나가 여유가 줄어든다"),
], rh=42, fs=22, vs=24, sub_fs=17, sub_gap=26)

C2 = 2232
y2 = section(C2, RY, W - 64 - C2, "척추 · 그립 · QC — 60 kg 바", CYAN)
y2 = rows(C2, y2, W - 64 - C2, [
    ("요추 굴곡(중립 유지)", "A %.1f°   ·   B %.1f°" % (QA["spine"]["lumbar_flex_deg"], QB["spine"]["lumbar_flex_deg"]), GREEN,
     "한계 10° — 힙 힌지는 허리가 아니라 고관절에서 접힌다"),
    ("그립", "오버핸드 · 어깨너비", GREEN,
     "손-바 최소 반경 %.1f / %.1f mm · 감싼 각도 %.0f°" % (GM.get("Left", {}).get("mesh_min_radial_mm", 0),
                                                     GM.get("Right", {}).get("mesh_min_radial_mm", 0),
                                                     QB["grip"]["Left"]["wrap_mean_deg"])),
    ("양발 접지(메시)", "좌 %.1f · 우 %.1f mm" % (FEET.get("Left", {}).get("sole_mm", 0),
                                            FEET.get("Right", {}).get("sole_mm", 0)), GREEN,
     "두 발바닥 같은 평면 · 발 엉덩이너비"),
    ("QC 게이트", "A PASS · B PASS", GREEN,
     "CoM·척추·그립·바 축·바-다리 %d항목 전부 통과" % len(QA["checks"])),
], rh=42, fs=22, vs=24, sub_fs=17, sub_gap=26)
qy = y2 + 8
for tag, q in (("09B_bottom", QB), ("09A_bottom", QA)):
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

text(d, (64, 1772), "스펙 근거 — 왜 '무릎을 덜 굽히고 엉덩이를 뒤로'인가", 24, WHITE)
text(d, (64, 1808), "· NSCA (RDL): 무릎은 살짝 굽힌 채 고정, 바는 몸 가까이, 엉덩이가 뒤로 — 경골조면까지 내린다.", 19, DIM, False)
text(d, (64, 1834), "· ExRx (Romanian Deadlift): 최저점에서 등이 거의 수평, 무릎은 필요한 만큼만 굽힌다.", 19, DIM, False)
text(d, (64, 1860), "· Seedman (hip hinge cues): 소프트 니 15~20°, 힙 힌지에서 햄스트링이 신장-수축한다. 무릎이 굽으면 스쿼트가 된다.", 19, DIM, False)

# ------------------------------------------------------------------ 3행: 정강이 비교 · 설명
BY = 1888


def put_crop(canvas, path, box, crop):
    """원본 렌더에서 crop(px) 만 잘라 box 에 채운다 — 무릎·정강이 확대 컷."""
    im = load(path).crop(crop)
    bw, bh = box[2] - box[0], box[3] - box[1]
    sc = max(bw / im.width, bh / im.height)
    im = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), Image.LANCZOS)
    ox = int((im.width - bw) / 2)
    oy = int((im.height - bh) / 2)
    canvas.alpha_composite(im.crop((ox, oy, ox + bw, oy + bh)), (box[0], box[1]))


KNEE = (250, 330, 620, 900)          # 820×980 측면 렌더에서 골반~발 (시트 세로 박스)
KNEE_W = (215, 585, 660, 930)        # 무릎~발 (카드 가로 박스)
rrect(d, (56, BY - 6, 396, BY + 596), 16, fill=PANEL)
put_crop(canvas, f"{HERE}/shots/s09A_bottom.png", (56, BY, 396, BY + 590), KNEE)
text(d, (70, BY + 598), "A — 정강이 +17.8° (무릎이 앞으로)", 20, RED, False)

rrect(d, (412, BY - 6, 752, BY + 596), 16, fill=PANEL)
put_crop(canvas, f"{HERE}/shots/s09B_bottom.png", (412, BY, 752, BY + 590), KNEE)
text(d, (426, BY + 598), "B — 정강이 −4.4° (수직)", 20, GREEN, False)

rrect(d, (782, BY - 6, W - 64, BY + 600), 16, fill=(15, 17, 21))
text(d, (812, BY + 6), "왜 A 가 틀렸나 — 앉으면 힙 힌지가 아니다", 26, WHITE)
text(d, (812, BY + 48),
     "① 무릎이 45° 굽으면 정강이가 앞으로 기울고(17.8°) 골반은 거의 제자리(52 mm)다. 이 자세의 주동근은 대퇴사두이고, "
     "햄스트링은 늘어나지 않아 신장-수축이 없다(카탈로그 A_wrong).", 20, DIM, False)
text(d, (812, BY + 100),
     "② B 는 무릎 19°, 정강이 수직, 골반이 179 mm 뒤로. 같은 바 높이에서 몸통이 %.0f° 더 숙여지고 엉덩이가 그만큼 뒤에 있다 — "
     "햄스트링이 늘어난 채 버틴다." % abs(DA["torso_deg"]), 20, DIM, False)
text(d, (812, BY + 152),
     "③ 두 변형 모두 깊이·바-넙다리 거리·발·척추·카메라가 같다. QC 는 A·B 모두 PASS — A 는 '틀린 자세'가 아니라 "
     "'다른 근육이 일하는 자세'이고, 그 증거는 무릎·골반·정강이 수치다.", 20, DIM, False)
text(d, (812, BY + 212), "구현", 22, WHITE)
text(d, (812, BY + 248),
     "· 다리: (무릎 굴곡, 골반 뒤) → hip·shin·골반 높이 닫힌 식 — 힙 힌지는 정강이가 뒤로 가므로 closure.solve_leg(스쿼트 전용) 대신 직접 풂", 19, DIM, False)
text(d, (812, BY + 276),
     "· 몸통 각은 바 높이 목표, 어깨 굴곡은 바-넙다리 거리 목표로 이분 탐색(4회 교대) — 깊이·거리 고정의 근거", 19, DIM, False)
text(d, (812, BY + 304),
     "· QC qc.evaluate(task=\"hold\") — CoM·척추·그립·바 축·바-몸통·바가 어깨 아래 + 바-넙다리 거리", 19, DIM, False)
text(d, (812, BY + 332),
     "· 렌더 shared/render_hold.py (공용 복장 · 스튜디오 · 그립 캘리브레이션) · 시트 fc09/compose09.py", 19, DIM, False)
text(d, (W - 70, BY + 560), "formcheck.ink · 09 · 루마니안 데드리프트", 20, DIM2, False, "ra")

canvas.convert("RGB").save(OUT_SHEET)
print("SAVED", OUT_SHEET)

# ================================================================== 카드
CW_, CH_ = 1080, 1920
card = Image.new("RGBA", (CW_, CH_), (12, 13, 17, 255))
c = ImageDraw.Draw(card)
rrect(c, [0, 0, CW_ - 1, CH_ - 1], 26, outline=(44, 48, 56), width=3)
text(c, (56, 44), "ROMANIAN DEADLIFT", 46, WHITE)
text(c, (56, 108), "무릎 굽힘 vs 힙 힌지", 30, GRAY, False)
text(c, (CW_ - 56, 52), "09/35", 34, DIM, True, "ra")
for i, (img, col, lab) in enumerate((("shots/s09A_bottom.png", RED, "A · 앉아 내리기"),
                                     ("shots/s09B_bottom.png", GREEN, "B · 힙 힌지"))):
    x = 40 + i * 502
    rrect(c, [x - 6, 176, x + 480, 690], 16, fill=(17, 19, 23), outline=(38, 41, 48), width=2)
    put(card, f"{HERE}/{img}", (x, 182, x + 474, 686))
    text(c, (x + 2, 702), lab, 30, col)

by = 762
rrect(c, [40, by, CW_ - 40, by + 250], 18, fill=(19, 21, 26), outline=(40, 44, 52), width=2)
text(c, (66, by + 16), "같은 깊이, 다른 관절", 25, WHITE)
text(c, (66, by + 58), "무릎 굴곡      A %.0f°   ·   B %.0f°" % (QA["knee"], QB["knee"]), 23, GRAY, False)
text(c, (66, by + 98), "골반 뒤 이동   A %+.0f mm   ·   B %+.0f mm" % (QA["hip_back_mm"], QB["hip_back_mm"]), 23, GRAY, False)
text(c, (66, by + 138), "정강이 기울기  A %.1f°   ·   B %.1f°" % (QA["metrics"]["shin"], QB["metrics"]["shin"]), 23, GRAY, False)
text(c, (66, by + 178), "바 높이        A %.0f mm   ·   B %.0f mm" % (QA["bar"][2] * 1000, QB["bar"][2] * 1000), 23, GRAY, False)
text(c, (66, by + 210), "QC  A PASS · B PASS (같은 깊이·같은 바-다리 거리)", 21, CYAN, False)

y0 = 1050
text(c, (56, y0), "체크", 30, WHITE)
for i, t in enumerate(["· 발 엉덩이너비, 무릎 살짝 굽혀 고정",
                       "· 엉덩이를 뒤로 — 정강이는 수직",
                       "· 바는 다리에 붙여 수직으로 내린다",
                       "· 등은 중립(허리 굽힘 없이 고관절에서 접는다)",
                       "· 햄스트링이 늘어나는 지점까지 내린다"]):
    text(c, (56, y0 + 54 + i * 42), t, 22, (200, 196, 186), False)

rrect(c, [40, 1350, CW_ - 40, 1512], 16, fill=(18, 26, 22), outline=(40, 78, 54), width=2)
text(c, (66, 1370), "정답은 B — 무릎이 아니라 엉덩이가 뒤로", 26, GREEN)
text(c, (66, 1416), "무릎을 굽히면 대퇴사두가 일하고 햄스트링은 늘어나지 않는다", 20, GRAY, False)
text(c, (66, 1452), "골반 뒤 이동   A %+.0f mm  →  B %+.0f mm" % (QA["hip_back_mm"], QB["hip_back_mm"]), 21, GRAY, False)

text(c, (56, 1548), "정강이 비교", 22, WHITE)
put_crop(card, f"{HERE}/shots/s09B_bottom.png", (50, 1584, 500, 1806), KNEE_W)
text(c, (520, 1594), "B — 정강이가 수직", 20, GREEN, False)
text(c, (520, 1626), "정강이 %.1f° (A 는 %.1f° 앞으로)" % (QB["metrics"]["shin"], QA["metrics"]["shin"]), 20, DIM, False)
text(c, (520, 1658), "바-넙다리 %.0f mm 공통" % QB["thigh_gap_mm"], 20, DIM, False)
text(c, (520, 1690), "요추 굴곡 %.1f° (중립)" % QB["spine"]["lumbar_flex_deg"], 20, DIM, False)
text(c, (520, 1722), "QC %s · CoM %+.0f mm" % (QB["verdict"], QB["com"]["margin_mm"]), 20, GREEN, False)
text(c, (56, 1888), "formcheck.ink · 09 · 공용 모듈(barbell_hold · grip · qc hold · mannequin_gear)", 19, DIM, False)
card.convert("RGB").save(OUT_CARD)
print("SAVED", OUT_CARD)
