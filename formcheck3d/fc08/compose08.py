"""compose08 — 08번 바벨 컬 검수 시트 + 카드.

    python3 compose08.py
    → /workspace/downloads/formcheck_08_curl.png        4400×2560
    → /workspace/downloads/formcheck_08_curl_card.png   1080×1920

수치는 specs_08.json · _qc08.json · 렌더 매니페스트(_manifest_08_*.jsonl)에서 읽는다.
"""
import json
import os

from PIL import Image, ImageDraw, ImageFont

HERE = "/workspace/work/avsb/fc08"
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

OUT_SHEET = "/workspace/downloads/formcheck_08_curl.png"
OUT_CARD = "/workspace/downloads/formcheck_08_curl_card.png"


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


SPECS = json.load(open(f"{HERE}/specs_08.json"))
QC = json.load(open(f"{HERE}/_qc08.json"))
QB, QT = QC["qc"]["08B_bottom"], QC["qc"]["08B_top"]
AB, AT = QC["qc"]["08A_bottom"], QC["qc"]["08A_top"]
PHA = QC["phases"]["delta"]
PA, PB = AT["proof"], QT["proof"]
MANS = {k: last(f"{HERE}/shots/s{k}.png.jsonl", "side") for k in ("08A_bottom", "08A_top",
                                                                 "08B_bottom", "08B_top")}
MB = MANS["08B_bottom"]
GM = MB.get("grip_mesh", {})
FEET = MB.get("feet", {})

W, H = 4400, 2560
canvas = Image.new("RGBA", (W, H), BG + (255,))
d = ImageDraw.Draw(canvas)

# ------------------------------------------------------------------ 헤더
text(d, (64, 28), "08 / 35 · STANDING BARBELL CURL", 34, DIM)
text(d, (64, 72), "바벨 컬 — 팔꿈치 드리프트  vs  팔꿈치 고정", 62, WHITE)
text(d, (64, 168), "하단은 같은 자세(팔이 몸 옆에 늘어져 바가 허벅지). 상단에서만 갈린다 — "
                   "A 는 상완이 앞으로 나가 어깨가 바를 들어올리고, B 는 전완만 굽힌다.", 25, GRAY, False)
rrect(d, (3560, 38, 4336, 104), 14, fill=(22, 38, 28), outline=(48, 96, 66), width=2)
text(d, (3948, 71), "08 · A/B 단일변수", 29, GREEN, True, "mm")
text(d, (4336, 128), "@formcheck.ink · A vs B 해부 마네킹", 23, DIM, False, "ra")
text(d, (4336, 162), "2026-12-03 · 바벨 컬 (바 20 kg + 5 kg×2 = 30 kg · ¾ 56° 이두 시인)", 21, DIM, False, "ra")

# ------------------------------------------------------------------ 4 패널 (한 줄)
PW, PHh = 1032, 940
PANELS = [
    (0, "08A_bottom", "A · ELBOW DRIFT — bottom", "팔이 몸 옆 · 팔꿈치 8° · 바가 허벅지", RED),
    (1, "08A_top", "A · ELBOW DRIFT — top", "상완이 31.5° 앞으로 — 어깨가 들어올린다", RED),
    (2, "08B_bottom", "B · ELBOW PINNED — bottom", "팔이 몸 옆 · 팔꿈치 8° · 바가 허벅지", GREEN),
    (3, "08B_top", "B · ELBOW PINNED — top", "상완은 몸 옆 — 전완이 140° 굽는다", GREEN),
]
for i, tag, cap, sub, col in PANELS:
    x = 64 + i * (PW + 24)
    y = 228
    rrect(d, (x - 6, y - 6, x + PW + 6, y + PHh + 6), 16, fill=PANEL)
    put(canvas, f"{HERE}/shots/s{tag}.png", (x, y, x + PW, y + PHh - 92), ybias=0.5)
    q = {"08A_bottom": AB, "08A_top": AT, "08B_bottom": QB, "08B_top": QT}[tag]
    pr = q["proof"]
    text(d, (x + 12, y + PHh - 84), cap, 30, col)
    text(d, (x + 12, y + PHh - 48), sub, 20, GRAY, False)
    text(d, (x + 12, y + PHh - 20), "상완 %.1f° · 팔꿈치 %.0f° · 바 z %.0f mm · QC %s"
         % (pr["shoulder_flexion_deg"], pr["elbow_flexion_deg"], pr["bar_z_mm"], q["verdict"]), 19, DIM, False)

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
y = section(C1, RY, CW, "A/B 단일변수 — 상완이 몸 옆에 붙어 있는가")
y = rows(C1, y, CW, [
    ("상완 전방각(어깨 굴곡) 상단", "A %.1f°   ·   B %.1f°" % (PA["shoulder_flexion_deg"], PB["shoulder_flexion_deg"]), RED,
     "기준: 바른 컬 3~8° (카탈로그 B) · A 허용 범위 28~35°"),
    ("팔꿈치-몸통 거리(상단)", "A %+.0f mm   ·   B %+.0f mm" % (PA["elbow_from_torso_mm"], PB["elbow_from_torso_mm"]), RED,
     "몸통선 앞으로 나간 거리 — A 는 갈비뼈 앞으로 %.0f cm" % ((PA["elbow_from_torso_mm"] - PB["elbow_from_torso_mm"]) / 10)),
    ("끝 범위 팔꿈치 굴곡", "A %.0f°   ·   B %.0f°" % (PA["elbow_flexion_deg"], PB["elbow_flexion_deg"]), GREEN,
     "기준 130~145° — A 는 그만큼 못 채운다(이두가 짧아진 채 끝난다)"),
    ("바 높이(상단)", "A %.0f mm   ·   B %.0f mm" % (PA["bar_z_mm"], PB["bar_z_mm"]), WHITE,
     "A 가 %+.0f mm 높다 — 상완 회전이 바를 들어올린다" % PHA["bar_rise_mm"]),
    ("바 앞 여유(몸통선 기준)", "A %+.0f mm   ·   B %+.0f mm" % (PA["bar_y_mm"], PB["bar_y_mm"]), WHITE,
     "A 가 %+.0f mm 더 앞 — 무게중심이 발끝 쪽으로 간다" % PHA["bar_forward_mm"]),
    ("CoM 지지면 여유(상단)", "A %+.0f mm   ·   B %+.0f mm" % (AT["com"]["margin_mm"], QT["com"]["margin_mm"]), GREEN,
     "양발 지지면 · 몸 75 kg + 바 30 kg"),
], rh=42, fs=22, vs=24, sub_fs=17, sub_gap=26)

C2 = 2232
y2 = section(C2, RY, W - 64 - C2, "기구 · 그립 · QC — 회외 그립의 바", CYAN)
y2 = rows(C2, y2, W - 64 - C2, [
    ("그립", "언더핸드(회외) · 어깨너비", GREEN,
     "손-바 최소 반경 %.1f / %.1f mm (바 반 14.2) · 감싼 각도 %.0f° / %.0f°"
     % (GM.get("Left", {}).get("mesh_min_radial_mm", 0), GM.get("Right", {}).get("mesh_min_radial_mm", 0),
        QB["grip"]["Left"]["wrap_mean_deg"], QB["grip"]["Right"]["wrap_mean_deg"])),
    ("그립 접촉 L / R", "%+.2f / %+.2f mm" % (QB["grip"]["Left"]["grip_contact_mm"],
                                          QB["grip"]["Right"]["grip_contact_mm"]), GREEN,
     "음수 = 손바닥 살이 눌린 정도(6 mm 까지 허용)"),
    ("양발 접지(메시)", "좌 %.1f · 우 %.1f mm" % (FEET.get("Left", {}).get("sole_mm", 0),
                                            FEET.get("Right", {}).get("sole_mm", 0)), GREEN,
     "두 발바닥 같은 평면 — 접지 판정 ±2 mm"),
    ("QC 게이트", "B 하단·상단 PASS · A 하단 PASS · A 상단 FAIL", GREEN,
     "A 상단 실패 = 상완 전방각·팔꿈치 굴곡(의도한 드리프트) · %d항목" % len(QT["checks"])),
], rh=42, fs=22, vs=24, sub_fs=17, sub_gap=26)
qy = y2 + 8
for tag, q in (("08B_bottom", QB), ("08B_top", QT), ("08A_top", AT)):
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

# 스펙 근거
text(d, (64, 1772), "스펙 근거 — 왜 '상완 고정'이 컬의 조건인가", 24, WHITE)
text(d, (64, 1808), "· ExRx (Barbell Curl): 팔꿈치를 몸 옆에 두고 전완이 수직이 될 때까지 올린다. 상완이 앞으로 나가면 이두가 짧아져 끝 범위 장력이 빠진다.", 19, DIM, False)
text(d, (64, 1834), "· ExRx (Arm Curl, elbow drift): 바보다 팔꿈치가 앞으로 가면 무게중심이 이동해 어깨가 일을 나눠 갖는다.", 19, DIM, False)
text(d, (64, 1860), "· Coratella 2023 (PMC9944112): 상완을 30° 굴곡시키면 전면 삼각근 활성이 유의하게 올라간다 — 이두 단독 자극이 깨진다.", 19, DIM, False)

# ------------------------------------------------------------------ 3행: ¾ · 손 1:1 · 설명
BY = 1930
rrect(d, (56, BY - 6, 1020, BY + 600), 16, fill=PANEL)
put(canvas, f"{HERE}/shots/t08B_top.png", (56, BY, 1020, BY + 594))
text(d, (70, BY + 600), "B 상단 ¾ — 상완은 몸 옆, 전완만 굽는다", 21, DIM, False)

rrect(d, (1050, BY - 6, 1990, BY + 600), 16, fill=PANEL)
put(canvas, f"{HERE}/shots/hand08B_top.png", (1050, BY, 1990, BY + 594), fill=False, margin=8)
text(d, (1064, BY + 600), "그립 1:1 — 회외 그립, 손가락이 바를 감싼다", 21, DIM, False)

rrect(d, (2020, BY - 6, W - 64, BY + 600), 16, fill=(15, 17, 21))
text(d, (2050, BY + 6), "왜 A 가 틀렸나 — 어깨가 바를 들어올린다", 26, WHITE)
text(d, (2050, BY + 48),
     "① A 는 상완이 31.5° 앞으로 나가 팔꿈치가 갈비뼈보다 %.0f cm 앞에 있다. 그 회전이 바를 %.0f mm 더 높이 밀어올리고, "
     "이두는 끝 범위에서 이미 짧아져 장력이 빠진다(카탈로그 A_wrong)." % (PA["elbow_from_torso_mm"] / 10, PHA["bar_rise_mm"]),
     20, DIM, False)
text(d, (2050, BY + 100),
     "② B 는 상완이 몸 옆(5.5°)에 붙은 채 전완이 140° 굽는다. 바는 가슴 앞 %.0f mm 까지만 올라오고, 이두 길이 변화가 "
     "전 구간에 남는다." % PB["bar_y_mm"], 20, DIM, False)
text(d, (2050, BY + 152),
     "③ 두 변형 모두 하단은 같다 — 발·무릎·몸통·바 위치·그립·카메라 고정. QC 는 하단 PASS, A 상단만 상완·팔꿈치 FAIL(의도).",
     20, DIM, False)
text(d, (2050, BY + 212), "구현", 22, WHITE)
text(d, (2050, BY + 248),
     "· 포즈 pose_v4 + spine(중립) · 다리 closure.solve_leg(골반 0.774 m → 무릎 13.8° '살짝 풀기')", 19, DIM, False)
text(d, (2050, BY + 276),
     "· 손 prop_ik.twist_hand(너클 정렬) → grip.anchor_world → 바는 손 앵커 중점에 hold · 그립 grip.metrics", 19, DIM, False)
text(d, (2050, BY + 304),
     "· QC qc.evaluate(task=\"hold\") — 바 축 수평·바-몸통·바가 어깨 아래·그립·척추·CoM + 상완/팔꿈치 판정", 19, DIM, False)
text(d, (2050, BY + 332),
     "· 렌더 shared/render_hold.py (공용 복장 mannequin_gear · 스튜디오 · 그립 캘리브레이션) · 시트 fc08/compose08.py", 19, DIM, False)
text(d, (W - 70, BY + 560), "formcheck.ink · 08 · 바벨 컬", 20, DIM2, False, "ra")

canvas.convert("RGB").save(OUT_SHEET)
print("SAVED", OUT_SHEET)

# ================================================================== 카드
CW_, CH_ = 1080, 1920
card = Image.new("RGBA", (CW_, CH_), (12, 13, 17, 255))
c = ImageDraw.Draw(card)
rrect(c, [0, 0, CW_ - 1, CH_ - 1], 26, outline=(44, 48, 56), width=3)
text(c, (56, 44), "BARBELL CURL", 46, WHITE)
text(c, (56, 108), "팔꿈치 드리프트 vs 팔꿈치 고정", 30, GRAY, False)
text(c, (CW_ - 56, 52), "08/35", 34, DIM, True, "ra")
for i, (img, col, lab) in enumerate((("shots/s08A_top.png", RED, "A · 팔꿈치 드리프트"),
                                     ("shots/s08B_top.png", GREEN, "B · 팔꿈치 고정"))):
    x = 40 + i * 502
    rrect(c, [x - 6, 176, x + 480, 690], 16, fill=(17, 19, 23), outline=(38, 41, 48), width=2)
    put(card, f"{HERE}/{img}", (x, 182, x + 474, 686))
    text(c, (x + 2, 702), lab, 30, col)

by = 762
rrect(c, [40, by, CW_ - 40, by + 250], 18, fill=(19, 21, 26), outline=(40, 44, 52), width=2)
text(c, (66, by + 16), "같은 하단, 다른 상단", 25, WHITE)
text(c, (66, by + 58), "상완 전방각   A %.1f°   ·   B %.1f°" % (PA["shoulder_flexion_deg"], PB["shoulder_flexion_deg"]), 23, GRAY, False)
text(c, (66, by + 98), "팔꿈치-몸통   A %+.0f mm   ·   B %+.0f mm" % (PA["elbow_from_torso_mm"], PB["elbow_from_torso_mm"]), 23, GRAY, False)
text(c, (66, by + 138), "팔꿈치 굴곡   A %.0f°   ·   B %.0f°" % (PA["elbow_flexion_deg"], PB["elbow_flexion_deg"]), 23, GRAY, False)
text(c, (66, by + 178), "바 높이   A %.0f mm   ·   B %.0f mm" % (PA["bar_z_mm"], PB["bar_z_mm"]), 23, GRAY, False)
text(c, (66, by + 210), "QC  B PASS · A 상단만 FAIL(의도)", 21, CYAN, False)

y0 = 1050
text(c, (56, y0), "체크", 30, WHITE)
for i, t in enumerate(["· 발은 엉덩이너비, 무릎 살짝 풀고 몸통 고정",
                       "· 손바닥이 위(회외), 손목은 중립",
                       "· 팔꿈치를 몸 옆에 붙이고 전완만 굽는다",
                       "· 상단에서 상완이 앞으로 나가지 않는다",
                       "· 팔꿈치 130~145°까지 채운다"]):
    text(c, (56, y0 + 54 + i * 42), t, 22, (200, 196, 186), False)

rrect(c, [40, 1350, CW_ - 40, 1512], 16, fill=(18, 26, 22), outline=(40, 78, 54), width=2)
text(c, (66, 1370), "정답은 B — 상완을 잠그고 전완으로 굽힌다", 26, GREEN)
text(c, (66, 1416), "팔꿈치가 앞으로 나가면 어깨가 일하고 이두는 끝 범위에서 힘을 잃는다", 20, GRAY, False)
text(c, (66, 1452), "팔꿈치 위치   A +%.0f mm  →  B +%.0f mm"
     % (PA["elbow_from_torso_mm"], PB["elbow_from_torso_mm"]), 21, GRAY, False)

text(c, (56, 1548), "그립 1:1", 22, WHITE)
put(card, f"{HERE}/shots/hand08B_top.png", (50, 1584, 500, 1806), fill=False, margin=2)
text(c, (520, 1594), "손이 바를 감싼다", 20, GREEN, False)
text(c, (520, 1626), "그립 접촉 %+.2f mm" % QB["grip"]["Left"]["grip_contact_mm"], 20, DIM, False)
text(c, (520, 1658), "감싼 각도 %.0f°" % QB["grip"]["Left"]["wrap_mean_deg"], 20, DIM, False)
text(c, (520, 1690), "회외 그립 · 바 30 kg", 20, DIM, False)
text(c, (520, 1722), "QC %s" % QT["verdict"], 20, GREEN, False)
text(c, (56, 1888), "formcheck.ink · 08 · 공용 모듈(barbell_hold · grip · qc hold · mannequin_gear)", 19, DIM, False)
card.convert("RGB").save(OUT_CARD)
print("SAVED", OUT_CARD)
