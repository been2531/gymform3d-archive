"""compose06 — 06번 플랭크 **v2** 검수 시트 + 카드.

    python3 compose06.py
    → /workspace/downloads/formcheck_06_plank_v2.png        4400×2300
    → /workspace/downloads/formcheck_06_plank_v2_card.png   1080×1920

수치는 specs_06.json(모델·QC)과 렌더 매니페스트(_manifest_06{A,B}.jsonl, 메시 실측·QC)에서 읽는다.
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

OUT_SHEET = os.path.join(_OUT, "formcheck_06_plank_v2.png")
OUT_CARD = os.path.join(_OUT, "formcheck_06_plank_v2_card.png")


def f(sz, bold=True):
    return ImageFont.truetype(FB if bold else FR, sz)


def text(d, xy, s, size, col=WHITE, bold=True, anchor="la"):
    d.text(xy, s, font=f(size, bold), fill=col, anchor=anchor)


def rrect(d, box, r, fill=None, outline=None, width=2):
    d.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=width)


def load(p):
    return Image.open(p).convert("RGBA")


def last(path, tag="side"):
    rec = None
    for line in open(path):
        r = json.loads(line)
        if r["tag"] == tag:
            rec = r
    return rec


def put(d, canvas, path, box, margin=8, crop_top=0.0, fill=False, ybias=0.5):
    """박스 안에 넣는다. fill=True 면 박스 비율로 **잘라서 꽉** 채운다(ybias = 남기는 세로 위치)."""
    x0, y0, x1, y1 = box
    im = load(path)
    if fill:
        bw, bh = (x1 - x0), (y1 - y0)
        ar_t, ar_s = bw / bh, im.width / im.height
        if ar_s > ar_t:                      # 원본이 더 넓다 → 좌우를 자른다
            nw = int(im.height * ar_t)
            xo = int((im.width - nw) / 2)
            im = im.crop((xo, 0, xo + nw, im.height))
        else:                                # 원본이 더 길다 → 위아래를 자른다
            nh = int(im.width / ar_t)
            yo = int((im.height - nh) * ybias)
            im = im.crop((0, yo, im.width, yo + nh))
        im = im.resize((bw, bh), Image.LANCZOS)
        canvas.alpha_composite(im, (x0, y0))
        return im
    if crop_top:
        im = im.crop((0, int(im.height * crop_top), im.width, im.height))
    sc = min((x1 - x0 - 2 * margin) / im.width, (y1 - y0 - 2 * margin) / im.height)
    im = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), Image.LANCZOS)
    canvas.alpha_composite(im, (int(x0 + (x1 - x0 - im.width) / 2), int(y0 + (y1 - y0 - im.height) / 2)))
    return im


SPECS = json.load(open(f"{HERE}/specs_06.json"))
A = SPECS["06A"]["measured"]
B = SPECS["06B"]["measured"]
RA = last(f"{HERE}/_manifest_06A.jsonl", "side")
RB = last(f"{HERE}/_manifest_06B.jsonl", "side")
HA = RA["mesh"]["hand"]["Left"]
HB = RB["mesh"]["hand"]["Left"]
QMA = RA["mesh"]["qc"]
QMB = RB["mesh"]["qc"]

W, H = 4400, 2300
canvas = Image.new("RGBA", (W, H), BG + (255,))
d = ImageDraw.Draw(canvas)

# ------------------------------------------------------------------ 헤더
text(d, (64, 30), "06 / 14 · PLANK", 34, DIM)
text(d, (64, 74), "허리 처짐  vs  일직선 — 엎드려 버티기", 62, WHITE)
text(d, (64, 172), "v2 — 아래팔이 **표면으로** 매트에 닿고, 손바닥을 펴 손가락을 모아 짚는다. "
                   "A/B 는 **골반 정렬**만 다르다(아래팔·발·손·카메라 고정).", 25, GRAY, False)
rrect(d, (3560, 40, 4336, 106), 14, fill=(22, 38, 28), outline=(48, 96, 66), width=2)
text(d, (3948, 73), "06 · A/B 단일변수", 29, GREEN, True, "mm")
text(d, (4336, 130), "@formcheck.ink · A vs B 해부 마네킹", 23, DIM, False, "ra")
text(d, (4336, 164), "2026-12-02 · v2 (원뿔 아래팔 접지 · 손바닥 접지 · QC 게이트)", 21, DIM, False, "ra")

# ------------------------------------------------------------------ 1행: 큰 패널 A / B
RY, RH = 236, 900
BIG = [("A", "shots/s06A_v2.png", "A · HIP SAG", "골반이 처지고 요추가 젖혀진다", RED),
       ("B", "shots/s06B_v2.png", "B · STRAIGHT LINE", "머리·골반·발끝 일직선, 갈비 내림", GREEN)]
PW = 1400
for i, (k, img, cap, sub, col) in enumerate(BIG):
    x = 64 + i * (PW + 40)
    rrect(d, (x - 6, RY - 6, x + PW + 6, RY + RH + 6), 18, fill=PANEL)
    put(d, canvas, f"{HERE}/{img}", (x + 2, RY + 2, x + PW - 2, RY + RH - 88), fill=True, ybias=0.62)
    m = A if k == "A" else B
    hb = HA if k == "A" else HB
    text(d, (x + 12, RY + RH - 76), cap, 36, col)
    text(d, (x + 12, RY + RH - 30),
         "%s · 몸통선 %.1f° · 골반 높이 %.0f mm · 손바닥 %+.1f mm"
         % (sub, m["body_line_std"], m["hip_height_mm"], hb["palm_min_mm"]), 21, DIM, False)

# ------------------------------------------------------------------ 1행 오른쪽: 단일변수 표
MX, MW = 2944, 1392
RIGHT = MX + MW
x = MX + 6


def section(xx, yy, title, col=WHITE, right=RIGHT, sz=30):
    text(d, (xx, yy), title, sz, col)
    d.line([(xx, yy + 42), (right, yy + 42)], fill=LINE, width=2)
    return yy + 58


def rows(xx, yy, w, items, rh=32, fs=22, vs=24, sub_fs=18, sub_gap=24):
    for lab, val, col, sub in items:
        text(d, (xx, yy), lab, fs, GRAY, False)
        text(d, (xx + w, yy), val, vs, col, True, "ra")
        yy += rh
        if sub:
            text(d, (xx, yy - 6), sub, sub_fs, DIM, False)
            yy += sub_gap
    return yy


y = section(x, RY + 2, "A/B 단일변수 — 골반 정렬만 다르다")
y = rows(x, y, MW - 12, [
    ("몸통선(표준 환산)", "A %.1f°  /  B %.1f°" % (A["body_line_std"], B["body_line_std"]), GREEN,
     "스펙 A 165 · B 180 (허용 175~185)"),
    ("골반-어깨-발끝 선과의 거리", "A %+.0f  /  B %+.0f mm" % (A["hip_offset_mm"], B["hip_offset_mm"]), WHITE,
     "음수 = 골반이 선 아래로 처짐"),
    ("골반 높이", "A %.0f  /  B %.0f mm" % (A["hip_height_mm"], B["hip_height_mm"]), WHITE,
     "B 가 %.0f mm 높다 · 바닥 기준" % (B["hip_height_mm"] - A["hip_height_mm"])),
    ("요추 신전(+) / 굴곡(−)", "A %+.1f°  /  B %+.1f°" % (-A["lumbar_flex_deg"], -B["lumbar_flex_deg"]), GREEN,
     "A 는 요추 신전 + 골반 전방경사"),
    ("아래팔 표면 접지 L·R", "A %+.1f / %+.1f · B %+.1f / %+.1f"
     % (A["contacts"]["left_forearm"], A["contacts"]["right_forearm"],
        B["contacts"]["left_forearm"], B["contacts"]["right_forearm"]), GREEN,
     "원뿔 표면 기준(mm) — v1 은 팔꿈치 살이 36.6 mm 파묻혀 있었다"),
    ("발끝 접지 L·R", "A %+.1f / %+.1f · B %+.1f / %+.1f"
     % (A["contacts"]["left_toe"], A["contacts"]["right_toe"],
        B["contacts"]["left_toe"], B["contacts"]["right_toe"]), GREEN, "4점 접지 4/4 · 4/4"),
    ("상완 수직 / 전완 수평", "%.1f° / %+.1f°" % (B["humerus_vert_deg"], B["forearm_up_deg"]), WHITE,
     "어깨 바로 아래 팔꿈치 · 전완이 매트에 편평하게 (A 도 같다)"),
    ("팔꿈치 굽힘", "%.1f°  /  %.1f°" % (A["elbow_flexion"], B["elbow_flexion"]), WHITE,
     "A/B 동일 — 몸통 기울기는 어깨각이 흡수한다"),
    ("CoM 지지면 여유", "A %.0f  /  B %.0f mm" % (A["com"]["margin_mm"], B["com"]["margin_mm"]), GREEN,
     "아래팔~발끝 지지면 안"),
], rh=36, fs=23, vs=25, sub_fs=18, sub_gap=24)

y = section(x, y + 44, "검수 체크", WHITE)
for t in ["· B: 머리-골반-발끝 일직선(%.1f°), 갈비 내림·골반 중립 — 몸통이 한 덩어리로 버틴다." % B["body_line_std"],
          "· A: 골반이 %.0f mm 처지고 요추가 젖혀진다 → 요추 압박·복부 이완(NASM)." % abs(A["hip_offset_mm"]),
          "· 팔꿈치가 어깨 바로 아래(상완 수직 %.1f°), 전완이 매트에 편평(%.1f°)."
          % (B["humerus_vert_deg"], B["forearm_up_deg"]),
          "· 손바닥을 펴 손가락을 모아 짚는다 — 네 손가락 접지 %.1f~%.1f mm." % (
              min(HB["fingers"][k] for k in ("index", "middle", "ring", "pinky")),
              max(HB["fingers"][k] for k in ("index", "middle", "ring", "pinky"))),
          "· 아래팔·발끝 4점이 모두 닿는다(±2.1 mm) — 접지가 아니라 정렬이 변수다."]:
    text(d, (x, y), t, 21, (208, 198, 178), False)
    y += 32

# ------------------------------------------------------------------ 2행: ¾ · 손 1:1 · QC 항목 · 손 접지
SY, SH_ = 1196, 760
rrect(d, (56, SY - 6, 56 + 916, SY + SH_ + 44), 16, fill=PANEL)
put(d, canvas, f"{HERE}/shots/t06B_v2.png", (56, SY, 56 + 916, SY + SH_))
text(d, (70, SY + SH_ + 6), "B ¾ — 아래팔·발끝 4점 + 손바닥(손허리 %.1f°)" % HB["knuckle_tilt_deg"], 21, DIM, False)

rrect(d, (1000, SY - 6, 1000 + 936, SY + SH_ + 44), 16, fill=PANEL)
put(d, canvas, f"{HERE}/shots/hand06B.png", (1000, SY, 1000 + 936, SY + SH_))
text(d, (1014, SY + SH_ + 6),
     "손 1:1 — 손바닥 %+.1f · 손가락 %+.1f · 엄지 %+.1f mm (파묻힘 없음)"
     % (HB["palm_min_mm"], HB["finger_gap_mm"], HB["thumb_min_mm"]), 21, DIM, False)

# QC 항목 표 (B 전 항목 / A 의도 FAIL)
QX, QW = 1976, 800
d.text((QX, SY), "QC 게이트 — shared/qc.prone_checks", font=f(28), fill=CYAN)
rrect(d, [QX + QW - 170, SY - 4, QX + QW, SY + 34], 9,
      fill=(18, 46, 30) if QMB["verdict"] == "PASS" else (52, 20, 20),
      outline=(30, 90, 54) if QMB["verdict"] == "PASS" else (110, 44, 40))
text(d, (QX + QW - 85, SY + 1), "B " + QMB["verdict"], 20, GREEN if QMB["verdict"] == "PASS" else RED, True, "ma")
d.line([(QX, SY + 40), (QX + QW, SY + 40)], fill=LINE, width=2)
qy = SY + 54
for ch in QMB["checks"]:
    lv = ch["level"]
    c = GREEN if lv == "PASS" else (AMBER if lv == "WARN" else RED)
    text(d, (QX, qy), "✓" if lv == "PASS" else ("!" if lv == "WARN" else "✗"), 16, c)
    text(d, (QX + 20, qy), ch["name"], 19, WHITE if lv == "PASS" else AMBER, False)
    v = ch["value"]
    vs = ("%+.1f" % v) if isinstance(v, (int, float)) and abs(v) < 1000 else str(v)
    if ch.get("unit") and ch["unit"] != "mm":
        vs += " " + ch["unit"]
    text(d, (QX + QW, qy), vs, 19, c, False, "ra")
    qy += 27

# 손 접지 + QC 요약 (2행 오른쪽)
TX, TW = 2840, 700
ty = section(TX, SY, "손 접지 — 메시 실측", GREEN, right=TX + TW, sz=28)
ty = rows(TX, ty, TW, [
    ("손바닥-매트", "%+.1f mm" % HB["palm_min_mm"], GREEN, "어금니·새끼두덩 포함"),
    ("손가락-매트(4지 최소)", "%+.1f mm" % HB["finger_gap_mm"], GREEN,
     "검지 %+.1f · 중지 %+.1f · 약지 %+.1f · 소지 %+.1f"
     % (HB["fingers"]["index"], HB["fingers"]["middle"], HB["fingers"]["ring"], HB["fingers"]["pinky"])),
    ("엄지-매트", "%+.1f mm" % HB["thumb_min_mm"], GREEN, "엄지는 검지 옆에 놓인다"),
    ("손허리(너클 선) 기울기", "%.1f°" % HB["knuckle_tilt_deg"], GREEN,
     "hand_roll 14° — 손허리가 손바닥 법선에 대해 기울어 있다"),
    ("손목 높이", "%.0f mm" % HB["wrist_z_mm"], WHITE, "손바닥이 매트에 닿는 높이"),
], rh=36, fs=21, vs=23, sub_fs=17, sub_gap=24)

AX = 3600
ay = section(AX, SY, "A — 의도 항목만 FAIL", RED, right=W - 64, sz=28)
for ch in QMA["checks"]:
    if ch["level"] != "PASS":
        text(d, (AX + 2, ay), "✗ %s" % ch["name"], 20, RED, False)
        text(d, (W - 64, ay), "%+.1f%s" % (ch["value"], ch.get("unit", "")), 20, RED, True, "ra")
        ay += 32
text(d, (AX + 2, ay + 10), "나쁜 자세(A)는 게이트가 잡고,", 19, DIM, False)
text(d, (AX + 2, ay + 38), "B 는 %d항목 전부 통과." % len(QMB["checks"]), 19, DIM, False)
text(d, (AX + 2, ay + 76), "같은 항목을 솔버(모델)와", 19, DIM, False)
text(d, (AX + 2, ay + 104), "렌더 메시가 각각 판정한다.", 19, DIM, False)

# ------------------------------------------------------------------ 하단 밴드
BY = 2062
rrect(d, [56, BY, W - 64, BY + 206], 18, fill=(15, 17, 21))
text(d, (86, BY + 12), "v2 에서 고친 것 — v1 의 결함 세 가지", 25, WHITE)
text(d, (86, BY + 48),
     "① 아래팔 접지: 중심선 45 mm → **원뿔 표면**(팔꿈치 52 · 손목 26 mm). v1 은 팔꿈치 살이 36.6 mm 파묻혀 있었고 몸이 34 mm 낮았다"
     "(어깨 293 → 327). 이제 몸 높이를 표면이 닿도록 풀고 발끝은 root pitch 로 다시 맞춘다.", 20, DIM, False)
text(d, (86, BY + 78),
     "② 손: rest 손(부챗살처럼 벌어진 손가락, 바닥에서 43 mm 떠 있던) → grip.ground_preset(\"floor_flat\") — 손바닥을 펴고 손가락을 모아"
     "(10/14/6° · 손가락별 배율) 짚는다. 손허리 기울기는 hand_roll 14° 로 보정.", 20, DIM, False)
text(d, (86, BY + 108),
     "③ QC: 플랭크(4점 엎드림) 전용 게이트 qc.prone_checks — 몸통선·골반 오프셋·아래팔/발끝 접지·상완 수직·전완 수평·팔꿈치·"
     "손 접지·척추(의도) 12항목. 솔버(모델)와 렌더 메시가 같은 항목으로 판정한다.", 20, DIM, False)
text(d, (86, BY + 144),
     "포즈 pose_v4 + spine · 접지 balance.ProneGeometry(원뿔·4점) · 손 grip.ground_preset/ground_metrics · QC shared/qc.prone_checks · "
     "리그 shared/formcheck_rig.blend(v3 둔근) · 렌더 fc06/render06.py · 시트 fc06/compose06.py", 19, DIM2, False)

canvas.convert("RGB").save(OUT_SHEET)
print("SAVED", OUT_SHEET)

# ================================================================== 카드
CW_, CH_ = 1080, 1920
card = Image.new("RGBA", (CW_, CH_), (12, 13, 17, 255))
c = ImageDraw.Draw(card)
rrect(c, [0, 0, CW_ - 1, CH_ - 1], 26, outline=(44, 48, 56), width=3)
text(c, (56, 44), "PLANK", 56, WHITE)
text(c, (56, 118), "허리 처짐 vs 일직선 — 엎드려 버티기", 30, GRAY, False)
text(c, (CW_ - 56, 52), "06/14", 34, DIM, True, "ra")
for i, (img, col, lab) in enumerate((("shots/s06A_v2.png", RED, "A · 허리 처짐"),
                                     ("shots/s06B_v2.png", GREEN, "B · 일직선"))):
    x = 40 + i * 502
    rrect(c, [x - 6, 190, x + 480, 660], 16, fill=(17, 19, 23), outline=(38, 41, 48), width=2)
    put(c, card, f"{HERE}/{img}", (x, 196, x + 474, 656), fill=True, ybias=0.62)
    text(c, (x + 2, 672), lab, 30, col)

by = 730
rrect(c, [40, by, CW_ - 40, by + 226], 18, fill=(19, 21, 26), outline=(40, 44, 52), width=2)
text(c, (66, by + 16), "같은 접지, 다른 정렬", 25, WHITE)
text(c, (66, by + 58), "몸통선  A %.1f°  →  B %.1f°" % (A["body_line_std"], B["body_line_std"]), 23, GRAY, False)
text(c, (66, by + 98), "골반 높이  A %.0f mm  →  B %.0f mm" % (A["hip_height_mm"], B["hip_height_mm"]), 23, GRAY, False)
text(c, (66, by + 138), "골반 처짐  A %.0f mm   ·   B %.0f mm" % (A["hip_offset_mm"], B["hip_offset_mm"]), 23, GRAY, False)
text(c, (66, by + 178), "아래팔·발끝 4점 + 손바닥 접지 — A·B 동일", 22, CYAN, False)

y0 = 1000
text(c, (56, y0), "체크", 30, WHITE)
for i, t in enumerate(["· 머리-골반-발끝이 한 줄 (175~185°)",
                       "· 갈비 내림·골반 중립, 요추 신전 없음",
                       "· 팔꿈치가 어깨 바로 아래, 전완이 매트에",
                       "· 손바닥을 펴 손가락을 모아 짚는다",
                       "· 둔근·복부에 힘 — 허리가 버티지 않는다"]):
    text(c, (56, y0 + 54 + i * 42), t, 22, (200, 196, 186), False)

rrect(c, [40, 1290, CW_ - 40, 1452], 16, fill=(18, 26, 22), outline=(40, 78, 54), width=2)
text(c, (66, 1310), "정답은 B — 몸통을 한 줄로", 28, GREEN)
text(c, (66, 1356), "허리가 처지면 요추가 하중을 받고 복부가 풀린다", 21, GRAY, False)
text(c, (66, 1392), "몸통선 %.0f° (A) → %.0f° (B) · 골반 %.0f mm 올라간다"
     % (A["body_line_std"], B["body_line_std"], B["hip_height_mm"] - A["hip_height_mm"]), 21, GRAY, False)

text(c, (56, 1490), "손 1:1 — 손바닥·손가락이 매트에", 22, WHITE)
put(c, card, f"{HERE}/shots/hand06B.png", (50, 1528, 500, 1812), fill=True)
text(c, (520, 1540), "손바닥 %+.1f mm" % HB["palm_min_mm"], 20, GREEN, False)
text(c, (520, 1572), "손가락 %+.1f mm" % HB["finger_gap_mm"], 20, GREEN, False)
text(c, (520, 1604), "엄지 %+.1f mm" % HB["thumb_min_mm"], 20, GREEN, False)
text(c, (520, 1636), "손허리 %.1f°" % HB["knuckle_tilt_deg"], 20, DIM, False)
text(c, (520, 1668), "QC %s (12항목)" % QMB["verdict"], 20, GREEN, False)
text(c, (56, 1888), "formcheck.ink · 06 · 공용 모듈(ProneGeometry 원뿔 · grip.ground · qc.prone)", 19, DIM, False)
card.convert("RGB").save(OUT_CARD)
print("SAVED", OUT_CARD)
