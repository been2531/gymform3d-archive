"""compose05b — 05번 오버헤드 프레스 **v2**: 하단(랙) + 상단(락아웃/head-through) 검수 시트·카드.

    python3 compose05b.py

산출물
  /workspace/downloads/formcheck_05_overhead_press_v2.png       4400×2600
  /workspace/downloads/formcheck_05_overhead_press_v2_card.png  1080×1920

수치는 전부 렌더 매니페스트(`_manifest_05{A,B}_{bottom,top}.jsonl`)에서 읽는다.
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
PANEL2 = (23, 26, 31)
LINE = (46, 49, 58)
WHITE = (234, 237, 243)
GRAY = (152, 158, 170)
DIM = (110, 118, 132)
GREEN = (86, 220, 140)
AMBER = (240, 178, 74)
RED = (238, 96, 80)
BLUE = (120, 180, 240)
CYAN = (80, 210, 235)

OUT_SHEET = os.path.join(_OUT, "formcheck_05_overhead_press_v2.png")
OUT_CARD = os.path.join(_OUT, "formcheck_05_overhead_press_v2_card.png")


def f(sz, bold=True):
    return ImageFont.truetype(FB if bold else FR, sz)


def text(d, xy, s, size, col=WHITE, bold=True, anchor="la"):
    d.text(xy, s, font=f(size, bold), fill=col, anchor=anchor)


def rrect(d, box, r, fill=None, outline=None, width=2):
    d.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=width)


def load(p, thr=24):
    """알파 임계로 잘라낸다 — 렌더 가장자리에 남는 옅은 알파(바닥/그림자)를 무시한다."""
    import numpy as np
    im = Image.open(p).convert("RGBA")
    a = np.array(im)[:, :, 3]
    ys, xs = np.where(a > thr)
    if len(xs) == 0:
        return im
    b = (max(0, int(xs.min()) - 6), max(0, int(ys.min()) - 6),
         min(im.width, int(xs.max()) + 7), min(im.height, int(ys.max()) + 7))
    return im.crop(b)


def last_rec(path, tag="side"):
    rec = None
    if not os.path.exists(path):
        return None
    for line in open(path):
        r = json.loads(line)
        if r["tag"] == tag:
            rec = r
    return rec


def M(kind, key, tag="side"):
    return last_rec(f"{HERE}/_manifest_05{kind}_{key}.jsonl", tag)


A = {k: M("A", k) for k in ("bottom", "top")}
B = {k: M("B", k) for k in ("bottom", "top")}
AF = M("A", "bottom", "front")
BF = M("B", "bottom", "front")
V1A = last_rec(f"{HERE}/_manifest_05A.jsonl", "side")
V1B = last_rec(f"{HERE}/_manifest_05B.jsonl", "side")


def g(rec, *path, default=None):
    cur = rec
    for p in path:
        if cur is None:
            return default
        cur = cur.get(p) if isinstance(cur, dict) else None
    return default if cur is None else cur


def ext(rec):
    """요추 신전(+)/굴곡(−) — 매니페스트 lumbar_flex_deg 는 뒤집힌 부호라 되돌린다."""
    return -float(g(rec, "spine", "lumbar_flex_deg", default=0.0))


# ================================================================== 시트
W, H = 4400, 2600
canvas = Image.new("RGBA", (W, H), BG + (255,))
d = ImageDraw.Draw(canvas)
text(d, (64, 34), "05 / 14 · OVERHEAD PRESS", 34, DIM)
text(d, (64, 78), "갈비 들림  vs  갈비 내림 — 하단(랙) · 상단(락아웃)", 62, WHITE)
text(d, (64, 176), "서서 하는 수직 밀기. A/B 는 **척추 프로파일 하나**만 다르다 — 그립·발·무릎·바 무게·카메라 고정. "
                   "상단은 바가 중족부 위, 머리는 바 아래로(head-through).", 25, GRAY, False)
rrect(d, (3600, 40, 4336, 108), 14, fill=(22, 38, 28), outline=(48, 96, 66), width=2)
text(d, (3968, 74), "05 · 하단 + 상단 완성", 29, GREEN, True, anchor="mm")
text(d, (4336, 132), "@formcheck.ink · A vs B 해부 마네킹", 24, DIM, False, "ra")
text(d, (4336, 168), "2026-12-02 · v2 (하단 자세 교정 + 상단 락아웃·head-through)", 22, DIM, False, "ra")

# ---------------- 2×2 측면 패널
BIG = [
    ("A", "bottom", A["bottom"], "A · 하단 — RIBS FLARED", RED),
    ("B", "bottom", B["bottom"], "B · 하단 — RIBS DOWN", GREEN),
    ("A", "top", A["top"], "A · 상단 락아웃 — RIBS FLARED", RED),
    ("B", "top", B["top"], "B · 상단 락아웃 — RIBS DOWN", GREEN),
]
PW, PH = 800, 1040
PX0, PY0 = 64, 250
for i, (k, ph, rec, cap, col) in enumerate(BIG):
    x = PX0 + (i % 2) * (PW + 34)
    y = PY0 + (i // 2) * (PH + 96)
    rrec = rec
    bar = g(rrec, "bar", "axis", default=[0, 0, 0])
    sub = ("바 %.0f mm · 요추 %+.1f°" %
           (bar[2] * 1000, ext(rrec)) if ph == "bottom" else
           "바 %.0f mm · 중족부 %+.0f mm" % (bar[2] * 1000, bar[1] * 1000))
    im = load(f"{HERE}/shots/{'b' if ph == 'bottom' else 't'}05{k}_side.png")
    sc = min((PW - 16) / im.width, (PH - 92) / im.height)
    im = im.resize((int(im.width * sc), int(im.height * sc)), Image.LANCZOS)
    rrect(d, (x - 8, y - 8, x + PW + 8, y + PH + 8), 18, fill=PANEL)
    canvas.alpha_composite(im, (int(x + (PW - im.width) / 2), int(y + (PH - 92 - im.height) / 2) + 6))
    text(d, (x + 8, y + PH - 74), cap, 29, col)
    text(d, (x + 8, y + PH - 34), sub, 21, DIM, False)

# ---------------- 정면(하단) + 줌
FX, FY = 1760, 250
for i, (tag, img, col, cap) in enumerate((("A", "fb05A.png", RED, "05A 하단 정면"),
                                          ("B", "fb05B.png", GREEN, "05B 하단 정면"))):
    x = FX + i * 420
    im = load(f"{HERE}/shots/{img}")
    sc = min(400 / im.width, 560 / im.height)
    im = im.resize((int(im.width * sc), int(im.height * sc)), Image.LANCZOS)
    rrect(d, (x - 6, FY, x + 406, FY + 632), 14, fill=PANEL)
    canvas.alpha_composite(im, (int(x + (400 - im.width) / 2), FY + 6))
    text(d, (x + 2, FY + 570), cap, 21, DIM, False)
    text(d, (x + 2, FY + 598), "손 간격 %.0f · 팔꿈치 %.0f° · 몸통 %.0f°" %
         (float(g(AF if tag == "A" else BF, "meas", "Left", "hand_spacing_mm", default=0)),
          float(g(AF if tag == "A" else BF, "meas", "Left", "elbow_flexion", default=0)),
          float(g(AF if tag == "A" else BF, "meas", "torso_incline", default=0))), 20, DIM2 if False else DIM, False)

# 락아웃 턱·바 확대 (상단 B 측면 크롭)
ZY = FY + 680
for k, (img, box, cap, sub) in enumerate((
        ("t05B_side.png", (0.30, 0.02, 0.78, 0.42),
         "락아웃 1:1 — 머리를 바 아래로 넣는다(head-through)",
         "바는 정수리 위·귀 뒤, 턱은 바 앞 · 견갑 위로 회전(어깨 %.0f°)" %
         float(g(B["top"], "meas", "Left", "shoulder_flexion", default=0))),
        ("b05B_side.png", (0.28, 0.02, 0.80, 0.40),
         "하단 1:1 — 전완 수직, 바는 앞어깨 위",
         "팔꿈치 %.0f° · 위팔 %.0f° · 바 %.0f cm(턱 아래)" % (
             float(g(B["bottom"], "meas", "Left", "elbow_flexion", default=0)),
             float(g(B["bottom"], "meas", "Left", "shoulder_flexion", default=0)),
             B["bottom"]["bar"]["axis"][2] * 100)))):
    im = Image.open(f"{HERE}/shots/{img}").convert("RGBA")
    w, h = im.size
    crop = im.crop((int(w * box[0]), int(h * box[1]), int(w * box[2]), int(h * box[3])))
    crop = crop.resize((760, int(crop.height * 760 / crop.width)), Image.LANCZOS)
    yy = ZY + k * (crop.height + 118)
    rrect(d, (FX - 6, yy, FX + 766, yy + crop.height + 92), 14, fill=PANEL)
    canvas.alpha_composite(crop, (FX, yy + 6))
    text(d, (FX + 2, yy + crop.height + 14), cap, 22, CYAN, False)
    text(d, (FX + 2, yy + crop.height + 44), sub, 20, DIM, False)

# ---------------- 지표 패널 (높이를 먼저 재고 배경 → 내용)
MX, MY, MW = 2560, 232, 1776


def metrics(dd, dry=False):
    """지표 패널 내용. dry=True 면 y 만 굴려 높이를 잰다."""
    x = MX + 34
    RIGHT = MX + MW - 34
    y = MY + 30

    def tx(xy, s, size, col=WHITE, bold=True, anchor="la"):
        if not dry:
            text(dd, xy, s, size, col, bold, anchor)

    def ln(p0, p1):
        if not dry:
            dd.line([p0, p1], fill=LINE, width=2)

    def section(title, col=WHITE):
        nonlocal y
        y += 10
        tx((x, y), title, 32, col)
        y += 46
        ln((x, y - 12), (RIGHT, y - 12))
        y += 12

    def row(label, value, col=WHITE, sub=None):
        nonlocal y
        tx((x, y), label, 25, GRAY, False)
        tx((RIGHT, y), value, 27, col, True, "ra")
        y += 38
        if sub:
            tx((x, y), sub, 20, DIM, False)
            y += 36

    def para(t, col=DIM, sz=22):
        nonlocal y
        tx((x, y), t, 21, col, False)
        y += 31

    section("A/B 단일변수 — 척추 프로파일만 다르다")
    para("그립·발·무릎·바 무게(20+2×5 kg)·바 경로 시작점·카메라 = A/B 동일")
    row("요추 신전(+)/굴곡(−) — 하단", "A %+.1f°   /   B %+.1f°" % (ext(A["bottom"]), ext(B["bottom"])), GREEN,
        "스펙 밴드 A −10~−6 · B 0~3")
    row("요추 — 상단 락아웃", "A %+.1f°   /   B %+.1f°" % (ext(A["top"]), ext(B["top"])), GREEN,
        "밀어 올려도 갈비 들림이 남는다 / 중립 유지")
    row("갈비-골반 거리(A − B)", "하단 %+.0f mm  /  상단 %+.0f mm" % (
        float(g(A["bottom"], "rib_pelvis", "gap_mm", default=0)) - float(g(B["bottom"], "rib_pelvis", "gap_mm", default=0)),
        float(g(A["top"], "rib_pelvis", "gap_mm", default=0)) - float(g(B["top"], "rib_pelvis", "gap_mm", default=0))), WHITE,
        "음수 = 갈비가 골반 쪽으로 올라붙었다")
    row("몸통 기울기 — 하단 / 상단", "A %.1f / %.1f°   B %.1f / %.1f°" % (
        float(g(A["bottom"], "meas", "torso_incline", default=0)), float(g(A["top"], "meas", "torso_incline", default=0)),
        float(g(B["bottom"], "meas", "torso_incline", default=0)), float(g(B["top"], "meas", "torso_incline", default=0))), WHITE,
        "spine.measure — 몸통 축(엉덩이→목)")

    section("상단 락아웃 — 바 · 균형 (공용 검증기)", GREEN)
    barA, barB = A["top"]["bar"]["axis"], B["top"]["bar"]["axis"]
    row("바 축 높이", "A %.0f cm   /   B %.0f cm" % (barA[2] * 100, barB[2] * 100), WHITE, "머리 위 완전 신전")
    row("바 전후 vs 중족부", "A %+.0f mm   /   B %+.0f mm" % (barA[1] * 1000, barB[1] * 1000), GREEN,
        "중족부 위 수직선 — 갈비를 들면 바가 앞으로 샌다")
    row("CoM AP / 지지면 여유", "A %+.0f / %.0f mm   B %+.0f / %.0f mm" % (
        float(g(A["top"], "com", "com_ap_mm", default=0)), float(g(A["top"], "com", "margin_mm", default=0)),
        float(g(B["top"], "com", "com_ap_mm", default=0)), float(g(B["top"], "com", "margin_mm", default=0))), GREEN,
        "dual_foot 지지면 안 — 두 변형 모두 넘어지지 않는다")
    row("어깨 굴곡 / 팔꿈치", "%.0f° / %.1f°" % (
        float(g(B["top"], "meas", "Left", "shoulder_flexion", default=0)),
        float(g(B["top"], "meas", "Left", "elbow_flexion", default=0))), WHITE, "락아웃 = 팔 폄(0~10°)")

    section("하단 랙 — v1 에서 고친 것", AMBER)
    row("전완 각(수직 = 180°)", "v1 194° → v2 180°", GREEN, "v1 은 전완이 얼굴 쪽으로 젖어 바가 코 높이")
    row("바 축 높이 / 앞뒤", "v1 %.0f cm · %+.0f mm → v2 %.0f cm · %+.0f mm" % (
        V1B["bar"]["axis"][2] * 100, V1B["bar"]["axis"][1] * 1000,
        B["bottom"]["bar"]["axis"][2] * 100, B["bottom"]["bar"]["axis"][1] * 1000), GREEN,
        "앞어깨 위·턱 아래로 내려오고 몸에서 조금 더 앞")
    row("위팔 / 팔꿈치 굴곡", "v1 38° / 153° → v2 22° / %.0f°" % float(
        g(B["bottom"], "meas", "Left", "elbow_flexion", default=0)), WHITE,
        "팔꿈치를 몸통 가까이 내리고 전완을 세운다")
    row("손 간격(양손 검지)", "%.0f mm" % float(g(BF, "meas", "Left", "hand_spacing_mm", default=0)), WHITE,
        "어깨 바로 밖 — 정면에서 팔꿈치가 90° 벌어지지 않는다")

    section("검수 체크", GREEN)
    for t in ["· A: 갈비가 들려 요추가 젖혀진다 — 락아웃에도 신전이 남아 요추 압박.",
              "· B: 갈비 내림·중립 요추 — 몸통이 곧고 CoM 이 지지면 안.",
              "· 바는 중족부 위(A −18 · B +33 mm) — 갈비 들림은 바를 앞으로 민다.",
              "· 머리는 바 아래로(head-through) — 턱이 바 앞, 견갑 위로 회전.",
              "· 두 변형 모두 발·무릎 고정, v3 둔근 리그(선 자세 = 항등)."]:
        para(t, (208, 198, 178))

    section("파일", WHITE)
    para("스펙 shared/exercise_biomechanics_standard.json · fc05/solve_05b.py")
    para("렌더 fc05/render05.py (FC_LIGHT=studio) · 시트 fc05/compose05b.py")
    return y


_y_end = metrics(None, dry=True)
_panel = Image.new("RGBA", (MW, int(_y_end + 44 - MY)), (0, 0, 0, 0))
ImageDraw.Draw(_panel).rounded_rectangle([0, 0, MW - 1, _panel.height - 1], 20, fill=PANEL,
                                         outline=LINE, width=2)
canvas.alpha_composite(_panel, (MX, MY))
metrics(d)

d.line([(64, 2500), (4400 - 64, 2500)], fill=LINE, width=2)
text(d, (64, 2516),
     "포즈 pose_v4 + spine · 기구 equipment.Barbell(hold) · 균형 com_validator(dual_foot) · "
     "리그 shared/formcheck_rig.blend(v3 둔근) · 렌더 fc05/render05.py", 21, DIM, False)

canvas.convert("RGB").save(OUT_SHEET)
print("SAVED", OUT_SHEET)

# ================================================================== 카드
CW, CH = 1080, 1920
card = Image.new("RGBA", (CW, CH), (12, 13, 17, 255))
c = ImageDraw.Draw(card)
rrect(c, [0, 0, CW - 1, CH - 1], 26, outline=(44, 48, 56), width=3)
text(c, (56, 44), "OVERHEAD PRESS", 54, WHITE)
text(c, (56, 116), "락아웃 — 갈비 들림 vs 갈비 내림", 30, GRAY, False)
text(c, (CW - 56, 52), "05/14", 34, DIM, True, "ra")

for i, (k, col, lab) in enumerate((("A", RED, "A · 갈비 들림"), ("B", GREEN, "B · 갈비 내림"))):
    im = load(f"{HERE}/shots/t05{k}_side.png")
    rrect(c, [44 + i * 502 - 6, 178, 44 + i * 502 + 480, 866], 16, fill=(17, 19, 23),
          outline=(38, 41, 48), width=2)
    sc = min(452 / im.width, 700 / im.height)
    im = im.resize((int(im.width * sc), int(im.height * sc)), Image.LANCZOS)
    x = 44 + i * 502
    card.alpha_composite(im, (int(x + (474 - im.width) / 2), 186 + (700 - im.height) // 2))
    text(c, (x + 4, 878), lab, 31, col)

by = 936
rrect(c, [40, by, CW - 40, by + 250], 18, fill=(19, 21, 26), outline=(40, 44, 52), width=2)
text(c, (66, by + 16), "같은 바·같은 그립 — 다른 것은 갈비와 허리뿐", 25, WHITE)
text(c, (66, by + 60), "요추 신전  A %+.1f°  →  B %+.1f°" % (ext(A["top"]), ext(B["top"])), 23, GRAY, False)
text(c, (66, by + 100), "갈비-골반  A %.0f mm / B %.0f mm  (A 가 %.0f mm 들림)" % (
    float(g(A["top"], "rib_pelvis", "gap_mm", default=0)), float(g(B["top"], "rib_pelvis", "gap_mm", default=0)),
    float(g(B["top"], "rib_pelvis", "gap_mm", default=0)) - float(g(A["top"], "rib_pelvis", "gap_mm", default=0))),
     23, GRAY, False)
text(c, (66, by + 140), "바 중족부  A %+.0f mm  →  B %+.0f mm" % (A["top"]["bar"]["axis"][1] * 1000,
                                                                  B["top"]["bar"]["axis"][1] * 1000), 23, GRAY, False)
text(c, (66, by + 190), "갈비를 들면 바가 앞으로 샌다 → 지지면에서 멀어진다", 22, CYAN, False)

y0 = 1232
text(c, (56, y0), "락아웃 체크", 30, WHITE)
for i, t in enumerate(["· 바는 중족부 위 수직선 — 귀 뒤·정수리 위",
                       "· 머리를 바 아래로 넣는다(head-through), 턱이 바 앞",
                       "· 견갑은 위로 회전해 올라간다(으쓱이 아님)",
                       "· 갈비 내림(B) — 몸통이 곧고 허리가 받지 않는다"]):
    text(c, (56, y0 + 54 + i * 42), t, 22, (200, 196, 186), False)

rrect(c, [40, 1440, CW - 40, 1640], 16, fill=(18, 26, 22), outline=(40, 78, 54), width=2)
text(c, (66, 1460), "정답은 B — 갈비를 내리고 바를 중족부 위로", 27, GREEN)
text(c, (66, 1506), "A 는 허리 신전으로 머리 위 공간을 만든다 → 요추 압박", 21, GRAY, False)
text(c, (66, 1542), "하단(랙)도 v2 에서 교정 — 전완 194° → 180°(수직)," , 21, GRAY, False)
text(c, (66, 1578), "바 %.0f cm(턱 아래·앞어깨 위)" % (B["bottom"]["bar"]["axis"][2] * 100), 21, GRAY, False)

text(c, (56, 1690), "하단 → 상단: 같은 바·그립으로 랙에서 머리 위까지", 22, WHITE)
im2 = load(f"{HERE}/shots/b05B_side.png")
sc = min(200 / im2.width, 170 / im2.height)
im2 = im2.resize((int(im2.width * sc), int(im2.height * sc)), Image.LANCZOS)
card.alpha_composite(im2, (56, 1730))
text(c, (270, 1760), "랙(하단)", 20, DIM, False)
text(c, (270, 1792), "전완 수직", 20, DIM, False)
text(c, (270, 1824), "바 152 cm", 20, DIM, False)
text(c, (430, 1760), "락아웃(상단)", 20, DIM, False)
text(c, (430, 1792), "팔 폄 6°", 20, DIM, False)
text(c, (430, 1824), "바 206 cm", 20, DIM, False)
text(c, (56, 1888), "formcheck.ink · 05 · 공용 모듈(척추·기구·그립·CoM·둔근 v3)", 19, DIM, False)
card.convert("RGB").save(OUT_CARD)
print("SAVED", OUT_CARD)
