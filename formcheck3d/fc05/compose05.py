"""compose05 — 05번 오버헤드 프레스 검수 시트 + 카드.

    python3 compose05.py
    → /workspace/downloads/formcheck_05_overhead_press_v1.png (시트)
    → /workspace/downloads/formcheck_05_overhead_press_v1_card.png (카드 1080×1920)
"""
# --- 경로 해석: 저장소를 어디에 두어도 동작한다 (FC_OUT · FC_BLEND · BLENDER · FC_XLIBS 로 덮어쓰기)
import os
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)              # formcheck3d/
_OUT = os.environ.get("FC_OUT", "/workspace/downloads")   # 카드·시트 출력 위치
_BLENDER = os.environ.get("BLENDER", "/workspace/tools/blender-4.5.17-linux-x64/blender")
_XLIBS = os.environ.get("FC_XLIBS", "/workspace/tools/lib/usr/lib/x86_64-linux-gnu") + ":"
from PIL import Image, ImageDraw, ImageFont

HERE = _HERE
SH = os.path.join(_ROOT, "fc03")
FB = os.path.join(_ROOT, "fonts", "NotoSansKR-Bold.otf")
FR = os.path.join(_ROOT, "fonts", "NotoSansKR-Regular.otf")
if not __import__("os").path.exists(FB):
    FB = f"{SH}/NotoSansKR-Bold.otf"
    FR = f"{SH}/NotoSansKR-Regular.otf"

BG = (11, 12, 14)
PANEL = (17, 18, 22)
PANEL2 = (25, 27, 33)
LINE = (46, 49, 58)
WHITE = (234, 237, 243)
GRAY = (152, 158, 170)
DIM = (110, 116, 128)
GREEN = (96, 226, 142)
AMBER = (240, 178, 74)
RED = (232, 92, 76)
BLUE = (120, 180, 240)


def f(sz, bold=True):
    return ImageFont.truetype(FB if bold else FR, sz)


def text(d, xy, s, size, col=WHITE, bold=True, anchor="la"):
    d.text(xy, s, font=f(size, bold), fill=col, anchor=anchor)


def rrect(d, box, r, fill=None, outline=None, width=2):
    d.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=width)


def load(p):
    im = Image.open(p).convert("RGBA")
    b = im.split()[3].getbbox()
    return im.crop((max(0, b[0] - 6), max(0, b[1] - 6), b[2] + 6, b[3] + 6))


# ================================================================== 시트
W, H = 4200, 1800
canvas = Image.new("RGBA", (W, H), BG + (255,))
d = ImageDraw.Draw(canvas)

text(d, (64, 40), "05 오버헤드 프레스 — 갈비 들림 vs 갈비 내림", 80)
text(d, (64, 150),
     "서서 하는 수직 밀기 · 하단(바가 쇄골 앞, 전완 수직) · 공용 모듈(척추 프로파일·기구·그립·CoM·둔근 v3 리그) · "
     "매트 그레이 · 2026-12-02", 31, GRAY, False)
rrect(d, (3260, 44, 4140, 120), 16, fill=(24, 38, 28), outline=(48, 96, 66), width=2)
text(d, (3700, 82), "05번 · A/B 단일변수", 31, GREEN, True, anchor="mm")

# 큰 패널: A / B 측면
BIG = [(56, "05A — RIBS FLARED", "요추 신전 8.6° · 갈비 들림", RED),
       (1000, "05B — RIBS DOWN", "요추 −0.4° · 갈비 내림", GREEN)]
for x, cap, sub, col in BIG:
    im = load(f"{HERE}/shots/s{'05A' if col == RED else '05B'}.png")
    sc = min(880 / im.width, 1290 / im.height)
    im = im.resize((int(im.width * sc), int(im.height * sc)), Image.LANCZOS)
    rrect(d, (x - 8, 236, x + 892, 1544), 18, fill=PANEL)
    canvas.alpha_composite(im, (int(x + (880 - im.width) / 2), 246))
    text(d, (x + 6, 1556), cap, 44, col)
    text(d, (x + 6, 1610), sub, 28, DIM, False)

# 정면(A/B)
for i, (x, tag, col) in enumerate(((1960, "05A", RED), (2440, "05B", GREEN))):
    im = load(f"{HERE}/shots/f{tag}.png")
    w, h = im.size
    crop = im.crop((int(w * 0.22), 0, int(w * 0.78), int(h * 0.42)))
    crop = crop.resize((470, int(crop.height * 470 / crop.width)), Image.LANCZOS)
    y0 = 300
    rrect(d, (x - 6, y0, x + 466, y0 + crop.height + 12), 14, fill=PANEL)
    canvas.alpha_composite(crop, (x, y0 + 6))
    text(d, (x, y0 + crop.height + 26), f"{tag} · 정면 그립/팔꿈치", 24, DIM, False)

# 지표 패널
PX, PY, PW = 2980, 240, 1160
rrect(d, (PX, PY, PX + PW, 1745), 20, fill=PANEL, outline=LINE, width=2)
x = PX + 32
y = PY + 28
RIGHT = PX + PW - 32


def section(title, col=WHITE):
    global y
    y += 8
    text(d, (x, y), title, 32, col)
    y += 48
    d.line([(x, y - 10), (RIGHT, y - 10)], fill=LINE, width=2)
    y += 10


def row(label, value, col=WHITE, sub=None):
    global y
    text(d, (x, y), label, 24, GRAY, False)
    text(d, (RIGHT, y), value, 26, col, True, anchor="ra")
    y += 40
    if sub:
        text(d, (x, y), sub, 20, DIM, False)
        y += 36


def para(t, col=DIM, sz=21):
    global y
    text(d, (x, y), t, sz, col, False)
    y += 31


section("A/B 단일변수 — 척추 프로파일만 다르다")
para("그립·발·무릎·바 무게(20+2×5 kg)·바 시작점·카메라 = A/B 동일")
row("요추 신전(+)/굴곡(−)", "A 8.6° 신전   /   B 0.4° 굴곡", GREEN,
    "스펙 밴드 A −10~−6 · B 0~3")
row("골반 전방경사", "A 9.8°   /   B 1.8°", WHITE, "갈비를 들면 골반이 앞으로 돈다")
row("요추 곡률(궁 높이)", "A −10.6 mm   /   B +0.5 mm", WHITE, "척추 4본 실측(SP.measure)")
row("몸통 기울기", "A 4.0°   /   B 4.0°", WHITE, "몸통은 그대로, 허리만 다르다")

section("바 · 균형 (공용 검증기)")
row("바 전후 위치 vs 중족부", "A 65 mm 앞   /   B 14 mm 앞", WHITE, "정지점은 중족부 위 — 수직 경로")
row("전신 CoM(지지면 안)", "A +15.2 mm   /   B −10.9 mm", GREEN, "지지면 AP −107.6~+144.4 mm")
row("CoM 경계 여유", "A 120.8 mm   /   B 94.6 mm", GREEN, "dual_foot(양발 평발)")
row("손 간격 / 손 높이", "467 mm  /  바 축 154 cm", WHITE, "정면 그립 = 어깨 바로 밖, 전완 수직")
row("무릎 / hip", "13.4°  /  10°", WHITE, "엉덩이·복부 긴장, 갈비 내림 유지")

section("v3 둔근 리그 적용 확인")
row("둔근 압착 scale.y", "A 1.000  /  B 1.000", WHITE, "선 자세 굴곡 10° → 압착 없음(항등)")
row("둔근 외피", "섬 1 · 판 틈 0", WHITE, "v3 단일 연속 외피(회귀 시트 참조)")

section("검수 체크", GREEN)
for t in ["· A: 갈비가 들리고 요추가 젖혀진다 — 하단에서도 허리 신전이 남는다(과신전 위험).",
          "· B: 갈비 내림·중립 요추 — 같은 바 위치에서 몸통이 곧다(프레스 주동근은 어깨·삼두).",
          "· A/B 모두 바가 중족부 위 수직 경로, CoM 은 지지면 안(여유 95~121 mm).",
          "· 손은 bar_grip 프리셋(주먹) — 바 축이 손 그립 채널을 지난다.",
          "· 남은 것: 상단(락아웃) 컷·head-through 시퀀스는 다음 회차."]:
    para(t, (208, 198, 178))

section("파일", WHITE)
para("05 스펙: shared/exercise_biomechanics_standard.json · fc05/solve_05.py · fc05/render05.py")

d.line([(64, 1740), (2940, 1740)], fill=LINE, width=2)
text(d, (64, 1756),
     "포즈: pose_v4 + spine(프로파일) + 손목 트위스트 · 기구: equipment.Barbell(hold) · "
     "균형: com_validator · 리그: shared/formcheck_rig.blend(v3 반영) · 시트 fc05/compose05.py",
     22, DIM, False)

canvas.convert("RGB").save(os.path.join(_OUT, "formcheck_05_overhead_press_v1.png"))
print("SAVED sheet")

# ================================================================== 카드 1080×1920
CW, CH = 1080, 1920
card = Image.new("RGBA", (CW, CH), (10, 11, 13, 255))
c = ImageDraw.Draw(card)
text(c, (52, 54), "OVERHEAD PRESS", 56, WHITE)
text(c, (52, 126), "오버헤드 프레스 · 갈비 들림 vs 갈비 내림", 30, GRAY, False)
rrect(c, (52, 182, 556, 244), 12, fill=(38, 20, 20), outline=(120, 50, 46), width=2)
text(c, (304, 213), "A · 허리 신전 8.6°", 26, RED, True, anchor="mm")
rrect(c, (566, 182, 1028, 244), 12, fill=(22, 38, 28), outline=(48, 96, 66), width=2)
text(c, (797, 213), "B · 요추 0.4°", 26, GREEN, True, anchor="mm")

for tag, x in (("05A", 26), ("05B", 554)):
    im = load(f"{HERE}/shots/s{tag}.png")
    sc = min(498 / im.width, 820 / im.height)
    im = im.resize((int(im.width * sc), int(im.height * sc)), Image.LANCZOS)
    card.alpha_composite(im, (int(x + (498 - im.width) / 2), 262))

text(c, (52, 1104), "A — 갈비를 들고 젖힌다", 34, RED)
text(c, (52, 1148), "허리 신전이 하단까지 남는다 → 요추 압축", 23, GRAY, False)
text(c, (560, 1104), "B — 갈비를 내린다", 34, GREEN)
text(c, (560, 1148), "중립 요추 → 어깨·삼두로 민다", 23, GRAY, False)

rrect(c, (52, 1206, 1028, 1500), 16, fill=(17, 18, 22), outline=(46, 49, 58), width=2)
vals = [("요추 신전", "8.6°", "−0.4°"), ("골반 경사", "9.8°", "1.8°"),
        ("바 · 중족부", "65 mm", "14 mm"), ("CoM 여유", "121 mm", "95 mm")]
for i2, (lab, a, b) in enumerate(vals):
    bx = 76 + (i2 % 2) * 480
    by = 1226 + (i2 // 2) * 132
    text(c, (bx, by), lab, 22, DIM, False)
    text(c, (bx, by + 34), a, 40, RED)
    text(c, (bx + 196, by + 46), "/", 26, DIM)
    text(c, (bx + 222, by + 34), b, 40, GREEN)

text(c, (52, 1530), "· A/B 는 척추 프로파일만 다르다 (그립·발·바 무게·바 시작점·카메라 동일)", 22, (200, 196, 186), False)
text(c, (52, 1566), "· 두 자세 모두 바가 중족부 위 수직 경로, CoM 지지면 안 (여유 95~121 mm)", 22, (200, 196, 186), False)
text(c, (52, 1602), "· 목표 근육: 전·측면 삼각근 + 삼두 (B 기준)", 22, (200, 196, 186), False)
text(c, (52, 1862), "formcheck.ink · 05 · 공용 모듈(척추·기구·그립·CoM·둔근 v3)", 20, DIM, False)
card.convert("RGB").save(os.path.join(_OUT, "formcheck_05_overhead_press_v1_card.png"))
print("SAVED card")
