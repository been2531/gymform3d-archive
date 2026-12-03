"""compose14 — 14번 풀업 검수 시트 + 카드.

    python3 fc14/compose14.py
    → /workspace/downloads/formcheck_14_pullup.png        4400×2600
    → /workspace/downloads/formcheck_14_pullup_card.png   1080×1920

v2 (2026-12-03): 컷이 3/4 후면 전신(골반~머리~바)으로 길어져 카드·시트 배치를 세로 패널로 바꿨다.
카드에는 손–봉 그립 띠(grip 컷)를 따로 넣어 오버그립 수정을 눈으로 확인할 수 있게 했다.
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
RG = last("grip", "14B")


def mesh_of(rec, key, default=0.0):
    return ((rec or {}).get("mesh") or {}).get(key, default)


def qc_of(rec):
    return (rec or {}).get("qc") or {}


CHA = mesh_of(RA, "chin_to_bar_mm", QA["chin_to_bar_mm"])
CHB = mesh_of(RB, "chin_to_bar_mm", QB["chin_to_bar_mm"])
ELA = mesh_of(RA, "elbow_flexion", QA["elbow_flexion"])
ELB = mesh_of(RB, "elbow_flexion", QB["elbow_flexion"])
SHA = mesh_of(RA, "shoulder_to_bar_mm", QA["shoulder_to_bar_mm"])
SHB = mesh_of(RB, "shoulder_to_bar_mm", QB["shoulder_to_bar_mm"])
CONA = mesh_of(RA, "bar_contact_mm", QA["grip"]["Left"]["grip_contact_mm"])
CONB = mesh_of(RB, "bar_contact_mm", QB["grip"]["Left"]["grip_contact_mm"])
FACA = mesh_of(RA, "face_bar_gap_mm", 0.0)
FACB = mesh_of(RB, "face_bar_gap_mm", 0.0)
FOOTA = QA["foot_clearance_mm"]
FOOTB = QB["foot_clearance_mm"]
QCA, QCB = qc_of(RA), qc_of(RB)
NCHK = len(QCB.get("checks", [])) or len(QB and SPECS["14B"]["qc"]["checks"])

# ================================================================== 시트
W, H = 4400, 2600
canvas = Image.new("RGBA", (W, H), BG + (255,))
d = ImageDraw.Draw(canvas)

text(d, (64, 30), "14 / 35 · PULL-UP · v2", 38, DIM)
text(d, (64, 84), "풀업 — 턱이 바 아래  vs  턱이 바를 넘는다", 76, WHITE)
text(d, (64, 190), "바 높이·그립 폭·카메라를 같게 두고 끝 범위만 바꾼다 — A 는 턱이 바 아래에서 멈추고, "
                   "B 는 견갑을 내려 턱이 바를 넘는다.", 30, GRAY, False)
rrect(d, (3270, 40, 4336, 112), 14, fill=(22, 38, 28), outline=(48, 96, 66), width=2)
text(d, (3803, 76), "v2 · 3/4 후면 전신 · 오버그립", 32, GREEN, True, "mm")
text(d, (4336, 136), "@formcheck.ink · A vs B 해부 마네킹", 26, DIM, False, "ra")
text(d, (4336, 174), "2026-12-03 · v2 — 바를 몸 앞에 세우고 손이 감싸 쥔다 · 카메라 3/4 후면 전신", 24, DIM, False, "ra")

PX, PY, PW, PH = 56, 280, 850, 1214
for i, (tag, cap, sub, col) in enumerate((
        ("14A_three", "A · CHIN BELOW BAR", "턱 %+.0f mm · 팔꿈치 %.0f°" % (CHA, ELA), RED),
        ("14B_three", "B · CHIN OVER BAR", "턱 %+.0f mm · 팔꿈치 %.0f°" % (CHB, ELB), GREEN))):
    x = PX + i * (PW + 26)
    rrect(d, (x - 8, PY - 8, x + PW + 8, PY + PH + 112), 18, fill=PANEL)
    put(canvas, f"{HERE}/shots/{tag}.png", (x, PY, x + PW, PY + PH), fill=True)
    text(d, (x + 14, PY + PH + 16), cap, 34, col)
    text(d, (x + 14, PY + PH + 60), sub, 26, GRAY, False)

# 손–봉 그립 띠
GY = PY + PH + 176
GW = PW * 2 + 26
GH = int(GW / 3.333)
rrect(d, (PX - 8, GY - 8, PX + GW + 8, GY + GH + 56), 18, fill=PANEL)
put(canvas, f"{HERE}/shots/14B_grip.png", (PX, GY, PX + GW, GY + GH), fill=True)
text(d, (PX + 12, GY + GH + 14), "손–봉 (14B) — 오버그립: 네 손가락이 Ø32 봉을 감싸 쥐고 손바닥이 봉에 닿는다 (손–봉 접촉 %+.1f mm)"
     % CONB, 24, GRAY, False)

TX = 1860
TW = W - 64 - TX


def section(xx, y0, w, title, col=WHITE, sz=38):
    text(d, (xx, y0), title, sz, col)
    d.line([(xx, y0 + 52), (xx + w, y0 + 52)], fill=LINE, width=2)
    return y0 + 74


def rows(xx, y0, w, items, rh=64, fs=28, vs=32, sub_fs=23):
    for lab, val, col, sub in items:
        text(d, (xx, y0), lab, fs, GRAY, False)
        text(d, (xx + w, y0), val, vs, col, True, "ra")
        y0 += rh
        if sub:
            text(d, (xx, y0 - 14), sub, sub_fs, DIM, False)
            y0 += 34
    return y0


yy = section(TX, PY - 40, TW, "실측 (렌더 메시)", CYAN)
yy = rows(TX, yy, TW, [
    ("턱–바 거리", "A %+.0f mm   ·   B %+.0f mm" % (CHA, CHB), GREEN,
     "카탈로그 A −120~−80 · B +20~+60 — 이 편의 단일 변수"),
    ("팔꿈치 굴곡", "A %.0f°   ·   B %.0f°" % (ELA, ELB), WHITE,
     "턱이 바에 가까울수록 팔꿈치가 더 굽는다(이 리그 실측 — 카탈로그 120/90 은 내각 표기 혼용)"),
    ("어깨–바", "A %+.0f mm   ·   B %+.0f mm" % (SHA, SHB), WHITE,
     "B 는 견갑을 내려 어깨가 바에 %+.0f mm 더 가깝다" % (SHB - SHA)),
    ("그립 폭 · 바", "600 mm · Ø32 · 2400 mm", CYAN,
     "어깨너비 +10 cm(카탈로그 1.5× 견봉간) · 바는 월드 y=0(몸 앞) — 두 편 고정"),
    ("손–봉 접촉(메시)", "A %+.1f mm   ·   B %+.1f mm" % (CONA, CONB), GREEN,
     "손바닥·손가락 연부가 봉 표면에 닿는다(음수 = 살 압착). 네 손가락이 감싼다"),
    ("바–얼굴 여유(메시)", "A %.0f mm   ·   B %.0f mm" % (FACA, FACB), GREEN,
     "머리 정점에서 바 축까지 − 반지름. 바가 얼굴을 관통하지 않는다(v1 은 −19 mm = 관통)"),
    ("매달림", "발끝 바닥에서 %+.0f · %+.0f mm" % (FOOTA, FOOTB), WHITE,
     "무릎 굽힌 매달림 — 두 편 같은 다리 자세(고정)"),
], rh=64, fs=28, vs=32, sub_fs=23)

yy = section(TX, yy + 10, TW, "QC — 렌더 메시 %d항목(qc.pullup_checks + 그립/얼굴)" % NCHK, CYAN)
for tag, q, col in (("A", QCA, GREEN), ("B", QCB, GREEN)):
    fails = q.get("fails") or []
    text(d, (TX, yy), "%s  %s" % (tag, q.get("verdict", "?")), 34, col if not fails else RED)
    text(d, (TX + 190, yy + 6), ("실패: " + ", ".join(fails)) if fails else
         "턱–바 · 팔꿈치 · 그립(감쌈/접촉) · 손–봉 관통 · 바–얼굴 · 매달림 · 몸통",
         25, GRAY if not fails else RED, False)
    yy += 56
yy = rows(TX, yy + 4, TW, [
    ("팔꿈치 IK 오차", "A %.2f · B %.2f mm" % (QA["wrist_err_mm"], QB["wrist_err_mm"]), WHITE,
     "손목이 바 그립 앵커에 정확히 온다(좌·우 팔 길이가 달라 변마다 굽힘을 따로 푼다)"),
], rh=64, fs=28, vs=32, sub_fs=23)

yy = section(TX, yy + 10, TW, "스펙 근거 — 왜 '턱이 바 위'인가")
for s in ("· StrongLifts·NASM: 상단은 턱이 바를 넘고(가슴이 바에 가깝게), 하강은 팔을 펴 데드행까지.",
          "· Seedman: 상단 팔꿈치 약 90°(내각) · 바는 얼굴 중간 높이 — 과도한 범위로 목을 앞으로 빼지 않는다.",
          "· 광배·중부 승모·능형근이 견갑을 내리고 후인해야 턱이 바를 넘는다 — A 는 이두로 먼저 지친다."):
    text(d, (TX, yy), s, 26, DIM, False)
    yy += 42

yy = section(TX, yy + 8, TW, "이번 수정 (v1 → v2)", RED, 34)
for s in ("① 바–얼굴: 바를 몸통 y=0 에서 몸 앞으로 세우고 몸을 120 mm 뒤로 물렸다 — 얼굴 앞 여유 −19 mm(관통) → +110 mm.",
          "② 오버그립: 공용 grip.py 그립 앵커(손 로컬)로 손목을 역산하고 2본 IK 로 팔을 풀었다. 손가락 굽힘은 봉에 닿는 값으로",
          "    손가락마다 따로(중지 0.98 · 소지 0.69 · 엄지 0.92) — 공통 1.05 는 중지·소지가 봉을 4~10 mm 파고들었다.",
          "③ 구도: 상단 클로즈업(가슴 위) → 3/4 후면 전신(골반~머리~바). 광배·이두 발광과 그립이 한 화면에 들어온다."):
    text(d, (TX, yy), s, 26, GRAY, False)
    yy += 40

yy = section(TX, yy + 8, TW, "턱–바 거리 — 어떻게 쟀나", WHITE, 34)
text(d, (TX, yy), "머리 버텍스(Head 그룹) 최저점 z − 바 축 z. 바는 equipment.PullupBar(Ø32 · 2400 mm) 규격 그대로 세웠다.",
     24, GRAY, False)
text(d, (TX, yy + 40), "A %+.0f mm (바 아래)    ·    B %+.0f mm (바 위)" % (CHA, CHB), 27, GREEN)

text(d, (4336, 2500), "formcheck.ink · 14 · 공용 모듈(pose_v4 2본 IK · grip.py 그립 앵커 · equipment.PullupBar · qc.pullup_checks)",
     22, DIM, False, "ra")
canvas.convert("RGB").save(OUT_SHEET, quality=95)
print("SAVED", OUT_SHEET)

# ================================================================== 카드
CW_, CH_ = 1080, 1920
card = Image.new("RGBA", (CW_, CH_), (10, 11, 13, 255))
c = ImageDraw.Draw(card)
text(c, (48, 44), "PULL-UP", 58, WHITE)
text(c, (48, 114), "턱이 바 아래  vs  바를 넘는다", 30, GRAY, False)
text(c, (1032, 62), "14/14", 30, DIM, False, "ra")

for i, (tag, lab, val, col) in enumerate((("14A_three", "A · CHIN BELOW BAR", "턱 %+.0f mm · 팔꿈치 %.0f°" % (CHA, ELA), RED),
                                          ("14B_three", "B · CHIN OVER BAR", "턱 %+.0f mm · 팔꿈치 %.0f°" % (CHB, ELB), GREEN))):
    x0 = 40 + i * 510
    y0 = 160
    put(card, f"{HERE}/shots/{tag}.png", (x0, y0, x0 + 490, y0 + 700), fill=True, ybias=0.5)
    text(c, (x0 + 2, y0 + 708), lab, 25, col)
    text(c, (x0 + 2, y0 + 742), val, 19, GRAY, False)

rrect(c, (40, 944, 1040, 1162), 16, fill=(15, 17, 21), outline=LINE, width=2)
text(c, (64, 960), "같은 바, 다른 끝 범위", 27, WHITE)
text(c, (64, 1006), "턱–바 거리", 22, GRAY, False)
text(c, (1016, 1004), "A %+.0f mm   ·   B %+.0f mm" % (CHA, CHB), 25, GREEN, True, "ra")
text(c, (64, 1046), "팔꿈치 굴곡", 22, GRAY, False)
text(c, (1016, 1044), "A %.0f°   ·   B %.0f°" % (ELA, ELB), 25, WHITE, True, "ra")
text(c, (64, 1086), "어깨–바", 22, GRAY, False)
text(c, (1016, 1084), "A %+.0f mm  ·  B %+.0f mm" % (SHA, SHB), 24, WHITE, True, "ra")
text(c, (64, 1126), "QC  A %s · B %s" % (QCA.get("verdict", "?"), QCB.get("verdict", "?")), 22, GREEN)

text(c, (48, 1184), "체크", 28, WHITE)
for i, s in enumerate([
    "그립 어깨너비 +10 cm · 손등이 위 · 엄지 감아 쥔다",
    "견갑을 먼저 내리고 당긴다",
    "턱이 바를 넘을 때까지 · 가슴을 바 쪽으로",
    "반동 없이 내려온다",
]):
    text(c, (52, 1222 + i * 34), "· " + s, 21, GRAY, False)

rrect(c, (40, 1366, 1040, 1486), 16, fill=(18, 40, 30), outline=(48, 106, 72), width=2)
text(c, (64, 1384), "정답은 B — 턱이 바를 넘는다", 29, GREEN)
text(c, (64, 1432), "A 는 턱이 %+.0f mm 아래 — 광배가 끝 범위를 못 쓴다" % CHA, 21, GRAY, False)

# 손–봉 그립 띠 — 오버그립 확인
text(c, (48, 1502), "오버그립 — 손가락이 Ø32 봉을 감싼다", 23, WHITE)
rrect(c, (40, 1536, 1040, 1840), 16, fill=(15, 17, 21), outline=LINE, width=2)
put(card, f"{HERE}/shots/14B_grip.png", (46, 1542, 1034, 1832), fill=True)
text(c, (52, 1846), "손–봉 접촉 A %+.1f · B %+.1f mm  ·  바–얼굴 여유 %.0f / %.0f mm" % (CONA, CONB, FACA, FACB),
     18, GRAY, False)

for i, (lab, col) in enumerate((("A  턱이 바 아래 — 빨강: 광배·이두", RED), ("B  턱이 바 위 — 초록: 광배·이두", GREEN))):
    text(c, (48, 1866 + i * 24), lab, 17, col, False)
text(c, (1032, 1890), "formcheck.ink · 14 · 풀업", 16, DIM, False, "ra")
card.convert("RGB").save(OUT_CARD, quality=95)
print("SAVED", OUT_CARD)
