"""compose8 — 02번 squat_knees 검수 시트 + 카드 (공용 밸런스 IK · 전두면 무릎 내밈).

    python3 compose8.py

산출물
  downloads/formcheck_02_squat_knees_v2.png       4400×2600 검수 시트
  downloads/formcheck_02_squat_knees_v2_card.png  1080×1920 카드
"""
# --- 경로 해석: 저장소를 어디에 두어도 동작한다 (FC_OUT · FC_BLEND · BLENDER · FC_XLIBS 로 덮어쓰기)
import os
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)              # formcheck3d/
_OUT = os.environ.get("FC_OUT", "/workspace/downloads")   # 카드·시트 출력 위치
_BLENDER = os.environ.get("BLENDER", "/workspace/tools/blender-4.5.17-linux-x64/blender")
_XLIBS = os.environ.get("FC_XLIBS", "/workspace/tools/lib/usr/lib/x86_64-linux-gnu") + ":"
import json
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = _HERE
S = f"{HERE}/shots"
W, H = 4400, 2600
BG = (11, 12, 14)
PANEL = (17, 19, 23)
WHITE = (232, 235, 240)
DIM = (154, 163, 178)
DIM2 = (110, 118, 132)
RED = (255, 90, 78)
GREEN = (55, 214, 122)
ORANGE = (255, 162, 58)
CYAN = (80, 210, 235)
YELLOW = (238, 206, 92)

FB = os.path.join(_ROOT, "fonts", "NotoSansKR-Bold.otf")
FR = os.path.join(_ROOT, "fonts", "NotoSansKR-Regular.otf")
FB = FB if __import__("os").path.exists(FB) else os.path.join(_ROOT, "fonts", "NotoSansKR-Bold.otf")
FR = FR if __import__("os").path.exists(FR) else os.path.join(_ROOT, "fonts", "NotoSansKR-Regular.otf")

MAN = {}
for line in open(f"{HERE}/_manifest8.jsonl"):
    r = json.loads(line)
    MAN[(r["variant"], r["tag"])] = r          # 같은 태그가 여러 번이면 마지막(재렌더)이 이긴다

QC = {}
for line in open(f"{HERE}/_qc02.jsonl"):
    r = json.loads(line)
    QC[r["variant"]] = r


def f(sz, bold=True):
    return ImageFont.truetype(FB if bold else FR, sz)


def load(p):
    return Image.open(p).convert("RGBA")


def figure(src, w, h, pad=0.04, bg=PANEL, crop=True):
    img = src.copy()
    a = np.array(img)[..., 3]
    ys, xs = np.where(a > 8)
    x0, y0 = 0, 0
    if crop and len(xs):
        x0, y0 = xs.min(), ys.min()
        img = img.crop((x0, y0, xs.max() + 1, ys.max() + 1))
    iw, ih = img.size
    s = min((w * (1 - 2 * pad)) / iw, (h * (1 - 2 * pad)) / ih)
    img = img.resize((max(1, int(iw * s)), max(1, int(ih * s))), Image.LANCZOS)
    panel = Image.new("RGBA", (w, h), bg + (250,))
    ox, oy = (w - img.size[0]) // 2, (h - img.size[1]) // 2
    panel.alpha_composite(img, (ox, oy))

    def to_panel(x, y):
        return (ox + (x - x0) * s, oy + (y - y0) * s)

    return panel, to_panel, s


def figure_pair(srcs, w, h, pad=0.03, bg=PANEL):
    """A/B 두 장을 **같은 크롭·같은 배율**로 패널에 넣는다(비교가 성립하려면 필수).

    두 렌더는 같은 카메라(프레임 공유)로 찍혀 픽셀이 정렬돼 있다 → 알파 bbox 의 합집합을
    한 번만 구해 두 장에 같은 crop/scale 을 적용한다.
    """
    boxes = []
    for src in srcs:
        a = np.array(src)[..., 3]
        ys, xs = np.where(a > 8)
        boxes.append((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
                     if len(xs) else (0, 0, src.size[0], src.size[1]))
    x0 = min(b[0] for b in boxes); y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes); y1 = max(b[3] for b in boxes)
    s = min((w * (1 - 2 * pad)) / max(1, x1 - x0), (h * (1 - 2 * pad)) / max(1, y1 - y0))
    out = []
    for src in srcs:
        img = src.crop((x0, y0, x1, y1))
        img = img.resize((max(1, int((x1 - x0) * s)), max(1, int((y1 - y0) * s))), Image.LANCZOS)
        panel = Image.new("RGBA", (w, h), bg + (250,))
        ox, oy = (w - img.size[0]) // 2, (h - img.size[1]) // 2
        panel.alpha_composite(img, (ox, oy))
        out.append((panel, (lambda _ox, _oy: (lambda x, y: (_ox + (x - x0) * s, _oy + (y - y0) * s)))(ox, oy)))
    return out


def cam_proj(rec):
    cam = rec["cam"]
    ortho, yaw, pitch = cam["ortho"], cam["yaw"], cam["pitch"]
    tx, ty, tz = cam["target"]
    Wp, Hp = rec["res"]
    ppm = max(Wp, Hp) / ortho
    a, p = math.radians(yaw), math.radians(pitch)
    right = np.array([math.sin(a), math.cos(a), 0.0])
    up = np.array([-math.cos(a) * math.sin(p), math.sin(a) * math.sin(p), math.cos(p)])

    def proj(x, y, z):
        d = np.array([x - tx, y - ty, z - tz])
        return (Wp / 2 + float(d @ right) * ppm, Hp / 2 - float(d @ up) * ppm)

    return proj


def rrect(d, box, r, fill=None, outline=None, width=2):
    d.rounded_rectangle(box, r, fill=fill, outline=outline, width=width)


def text(d, xy, s, size, col=WHITE, bold=True, anchor="la"):
    d.text(xy, s, font=f(size, bold), fill=col, anchor=anchor)


def textlen(d, s, size, bold=True):
    return d.textlength(s, font=f(size, bold))


def canvas_bg(w=W, h=H):
    c = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(c)
    for y in range(0, h, 2):
        t = y / h
        d.rectangle([0, y, w, y + 2], fill=(int(10 + 10 * t), int(11 + 11 * t), int(14 + 13 * t)))
    return c, ImageDraw.Draw(c)


def dash(d, p0, p1, col, width=3, dash_len=14, gap=10):
    x0, y0 = p0
    x1, y1 = p1
    L = math.hypot(x1 - x0, y1 - y0)
    if L < 1:
        return
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    t = 0.0
    while t < L:
        e = min(L, t + dash_len)
        d.line([x0 + ux * t, y0 + uy * t, x0 + ux * e, y0 + uy * e], fill=col, width=width)
        t = e + gap


# ---------------------------------------------------------------- 전면 주석(02의 핵심)
def annotate_front(img, to_panel, rec, col, fs=24, chip=False, arrows=True):
    """정면 컷: **2번째 발가락 선**(발볼 중심 수직선) 위에 무릎이 있는가 + 무릎 간격 브래킷.

    카메라 yaw=90(정면) 이므로 화면 x 는 월드 x 와 선형이다 → 수직선은 화면에서도 수직.
    기준선은 노랑, 측정점(무릎)은 변형 색 — 기준과 측정을 색으로 분리한다.
    """
    d = ImageDraw.Draw(img)
    proj = cam_proj(rec)
    Wp, Hp = img.size
    kf = rec["kfrontal"]
    kz = 0.5 * (kf["Left"]["knee_pt"][2] + kf["Right"]["knee_pt"][2])
    for s_ in ("Left", "Right"):
        p = kf[s_]
        x0, y0 = to_panel(*proj(p["ball_pt"][0], p["ball_pt"][1], 0.0))
        x1, y1 = to_panel(*proj(p["ball_pt"][0], p["ball_pt"][1], kz + 0.075))
        dash(d, (x0, y0), (x1, y1), YELLOW + (225,), width=3, dash_len=14, gap=9)
    for s_ in ("Left", "Right"):
        p = kf[s_]
        kx, ky = to_panel(*proj(p["knee_pt"][0], p["knee_pt"][1], p["knee_pt"][2]))
        bx, by = to_panel(*proj(p["ball_pt"][0], p["knee_pt"][1], p["knee_pt"][2]))
        r = 11
        d.ellipse([kx - r, ky - r, kx + r, ky + r], outline=col + (255,), width=4)
        d.ellipse([kx - 3, ky - 3, kx + 3, ky + 3], fill=col + (255,))
        if arrows and abs(bx - kx) > 14:
            d.line([kx, ky, bx, by], fill=col + (235,), width=4)
            sgn = 1.0 if bx > kx else -1.0
            d.polygon([(bx, by), (bx - sgn * 16, by - 10), (bx - sgn * 16, by + 10)], fill=col + (255,))
    lx, ly = to_panel(*proj(kf["Left"]["knee_pt"][0], kf["Left"]["knee_pt"][1], kz))
    rx, ry = to_panel(*proj(kf["Right"]["knee_pt"][0], kf["Right"]["knee_pt"][1], kz))
    yy = 0.5 * (ly + ry) - 26
    d.line([lx, yy, rx, yy], fill=col + (235,), width=4)
    for xx in (lx, rx):
        d.line([xx, yy - 9, xx, yy + 9], fill=col + (235,), width=4)
    if chip:
        lab = "무릎 간격 %.0f mm" % kf["knee_gap_mm"]
        tw = textlen(d, lab, fs)
        cx = 0.5 * (lx + rx)
        rrect(d, [cx - tw / 2 - 12, yy - fs - 20, cx + tw / 2 + 12, yy - 10], 8, fill=(8, 9, 11, 232))
        d.text((cx - tw / 2, yy - fs - 16), lab, font=f(fs), fill=col)
    return img


def annotate_foot(img, to_panel, rec, fs=26):
    """발 컷: FLOOR 0 점선 + 뒤꿈치 mm 칩 + 안쪽 아치 높이."""
    d = ImageDraw.Draw(img)
    proj = cam_proj(rec)
    Wp, Hp = img.size
    gap = rec["heel_mm"]
    col = ORANGE if gap > 8 else GREEN
    hx, hy, hz = rec["heel_pt"]
    x1, y1 = to_panel(*proj(hx, hy, hz))
    x2, y2 = to_panel(*proj(hx, hy, 0.0))
    yf = y2
    for x in range(int(max(0, x1 - 330)), int(min(Wp - 10, x1 + 420)), 24):
        d.line([x, yf, x + 12, yf], fill=(150, 158, 172, 215), width=3)
    d.text((10, int(min(Hp - 26, yf + 8))), "FLOOR 0", font=f(20, False), fill=(150, 158, 172))
    lab = f"뒤꿈치 {gap:.1f} mm"
    tw = textlen(d, lab, fs)
    rrect(d, [8, 8, 8 + tw + 24, 12 + fs + 12], 9, fill=(6, 6, 8, 238))
    d.text((18, 12), lab, font=f(fs), fill=col)
    return img


def annotate_side(img, to_panel, rec, fs=30, com_fs=26, chip_fs=24, compact=False):
    """측면 컷: 바닥선 + 지지면 바 + CoM 수직투영 작도 + 우상단 수치 칩."""
    d = ImageDraw.Draw(img)
    proj = cam_proj(rec)
    Wp, Hp = img.size
    com = rec["com"]
    gap = rec["heel_mm"]
    col = ORANGE if gap > 8 else GREEN
    span = com["support"]["ap_mm"][1] - com["support"]["ap_mm"][0]
    hx, hy, hz = rec["heel_pt"]
    x1, y1 = to_panel(*proj(hx, hy, hz))
    x2, y2 = to_panel(*proj(hx, hy, 0.0))
    yf = y2
    for x in range(int(max(0, x1 - 24)), int(min(Wp - 8, x1 + 190)), 18):
        d.line([x, yf, x + 9, yf], fill=(150, 158, 172, 165), width=2)
    xb = int(x1 + 40)
    if xb < Wp - 10:
        d.line([xb, y1, xb, y2], fill=col + (255,), width=3)
        for yy in (y1, y2):
            d.line([xb - 8, yy, xb + 8, yy], fill=col + (255,), width=3)
    rear, front = com["support"]["ap_mm"]
    bx0 = to_panel(*proj(0.0, -rear / 1000.0, 0.0))[0]
    bx1 = to_panel(*proj(0.0, -front / 1000.0, 0.0))[0]
    by = yf + 14
    d.line([bx0, by, bx1, by], fill=(126, 138, 156, 255), width=9)
    for xx in (bx0, bx1):
        d.line([xx, by - 7, xx, by + 7], fill=(126, 138, 156, 255), width=4)
    xc = 0.5 * (bx0 + bx1)
    d.polygon([(xc - 7, by - 14), (xc + 7, by - 14), (xc, by - 5)], fill=(126, 138, 156, 235))
    cx, cy, cz = [v / 1000.0 for v in com["com_mm"]]
    px, pz = to_panel(*proj(cx, cy, cz))
    fx, fz = to_panel(*proj(cx, cy, 0.0))
    for yy in range(int(pz), int(fz), 20):
        d.line([px, yy, px, min(yy + 11, fz)], fill=CYAN + (205,), width=3)
    r = 8
    d.ellipse([px - r, fz - r, px + r, fz + r], fill=CYAN + (255,))
    d.ellipse([px - r, pz - r, px + r, pz + r], fill=(11, 12, 14, 255), outline=CYAN + (255,), width=4)
    if not compact:
        d.text((px + 13, pz - (com_fs + 12)), "CoM", font=f(com_fs), fill=CYAN)
    off = com["offset_mm"]
    oc = GREEN if abs(off) <= 30 else RED
    l1 = f"CoM {off:+.1f} mm"
    l2 = f"지지면 {span:.0f} mm · 여유 {com['margin_mm']:+.0f} mm" if not compact else f"지지면 {span:.0f} mm"
    w1 = textlen(d, l1, chip_fs)
    w2 = textlen(d, l2, chip_fs - 6, False)
    cw = int(max(w1, w2) + 26)
    ch_h = int(chip_fs * 2 + 26)
    rrect(d, [Wp - cw - 10, 8, Wp - 10, 8 + ch_h], 8, fill=(8, 9, 11, 232))
    d.text((Wp - cw - 10 + 13, 12), l1, font=f(chip_fs), fill=oc)
    d.text((Wp - cw - 10 + 13, 12 + chip_fs + 6), l2, font=f(chip_fs - 6, False), fill=(170, 178, 192))
    return img


# ---------------------------------------------------------------- CoM 분절 기여
SEG_ROWS = [("머리·목", ["head"]), ("흉곽", ["thorax"]), ("골반", ["pelvis"]),
            ("상완", ["upperarm_Left", "upperarm_Right"]), ("전완", ["forearm_Left", "forearm_Right"]),
            ("손", ["hand_Left", "hand_Right"]), ("허벅지", ["thigh_Left", "thigh_Right"]),
            ("종아리", ["shank_Left", "shank_Right"]), ("발", ["foot_Left", "foot_Right"])]


def segment_panel(canvas, d, x, y, w, h, com, fs=19):
    text(d, (x, y), "CoM 분절 기여", 21, DIM2)
    text(d, (x, y + 26), "질량% × (분절 CoM − 전신 CoM) [mm]   합 = 0", 15, (100, 108, 122), False)
    seg, mp = com["segments"], com["mass_pct"]
    com_ap = com["com_ap_mm"]
    items = []
    for ko, keys in SEG_ROWS:
        keys = [k for k in keys if k in seg]
        if not keys:
            continue
        mm = sum(mp[k] for k in keys) / 100.0
        ap = sum(mp[k] * (-seg[k][1]) for k in keys) / max(sum(mp[k] for k in keys), 1e-9)
        items.append((ko, mm * 100, mm * (ap - com_ap)))
    scale = max(abs(v) for _, _, v in items) or 1.0
    x_zero = x + 118 + (w - 118 - 66) / 2.0
    bw = (w - 118 - 66) / 2.0
    yy = y + 52
    for ko, mass, v in items:
        text(d, (x, yy), ko, fs, WHITE, False)
        text(d, (x + 92, yy + 1), f"{mass:.0f}%", 15, (120, 128, 142), False, "ra")
        L = max(2.0, abs(v) / scale * bw)
        col = (86, 208, 226) if v > 0 else (188, 126, 112)
        if v > 0:
            d.rectangle([x_zero, yy + 4, x_zero + L, yy + 14], fill=col)
        else:
            d.rectangle([x_zero - L, yy + 4, x_zero, yy + 14], fill=col)
        text(d, (x + w - 2, yy), f"{v:+.0f}", 16, col, False, "ra")
        yy += 31
    d.line([x_zero, y + 48, x_zero, yy + 2], fill=(56, 60, 70), width=2)
    text(d, (x, yy + 6), "＋ 앞으로 당김    − 뒤로 당김", 15, (100, 108, 122), False)


def metric_rows(d, x, y, w, title, rows, sub=None, fs=19, vs=23, rh=37):
    text(d, (x, y), title, 21, DIM2)
    y += 28
    if sub:
        text(d, (x, y), sub, 15, (100, 108, 122), False)
        y += 24
    for lab, val, col in rows:
        text(d, (x, y), lab, fs, DIM, False)
        text(d, (x + w, y - 4), val, vs, col, True, "ra")
        y += rh
    return y


def solver_panel(d, x, y, w, v):
    q = QC[v]
    ang = q["angles"]
    sol = q["solver"]
    text(d, (x, y), "공용 밸런스 IK — shared/balance.py", 20, DIM2)
    text(d, (x, y + 26), f"cost {sol['cost']:.3f} · {sol['iterations']}회 평가 · DF {sol['df_available_deg']:.1f}°", 15,
         (100, 108, 122), False)
    yy = y + 48
    for lab, key, val2 in (("고관절 hip / 정강이 shin", "hip", ang.get("shin")),
                           ("몸통 torso / 어깨 arm", "torso", ang.get("arm_flex")),
                           ("무릎 내밈 valgus / 대퇴회전", "valgus", ang.get("femur_rot"))):
        text(d, (x, yy), lab, 16, DIM, False)
        if key == "valgus":
            val = f"{float(ang.get('valgus', 0)):.0f}° / {float(ang.get('femur_rot', 0)):.0f}°"
        else:
            val = f"{float(ang.get(key, 0)):.1f}° / {float(val2 or 0):.1f}°"
        text(d, (x + w, yy), val, 18, WHITE, True, "ra")
        yy += 25
    return yy + 4


QC_ROWS = ["CoM 지지면 내부", "지지면 경계 여유", "CoM 기준점 오프셋", "양발 접지 높이차",
           "해석모델 vs 메시 CoM", "골반-무릎 높이(의자 앉기 판별)", "골반 뒤쪽 이동(hip_back)",
           "정강이-몸통 평행성", "무릎 굴곡(자연 범위)", "고관절 굴곡(자연 범위)",
           "의자 앉기 복합 가드(골반높이+엉덩이)", "무팔 CoM 지지면 여유", "어깨 굴곡(카운터밸런스)"]


def gate_panel(d, x, y, w, v, row_h=22):
    q = QC[v]
    gm = {c["name"]: c for c in q["checks"]}
    verdict = q["verdict"]
    vc = GREEN if verdict == "PASS" else (ORANGE if verdict == "WARN" else RED)
    text(d, (x, y), "렌더 전 QC 게이트 — shared/qc.py", 20, DIM2)
    bw = 100
    rrect(d, [x + w - bw, y - 7, x + w, y + 23], 8,
          fill=(18, 46, 30) if verdict == "PASS" else (52, 20, 20),
          outline=(30, 90, 54) if verdict == "PASS" else (110, 44, 40))
    text(d, (x + w - bw / 2, y - 3), verdict, 19, vc, True, "ma")
    text(d, (x, y + 24), f"{len(q['checks'])}항목 전체 · 실패 {len(q['fails'])} · 경고 {len(q['warnings'])}", 15,
         (100, 108, 122), False)
    yy = y + 46
    short = {"골반-무릎 높이(의자 앉기 판별)": "골반-무릎 높이", "골반 뒤쪽 이동(hip_back)": "골반 뒤쪽(hip_back)",
             "의자 앉기 복합 가드(골반높이+엉덩이)": "의자 앉기 복합 가드", "어깨 굴곡(카운터밸런스)": "어깨 굴곡"}
    for name in QC_ROWS:
        c = gm.get(name)
        if not c:
            continue
        lv = c["level"]
        col = GREEN if lv == "PASS" else (ORANGE if lv == "WARN" else RED)
        text(d, (x, yy), "✓" if lv == "PASS" else "✗", 15, col)
        text(d, (x + 19, yy), short.get(name, name), 15, WHITE if lv == "PASS" else (216, 190, 140), False)
        val = c["value"]
        vs = f"{val:.1f}" if isinstance(val, float) else str(val)
        text(d, (x + w - 2, yy), vs, 15, col, False, "ra")
        yy += row_h
    return yy


# ---------------------------------------------------------------- 카드
def make_card():
    CW, CH = 1080, 1920
    card = Image.new("RGBA", (CW, CH), (14, 15, 19, 255))
    cd = ImageDraw.Draw(card)
    rrect(cd, [0, 0, CW - 1, CH - 1], 26, outline=(44, 48, 56), width=3)
    text(cd, (56, 44), "A  vs  B", 38, DIM)
    text(cd, (56, 92), "WHICH ONE IS CORRECT?", 50, WHITE)
    text(cd, (CW - 56, 52), "02/14", 34, DIM2, True, "ra")

    pw, ph = CW - 96, 630
    CARD = figure_pair([load(f"{S}/f_02A_legs.png"), load(f"{S}/f_02B_legs.png")], pw, ph,
                       pad=0.015, bg=(20, 22, 27))
    for i, v in enumerate(("02A", "02B")):
        rec = MAN[(v, "legs")]
        col = RED if v == "02A" else GREEN
        pa, mp = CARD[i]
        annotate_front(pa, mp, rec, col, fs=22, chip=False)
        y = 158 + i * (ph + 90)
        card.alpha_composite(pa, (48, y))
        cd = ImageDraw.Draw(card)
        kf = rec["kfrontal"]
        lab, sub = (("A", "KNEE VALGUS · 무릎이 안쪽으로 무너짐") if v == "02A"
                    else ("B", "KNEE TRACKING · 무릎이 발끝을 따라감"))
        yy = y + ph + 6
        text(cd, (56, yy), lab, 40, col)
        text(cd, (100, yy + 8), sub, 27, WHITE)
        text(cd, (CW - 52, yy - 4), f"무릎 {kf['knee_gap_mm']:.0f} mm", 26, col, True, "ra")
        text(cd, (CW - 52, yy + 30), f"발끝 선에서 {kf['Left']['knee_over_ball_mm']:+.0f} mm", 23, DIM, False, "ra")

    by = 1590
    rrect(cd, [48, by, CW - 48, by + 218], 18, fill=(19, 21, 26), outline=(40, 44, 52), width=2)
    ka, kb = MAN[("02A", "legs")]["kfrontal"], MAN[("02B", "legs")]["kfrontal"]
    text(cd, (72, by + 18), "무릎이 10° 안으로 돌면 — 간격이 좁아지고 발끝 선을 벗어난다", 25, WHITE)
    text(cd, (72, by + 60), f"무릎 간격 {kb['knee_gap_mm']:.0f} → {ka['knee_gap_mm']:.0f} mm"
                            f"   ·   발끝 선 오프셋 {kb['Left']['knee_over_ball_mm']:+.0f} → "
                            f"{ka['Left']['knee_over_ball_mm']:+.0f} mm", 24, DIM)
    text(cd, (72, by + 100), f"균형은 둘 다 선다 — CoM 지지면 여유 A {QC['02A']['qc']['margin_mm']:+.0f} mm · "
                             f"B {QC['02B']['qc']['margin_mm']:+.0f} mm", 23, DIM2, False)
    text(cd, (72, by + 136), "다른 건 무게중심이 아니라 무릎의 방향이다", 23, CYAN, False)
    text(cd, (72, by + 186), "무릎이 발끝을 따라가야 내측 무릎·슬개골에 걸리는 비틀림이 사라진다", 21, DIM2, False)

    text(cd, (56, 1826), "정답은 B — 무릎이 발끝(2번째 발가락) 선 위", 32, WHITE)
    text(cd, (56, CH - 32), "FORMCHECK · 3D 해부 마네킹 · 공용 밸런스 IK rev.8", 21, DIM2, False)
    return card


# ---------------------------------------------------------------- 시트
def make_sheet():
    canvas, d = canvas_bg()
    text(d, (70, 40), "02 / 14 · SQUAT", 36, DIM)
    text(d, (70, 84), "무릎 안쪽 붕괴  vs  발끝 정렬", 56, WHITE)
    text(d, (70, 188), "rev.8 — 시상면 자세(깊이 45 mm · 몸통 · 팔)는 A/B 공통으로 공용 밸런스 IK가 한 번만 풀고, "
                       "전두면 변수만 다르다.", 22, DIM, False)
    text(d, (70, 218), "hip·발목을 고정한 채 무릎을 hip→ankle 축 둘레로 회전 — 회전축 위의 두 점까지 거리가 보존되므로 "
                       "발이 미끄러지지 않고 대퇴·정강이 길이도 그대로다.", 22, DIM, False)
    d.line([70, 252, W - 70, 252], fill=(38, 41, 48), width=2)

    card = make_card()
    canvas.paste(card.convert("RGB").resize((1010, 1795), Image.LANCZOS), (70, 274))
    text(d, (70, 274 + 1795 + 14), "완성 카드 미리보기 (1080×1920)", 24, DIM2, False)

    RX = 1150
    ROW_H = 1008
    rows = [("A", "KNEE VALGUS", "무릎 안쪽 붕괴 — 무릎이 발끝 선에서 58 mm 벗어난다", RED, 262),
            ("B", "KNEE TRACKING", "발끝 정렬 — 무릎이 2번째 발가락 선 위(+3 mm)", GREEN, 262 + ROW_H)]

    PAIRS = {tag: figure_pair([load(f"{S}/f_02A_{tag}.png"), load(f"{S}/f_02B_{tag}.png")], ww, hh, pad=pp)
             for tag, ww, hh, pp in (("front", 500, 790, 0.015), ("legs", 470, 330, 0.02),
                                     ("foot", 470, 330, 0.03), ("side", 560, 790, 0.02),
                                     ("hand", 300, 300, 0.02))}

    for v, en, kn, col, y0 in rows:
        i_v = 0 if v == "A" else 1
        vt = f"02{v}"
        rec_f = MAN[(vt, "front")]
        rec_s = MAN[(vt, "side")]
        kf = rec_f["kfrontal"]
        ms_ = rec_f["meas"]
        q = QC[vt]
        qm = q["qc"]
        span = rec_s["com"]["support"]["ap_mm"][1] - rec_s["com"]["support"]["ap_mm"][0]
        rrect(d, [RX - 20, y0 - 46, W - 70, y0 + ROW_H - 46], 22, fill=PANEL)
        text(d, (RX + 10, y0 - 34), v, 46, col)
        text(d, (RX + 62, y0 - 26), en, 31, WHITE)
        text(d, (RX + 68, y0 + 16), kn, 23, DIM, False)
        ok = q["verdict"] == "PASS"
        bw = 156
        rrect(d, [W - 90 - bw, y0 - 40, W - 90, y0 + 18], 12,
              fill=(18, 46, 30) if ok else (52, 20, 20), outline=(30, 90, 54) if ok else (110, 44, 40))
        text(d, (W - 90 - bw / 2, y0 - 32), f"QC {q['verdict']}", 25, GREEN if ok else RED, True, "ma")

        py = y0 + 62
        # ① 정면 전신 (+ 2번째 발가락 선 · 무릎 간격)
        fr, mf = PAIRS["front"][i_v]
        annotate_front(fr, mf, rec_f, col, fs=20)
        canvas.paste(fr.convert("RGB"), (RX + 2, py + 6))
        text(d, (RX + 8, py + 800), "① 정면 — 무릎 간격 %.0f mm · 발끝 선에서 %+.0f mm" % (kf["knee_gap_mm"], kf["Left"]["knee_over_ball_mm"]), 20, DIM, False)

        # ② 무릎 확대(정면 · 팔 제거)
        kr, mk = PAIRS["legs"][i_v]
        annotate_front(kr, mk, MAN[(vt, "legs")], col, fs=18)
        canvas.paste(kr.convert("RGB"), (RX + 520, py + 6))
        text(d, (RX + 526, py + 342), "② 무릎 확대 — ┄ 발끝 선 · ○ 무릎 중심 (팔 제거)", 20, DIM, False)

        # ③ 발 접지
        fp, mp_ = PAIRS["foot"][i_v]
        annotate_foot(fp, mp_, MAN[(vt, "foot")], fs=22)
        canvas.paste(fp.convert("RGB"), (RX + 520, py + 382))
        text(d, (RX + 526, py + 718), f"③ 발 접지 — 평발 유지 (뒤꿈치 {MAN[(vt, 'foot')]['heel_mm']:.1f} mm · "
                                      f"앞꿈치 {MAN[(vt, 'foot')]['ball_mm']:.1f} mm)", 20, DIM, False)

        # ④ 측면 + CoM 작도
        sp, ms2 = PAIRS["side"][i_v]
        annotate_side(sp, ms2, rec_s, com_fs=20, chip_fs=21)
        canvas.paste(sp.convert("RGB"), (RX + 1010, py + 6))
        text(d, (RX + 1016, py + 800), "④ 측면 — A/B 동일 자세 · CoM 수직투영과 지지면", 20, DIM, False)

        # ⑤ 손·팔
        hp, mhp = PAIRS["hand"][i_v]
        canvas.paste(hp.convert("RGB"), (RX + 1590, py + 6))
        text(d, (RX + 1590, py + 310), "⑤ 손·팔 — relaxed_open", 20, DIM, False)
        text(d, (RX + 1590, py + 338), f"어깨 {ms_['Left']['shoulder_flexion']:.0f}° · "
                                       f"팔꿈치 {ms_['Left']['elbow_flexion']:.0f}°", 19, DIM2, False)

        # ⑥ 실측 — 전두면(02의 증거) + 시상면(공통)
        mx = RX + 1920
        y6 = metric_rows(d, mx, py + 6, 400, "전두면 실측 — 메시", [
            ("무릎 간격", f"{kf['knee_gap_mm']:.0f} mm", col),
            ("무릎 − 발끝 선(2·3번째)", f"{kf['Left']['knee_over_ball_mm']:+.0f} mm", col),
            ("대퇴 내회전", f"{kf['femur_rot_deg']:.0f}°", WHITE),
            ("발 접지 (두 변형 공통)", f"뒤꿈치 {rec_f['heel_mm']:.1f} mm", WHITE),
        ], sub=f"발 간격 {kf['ankle_gap_mm']:.0f} mm · 무릎 중심 x ±{abs(kf['Left']['knee_x_mm']):.0f} mm")
        y6 = metric_rows(d, mx, y6 + 8, 400, "시상면 실측 — 깊이·몸통·팔 동일", [
            ("무릎 굴곡", f"{ms_['Left']['knee_flexion']:.1f}°", WHITE),
            ("정강이 앞기울기 (발목 DF)", f"{ms_['Left']['shin_incline']:.1f}°", WHITE),
            ("몸통 앞숙임", f"{ms_['torso_incline']:.1f}°", WHITE),
            ("고관절 굴곡", f"{ms_['Left']['hip_flexion']:.1f}°", WHITE),
            ("골반 높이 − 무릎 높이", f"{qm['hip_minus_knee_mm']:+.1f} mm", GREEN),
            ("골반 뒤쪽 (hip_back)", f"{qm['hip_back_mm']:.0f} mm", WHITE),
            ("CoM 오프셋 (발 중심)", f"{qm['offset_mm']:+.1f} mm", GREEN if abs(qm["offset_mm"]) <= 30 else RED),
            ("지지면 폭 / 경계 여유", f"{span:.0f} / {qm['margin_mm']:+.0f} mm", WHITE),
            ("무팔 CoM 여유", f"{qm['arm_free_margin_mm']:+.0f} mm", GREEN),
        ], sub="정강이만 전두 기울기 때문에 ±1.6° 차", rh=34, fs=18, vs=21)

        # ⑦ CoM 분절 · 솔버 · QC
        x7 = RX + 2350
        segment_panel(canvas, d, x7, py + 6, 430, 350, rec_s["com"])
        y7 = solver_panel(d, x7, py + 372, 430, vt)
        gate_panel(d, x7, y7 + 12, 430, vt)

    # ---------------- 하단 밴드
    band_y = 2330
    rrect(d, [70, band_y, W - 70, band_y + 200], 18, fill=(15, 17, 21))
    text(d, (100, band_y + 18), "02번이 01번과 다른 점 — 변수는 시상면이 아니라 전두면이다", 25, WHITE)
    text(d, (100, band_y + 58),
         "① 깊이(골반이 무릎 아래 45 mm)·몸통·팔·스탠스는 두 변형이 같다(스펙의 held_constant). "
         "공용 밸런스 IK(shared/balance.py)가 이 시상면 자세를 한 번만 푼다.", 21, DIM, False)
    text(d, (100, band_y + 94),
         "② 전두면은 frontal_pose 가 hip·ankle 을 고정한 채 무릎을 hip→ankle 축 둘레로 회전한다 — 회전축 위의 두 점까지 "
         "거리가 보존되므로 |대퇴|·|정강이| 가 그대로이고 발이 미끄러지지 않는다.", 21, DIM, False)
    text(d, (100, band_y + 130),
         "③ 정강이 전두 −4°(발끝 8° 바깥)는 두 변형 공통 스탠스로, 이 리그에서 무릎이 2번째 발가락 선 위에 서는 값이다"
         " — B 의 오프셋이 +3 mm 인 이유(발끝 선 = 발볼 2·3번째 발허리뼈 머리 중심의 수직선). 렌더: Blender Cycles 오쏘 · A/B 동일 카메라·조명.", 21, DIM2, False)

    text(d, (W - 70, 58), "@formcheck.ink · A vs B 해부 마네킹", 27, DIM, False, "ra")
    text(d, (W - 70, 100), "2026-12-01 · rev.8 (공용 밸런스 IK + 전두면 무릎 내밈 · 렌더 전 QC 25항목)", 27, DIM2, False, "ra")
    canvas.save(os.path.join(_OUT, "formcheck_02_squat_knees_v2.png"))
    card.convert("RGB").save(os.path.join(_OUT, "formcheck_02_squat_knees_v2_card.png"))
    print("saved v2")


if __name__ == "__main__":
    make_sheet()
