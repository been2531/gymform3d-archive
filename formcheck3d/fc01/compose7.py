"""compose6 — 01번 squat_heels rev.7 시트 + 카드(공용 밸런스 IK 해).

rev.6: ① 지지면(Support Polygon) 위에 전신 CoM 수직투영을 직접 작도 ② CoM 오프셋(mm) 실측 표기
        ③ 공용 검증기(shared/com_validator.py) 판정 체크리스트 ④ 동작유형(support_mode) 표기

    python3 compose6.py
"""
# --- 경로 해석: 저장소를 어디에 두어도 동작한다 (FC_OUT · FC_BLEND · BLENDER · FC_XLIBS 로 덮어쓰기)
import os
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)              # formcheck3d/
_OUT = os.environ.get("FC_OUT", "/workspace/downloads")   # 카드·시트 출력 위치
_BLENDER = os.environ.get("BLENDER", "/workspace/tools/blender-4.5.17-linux-x64/blender")
_XLIBS = os.environ.get("FC_XLIBS", "/workspace/tools/lib/usr/lib/x86_64-linux-gnu") + ":"
import json, math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = _HERE
S = f"{HERE}/shots7"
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

FB = os.path.join(_ROOT, "fonts", "NotoSansKR-Bold.otf")
FR = os.path.join(_ROOT, "fonts", "NotoSansKR-Regular.otf")


def f(sz, bold=True):
    return ImageFont.truetype(FB if bold else FR, sz)


MAN = {}
for line in open(f"{HERE}/_manifest7.jsonl"):
    r = json.loads(line)
    MAN[(r["variant"], r["tag"])] = r

A, B = MAN[("01A", "side")], MAN[("01B", "side")]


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


# ---------------------------------------------------------------- 주석: 발 컷
def annotate_foot(img, to_panel, rec, fs=30):
    """발 컷: FLOOR 0 점선 + 뒤꿈치 브래킷 + mm 칩(브래킷 바깥쪽, 겹침 없이)."""
    d = ImageDraw.Draw(img)
    proj = cam_proj(rec)
    Wp, Hp = img.size
    gap = rec["heel_mm"]
    col = ORANGE if gap > 8 else GREEN
    hx, hy, hz = rec["heel_pt"]
    x1, y1 = to_panel(*proj(hx, hy, hz))
    x2, y2 = to_panel(*proj(hx, hy, 0.0))
    yf = y2
    for x in range(int(max(0, x1 - 360)), int(min(Wp - 10, x1 + 420)), 24):
        d.line([x, yf, x + 12, yf], fill=(150, 158, 172, 215), width=3)
    d.text((10, int(min(Hp - 26, yf + 8))), "FLOOR 0", font=f(20, False), fill=(150, 158, 172))
    xb = int(min(x1, x2) - 46)
    d.line([xb, y1, xb, y2], fill=col + (255,), width=4)
    for yy in (y1, y2):
        d.line([xb - 11, yy, xb + 11, yy], fill=col + (255,), width=4)
    # 수치는 패널 좌상단 칩으로(그림과 겹치지 않게)
    lab = f"뒤꿈치 {gap:.1f} mm"
    tw = textlen(d, lab, fs)
    rrect(d, [8, 8, 8 + tw + 24, 12 + fs + 12], 9, fill=(6, 6, 8, 238))
    d.text((18, 12), lab, font=f(fs), fill=col)
    return img


# ---------------------------------------------------------------- 주석: 측면 + CoM
def annotate_side(img, to_panel, rec, fs=30, com_fs=26, chip_fs=24, compact=False):
    """측면 컷: 바닥선 + **지지면 바 + CoM 수직투영 작도** + 우상단 수치 칩.

    겹침을 피하려고 수치는 그림 위가 아니라 패널 우상단에 모아 적는다.
    """
    d = ImageDraw.Draw(img)
    proj = cam_proj(rec)
    Wp, Hp = img.size
    com = rec["com"]
    gap = rec["heel_mm"]
    col = ORANGE if gap > 8 else GREEN
    span = com["support"]["ap_mm"][1] - com["support"]["ap_mm"][0]

    # 바닥선
    hx, hy, hz = rec["heel_pt"]
    x1, y1 = to_panel(*proj(hx, hy, hz))
    x2, y2 = to_panel(*proj(hx, hy, 0.0))
    yf = y2
    for x in range(int(max(0, x1 - 24)), int(min(Wp - 8, x1 + 190)), 18):
        d.line([x, yf, x + 9, yf], fill=(150, 158, 172, 165), width=2)

    # 뒤꿈치 브래킷(작게)
    xb = int(x1 + 40)
    if xb < Wp - 10:
        d.line([xb, y1, xb, y2], fill=col + (255,), width=3)
        for yy in (y1, y2):
            d.line([xb - 8, yy, xb + 8, yy], fill=col + (255,), width=3)

    # 지지면 바
    rear, front = com["support"]["ap_mm"]
    bx0 = to_panel(*proj(0.0, -rear / 1000.0, 0.0))[0]
    bx1 = to_panel(*proj(0.0, -front / 1000.0, 0.0))[0]
    by = yf + 14
    d.line([bx0, by, bx1, by], fill=(126, 138, 156, 255), width=9)
    for xx in (bx0, bx1):
        d.line([xx, by - 7, xx, by + 7], fill=(126, 138, 156, 255), width=4)
    # 지지면 중심 표식(작은 역삼각)
    xc = 0.5 * (bx0 + bx1)
    d.polygon([(xc - 7, by - 14), (xc + 7, by - 14), (xc, by - 5)], fill=(126, 138, 156, 235))

    # CoM 수직투영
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

    # 우상단 수치 칩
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


# ---------------------------------------------------------------- QC 게이트 데이터
QC7 = {}
for _l in open(f"{HERE}/_qc7.jsonl"):
    _r = json.loads(_l)
    QC7[_r["variant"]] = _r
# A/B 카드·시트 공통: 마지막 렌더 매니페스트 기준
A, B = MAN[("01A", "side")], MAN[("01B", "side")]

GATE_ROWS = ["CoM 지지면 내부", "무팔 CoM 지지면 여유",
             "골반-무릎 높이(의자 앉기 판별)", "골반 뒤쪽 이동(hip_back)",
             "무릎 굴곡(자연 범위)", "몸통 앞숙임", "어깨 굴곡(카운터밸런스)",
             "의자 앉기 복합 가드(골반높이+엉덩이)"]


def gate_map(v):
    return {c["name"]: c for c in QC7[v]["checks"]}


# ---------------------------------------------------------------- 카드
def make_card():
    CW, CH = 1080, 1920
    card = Image.new("RGBA", (CW, CH), (14, 15, 19, 255))
    cd = ImageDraw.Draw(card)
    rrect(cd, [0, 0, CW - 1, CH - 1], 26, outline=(44, 48, 56), width=3)
    text(cd, (56, 46), "A  vs  B", 38, DIM)
    text(cd, (56, 94), "WHICH ONE IS CORRECT?", 50, WHITE)
    text(cd, (CW - 56, 56), "01/14", 34, DIM2, True, "ra")

    pw, ph = CW - 96, 556
    pa, mpA, _ = figure(load(f"{S}/f_01A_side.png"), pw, ph, pad=0.085, bg=(20, 22, 27))
    pb, mpB, _ = figure(load(f"{S}/f_01B_side.png"), pw, ph, pad=0.085, bg=(20, 22, 27))
    annotate_side(pa, mpA, A, com_fs=19, chip_fs=19, compact=True)
    annotate_side(pb, mpB, B, com_fs=19, chip_fs=19, compact=True)
    card.alpha_composite(pa, (48, 158))
    card.alpha_composite(pb, (48, 806))
    cd = ImageDraw.Draw(card)
    for i, (lab, sub, col, mm, span) in enumerate((
            ("A", "HEELS LIFT · 뒤꿈치 들림", RED, A["heel_mm"], A["com"]["support"]["ap_mm"]),
            ("B", "FLAT FOOT · 평발 접지", GREEN, B["heel_mm"], B["com"]["support"]["ap_mm"]))):
        y = 158 + i * (ph + 92) + ph + 4
        text(cd, (56, y), lab, 42, col)
        text(cd, (102, y + 8), sub, 28, WHITE)
        text(cd, (CW - 52, y - 2), f"뒤꿈치 {mm:.1f} mm", 26, col, True, "ra")
        text(cd, (CW - 52, y + 32), f"지지면 {span[1] - span[0]:.0f} mm", 24, DIM, False, "ra")

    # 인사이트 박스
    by = 1470
    rrect(cd, [48, by, CW - 48, by + 214], 18, fill=(19, 21, 26), outline=(40, 44, 52), width=2)
    sa = A["com"]["support"]["ap_mm"][1] - A["com"]["support"]["ap_mm"][0]
    sb = B["com"]["support"]["ap_mm"][1] - B["com"]["support"]["ap_mm"][0]
    text(cd, (72, by + 18), "뒤꿈치가 뜨면 지지면이 좁아진다", 28, WHITE)
    text(cd, (72, by + 62), f"지지면 {sb:.0f} mm → {sa:.0f} mm   ·   균형 여유 "
                            f"{B['com']['margin_mm']:+.0f} mm → {A['com']['margin_mm']:+.0f} mm", 25, DIM)
    text(cd, (72, by + 106), "같은 깊이라도 버틸 수 있는 면적이 줄고, 무릎이 발끝을 넘어간다", 23, DIM2, False)
    text(cd, (72, by + 152), f"팔을 빼도 두 자세 모두 지지면 안 — 무팔 CoM 여유 B {QC7['01B']['qc']['arm_free_margin_mm']:+.0f} mm · "
                             f"A {QC7['01A']['qc']['arm_free_margin_mm']:+.0f} mm(경계)", 23, DIM2, False)

    text(cd, (56, 1690), "정답은 B — 뒤꿈치까지 바닥에 붙는 쪽", 33, WHITE)
    text(cd, (56, CH - 96), "FORMCHECK · 3D 해부 마네킹 · 공용 밸런스 IK rev.7", 21, DIM2, False)
    text(cd, (56, CH - 62), "같은 카메라 · 같은 조명 · 같은 각도 — 발바닥 접지만 다르다", 21, DIM2, False)
    return card


# ---------------------------------------------------------------- 분절 기여 패널
SEG_ROWS = [("머리·목", ["head"]), ("흉곽", ["thorax"]), ("골반", ["pelvis"]),
            ("상완", ["upperarm_Left", "upperarm_Right"]), ("전완", ["forearm_Left", "forearm_Right"]),
            ("손", ["hand_Left", "hand_Right"]), ("허벅지", ["thigh_Left", "thigh_Right"]),
            ("종아리", ["shank_Left", "shank_Right"]), ("발", ["foot_Left", "foot_Right"])]


def segment_panel(canvas, d, x, y, w, h, com, fs=19):
    """분절별 'CoM을 앞/뒤로 당기는 기여'(질량% × CoM 대비 거리 mm) 막대."""
    text(d, (x, y), "CoM 분절 기여", 21, DIM2)
    text(d, (x, y + 28), "질량% × (분절 CoM − 전신 CoM) [mm]   합 = 0", 16, (100, 108, 122), False)
    seg = com["segments"]
    mp = com["mass_pct"]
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
    x_lab = x
    x_pct = x + 98
    x_zero = x + 152 + (w - 152 - 74) / 2.0
    bw = (w - 152 - 74) / 2.0
    yy = y + 58
    for ko, mass, v in items:
        text(d, (x_lab, yy), ko, fs, WHITE, False)
        text(d, (x_pct, yy + 1), f"{mass:.0f}%", 15, (120, 128, 142), False, "ra")
        L = max(2.0, abs(v) / scale * bw)
        col = (86, 208, 226) if v > 0 else (188, 126, 112)
        if v > 0:
            d.rectangle([x_zero, yy + 4, x_zero + L, yy + 15], fill=col)
        else:
            d.rectangle([x_zero - L, yy + 4, x_zero, yy + 15], fill=col)
        text(d, (x + w - 2, yy), f"{v:+.0f}", 16, col, False, "ra")
        yy += 33
    d.line([x_zero, y + 54, x_zero, yy + 2], fill=(56, 60, 70), width=2)
    text(d, (x, yy + 8), "＋ 앞으로 당김    − 뒤로 당김", 15, (100, 108, 122), False)


# ---------------------------------------------------------------- 시트
def solver_panel(d, x, y, w, v):
    """⑦a 공용 밸런스 IK 솔버가 낸 각도와 진단."""
    q = QC7[v]
    ang = q["angles"]
    sol = q["solver"]
    text(d, (x, y), "공용 밸런스 IK — shared/balance.py", 21, DIM2)
    text(d, (x, y + 26), f"cost {sol['cost']:.3f} · {sol['iterations']}회 평가 · DF 가용 {sol['df_available_deg']:.1f}° · "
                         f"활성 {', '.join(sol['active_constraints'][:2])}", 15, (100, 108, 122), False)
    yy = y + 50
    for lab, key in (("고관절(넙다리) hip", "hip"), ("정강이 앞기울기 shin", "shin"),
                     ("몸통 torso", "torso"), ("어깨 굴곡 arm_flex", "arm_flex"),
                     ("팔꿈치 elbow", "elbow")):
        text(d, (x, yy), lab, 17, DIM, False)
        text(d, (x + w - 60, yy), f"{float(ang.get(key, 0)):.1f}°", 19, WHITE, True, "ra")
        yy += 23
    return yy + 6


def gate_panel(d, x, y, w, v, row_h=23):
    """⑦b 렌더 전 QC 게이트 — 물리·해부·측정·자연자세(25항목) 중 핵심 9항목."""
    q = QC7[v]
    gm = gate_map(v)
    verdict = q["verdict"]
    vc = GREEN if verdict == "PASS" else (ORANGE if verdict == "WARN" else RED)
    text(d, (x, y), "렌더 전 QC 게이트 — shared/qc.py", 21, DIM2)
    bw = 96
    rrect(d, [x + w - bw, y - 6, x + w, y + 24], 8,
          fill=(18, 46, 30) if verdict == "PASS" else ((52, 40, 18) if verdict == "WARN" else (52, 20, 20)),
          outline=(30, 90, 54) if verdict == "PASS" else ((120, 90, 30) if verdict == "WARN" else (110, 44, 40)))
    text(d, (x + w - bw / 2, y - 2), verdict, 19, vc, True, "ma")
    text(d, (x, y + 24), f"{len(q['checks'])}항목 · 실패 {len(q['fails'])} · 경고 {len(q['warnings'])}", 15,
         (100, 108, 122), False)
    yy = y + 46
    short = {"의자 앉기 복합 가드(골반높이+엉덩이)": "의자 앉기 복합 가드"}
    for name in GATE_ROWS:
        c = gm.get(name)
        if not c:
            continue
        lv = c["level"]
        col = GREEN if lv == "PASS" else (ORANGE if lv == "WARN" else RED)
        text(d, (x, yy), "✓" if lv == "PASS" else ("!" if lv == "WARN" else "✗"), 16, col)
        text(d, (x + 20, yy), short.get(name, name), 16, WHITE if lv == "PASS" else (216, 190, 140), False)
        val = c["value"]
        if name.startswith("의자 앉기") and isinstance(val, str) and "flat" in val:
            vs = val.replace("flat ", "").replace("back ", "").replace("mm", "").strip()   # "-21 / 114"
        else:
            vs = f"{val:.1f}" if isinstance(val, float) else str(val)
        text(d, (x + w - 4, yy), vs, 16, col, False, "ra")
        yy += row_h
    return yy


def make_sheet():
    canvas, d = canvas_bg()
    text(d, (70, 54), "01 / 14 · SQUAT", 36, DIM)
    text(d, (70, 98), "뒤꿈치 들림  vs  평발 접지", 58, WHITE)
    text(d, (70, 170), "rev.7 — 각도를 손으로 고치지 않는다. 의도(깊이 45mm · 뒤꿈치 환경 · 발목 ROM 34°)만 주면 "
                       "공용 밸런스 IK가 CoM·자연자세 제약으로 각도를 풀고, 렌더 전 QC 게이트가 판정한다.", 25, DIM, False)
    d.line([70, 216, W - 70, 216], fill=(38, 41, 48), width=2)

    card = make_card()
    canvas.paste(card.convert("RGB").resize((1010, 1795), Image.LANCZOS), (70, 250))
    text(d, (70, 250 + 1795 + 16), "완성 카드 미리보기 (1080×1920)", 24, DIM2, False)

    RX = 1150
    ROW_H = 1008
    rows = [("A", "HEELS LIFT", "뒤꿈치 들림 — 지지면이 앞발볼로 좁아진다", RED, 250),
            ("B", "FLAT FOOT", "평발 접지 — 뒤꿈치부터 발바닥 전체가 지지면", GREEN, 250 + ROW_H)]

    for v, en, kn, col, y0 in rows:
        rec = MAN[(f"01{v}", "side")]
        com = rec["com"]
        ms_ = rec["meas"]
        q = QC7[f"01{v}"]
        qm = q["qc"]
        span = com["support"]["ap_mm"][1] - com["support"]["ap_mm"][0]
        rrect(d, [RX - 20, y0 - 48, W - 70, y0 + ROW_H - 44], 22, fill=PANEL)
        text(d, (RX + 10, y0 - 34), v, 46, col)
        text(d, (RX + 62, y0 - 26), en, 31, WHITE)
        text(d, (RX + 68, y0 + 16), kn, 24, DIM, False)
        # QC 게이트 판정 배지(렌더 전 판정)
        ok = q["verdict"] == "PASS"
        bw = 150
        rrect(d, [W - 90 - bw, y0 - 40, W - 90, y0 + 18], 12,
              fill=(18, 46, 30) if ok else (52, 20, 20), outline=(30, 90, 54) if ok else (110, 44, 40))
        text(d, (W - 90 - bw / 2, y0 - 32), f"QC {q['verdict']}", 25, GREEN if ok else RED, True, "ma")

        py = y0 + 60
        # ① 손·팔
        hp, _, _ = figure(load(f"{S}/f_01{v}_hand.png"), 430, 470, pad=0.03, crop=False)
        canvas.paste(hp.convert("RGB"), (RX + 4, py + 34))
        text(d, (RX + 8, py + 512), f"① 손·팔 — relaxed_open (어깨 {ms_['Left']['shoulder_flexion']:.0f}° · "
                                    f"팔꿈치 {ms_['Left']['elbow_flexion']:.0f}°)", 21, DIM, False)

        # ② 발목·발바닥
        fp, mf, _ = figure(load(f"{S}/f_01{v}_foot.png"), 560, 600, pad=0.075)
        annotate_foot(fp, mf, MAN[(f"01{v}", "foot")], fs=26)
        canvas.paste(fp.convert("RGB"), (RX + 452, py + 4))
        text(d, (RX + 458, py + 612), "② 발목·발바닥 접지 — FLOOR 0", 21, DIM, False)

        # ③ 전신 측면 + CoM 작도
        sp, ms2, _ = figure(load(f"{S}/f_01{v}_side.png"), 680, 850, pad=0.035)
        annotate_side(sp, ms2, rec, com_fs=21, chip_fs=22)
        canvas.paste(sp.convert("RGB"), (RX + 1030, py - 10))
        text(d, (RX + 1036, py + 846), "③ 전신 측면 — CoM 수직투영 · 지지면", 21, DIM, False)

        # ④ 전신 정면
        fr, _, _ = figure(load(f"{S}/f_01{v}_front.png"), 350, 800, pad=0.02)
        canvas.paste(fr.convert("RGB"), (RX + 1740, py + 4))
        text(d, (RX + 1746, py + 812), "④ 정면 — 무릎·발 정렬", 21, DIM, False)

        # ⑤ 실측(mesh) + 자세 지표
        mx, my = RX + 2130, py + 4
        text(d, (mx, my), "실측", 26, DIM2)
        my += 44
        rows_meas = [
            ("뒤꿈치 띄움", f"{rec['heel_mm']:.1f} mm", ORANGE if rec["heel_mm"] > 8 else GREEN),
            ("앞꿈치(볼) 띄움", f"{rec['ball_mm']:.1f} mm", WHITE),
            ("무릎 굴곡", f"{ms_['Left']['knee_flexion']:.0f}°", WHITE),
            ("정강이 앞기울기", f"{ms_['Left']['shin_incline']:.0f}°", WHITE),
            ("상체(어깨선) 기울기", f"{ms_['torso_incline']:.0f}°", WHITE),
            ("고관절 굴곡", f"{ms_['Left']['hip_flexion']:.0f}°", WHITE),
            ("어깨 굴곡", f"{ms_['Left']['shoulder_flexion']:.0f}°", WHITE),
            ("손 간격 / 어깨 폭", f"{ms_['Left']['hand_spacing_mm']:.0f} / {ms_['shoulder_gap_mm']:.0f} mm", WHITE),
        ]
        for lab, val, c in rows_meas:
            text(d, (mx, my), lab, 20, DIM, False)
            text(d, (mx + 418, my), val, 25, c, True, "ra")
            my += 40
        my += 4
        d.line([mx, my, mx + 418, my], fill=(44, 48, 56), width=2)
        my += 12
        rows_post = [
            ("골반 높이 − 무릎 높이", f"{qm['hip_minus_knee_mm']:+.0f} mm", GREEN),
            ("골반 뒤쪽 (hip_back)", f"{qm['hip_back_mm']:.0f} mm", WHITE),
            ("CoM 오프셋 (발 중심)", f"{qm['offset_mm']:+.1f} mm", GREEN if abs(qm["offset_mm"]) <= 30 else RED),
            ("지지면 폭 / 경계 여유", f"{span:.0f} / {qm['margin_mm']:+.0f} mm", WHITE),
            ("무팔 CoM 여유", f"{qm['arm_free_margin_mm']:+.0f} mm", GREEN),
            ("동작유형 support_mode", com["mode"], CYAN),
        ]
        for lab, val, c in rows_post:
            text(d, (mx, my), lab, 20, DIM, False)
            text(d, (mx + 418, my), val, 23, c, True, "ra")
            my += 38

        # ⑥ CoM 분절 기여
        segment_panel(canvas, d, RX + 2620, py + 4, 470, 460, com)

        # ⑦a 솔버 · ⑦b QC 게이트
        y7 = solver_panel(d, RX + 2620, py + 474, 470, f"01{v}")
        gate_panel(d, RX + 2620, y7 + 16, 470, f"01{v}")

    # ---------------- 하단: 기준표 + v7 규약
    band_y = 2320
    rrect(d, [70, band_y, W - 70, band_y + 200], 18, fill=(15, 17, 21))
    text(d, (100, band_y + 20), "공용 파이프라인 (work/avsb/shared/) — extract_skeleton → skeleton · closure · env_model · balance · qc",
         25, WHITE)
    text(d, (100, band_y + 60),
         "① 의도 스펙(pose_spec/v2) → env_model 이 ROM·깊이·지지모드로 번역 ② closure 가 접지+깊이를 2-link 폐해로 닫고 "
         "③ balance 가 CoM·자연자세 prior 로 남은 자유도(몸통·팔)를 푼다 ④ qc 가 렌더 전 25항목 판정", 22, DIM, False)
    text(d, (100, band_y + 98),
         "투명 의자 가드: '골반이 무릎 아래'라는 깊이 요구를 받고도 골반이 무릎 높이에 머물며 엉덩이만 뒤로 빠지면(hip_back>145mm) "
         "FAIL · 팔을 뻗어 CoM 을 끌어오는 꼼수는 어깨굴곡 밴드와 '무팔 CoM' 으로 잡는다", 22, DIM, False)
    text(d, (100, band_y + 136),
         "01 v7: 골반이 무릎보다 48mm(B)/21mm(A) 낮고, hip_back 148/114mm, 무릎 130/133° — v6(골반 +13mm · hip_back 158mm · 어깨 80°)와 "
         "같은 지지면 위에서도 실루엣이 다르다.   렌더: Blender Cycles 오쏘 · A/B 동일 카메라", 22, DIM2, False)

    text(d, (W - 70, 62), "@formcheck.ink · A vs B 해부 마네킹", 27, DIM, False, "ra")
    text(d, (W - 70, 104), "2026-12-01 · rev.7 (공용 밸런스 IK · 의도 스펙 → 각도 · 렌더 전 QC 게이트)", 27, DIM2, False, "ra")
    canvas.save(os.path.join(_OUT, "formcheck_01_squat_heels_v7.png"))
    card.convert("RGB").save(os.path.join(_OUT, "formcheck_01_squat_heels_v7_card.png"))
    print("saved v7")


if __name__ == "__main__":
    make_sheet()
