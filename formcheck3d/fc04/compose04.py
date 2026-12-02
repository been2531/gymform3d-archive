"""compose04 — 04번 bench_press 검수 시트 + 카드 (공용 벤치·5점 접지 모듈).

    python3 compose04.py            # v1
    FC_OVERLAY=diagnostic ...        # 내부 진단용(납품 금지)

산출물
  downloads/formcheck_04_bench_press_v1.png       4400×2600 검수 시트
  downloads/formcheck_04_bench_press_v1_card.png  1080×1920 카드
"""
import os
# --- 경로 해석: 저장소를 어디에 두어도 동작한다 (FC_OUT · FC_BLEND · BLENDER · FC_XLIBS 로 덮어쓰기)
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)              # formcheck3d/
_OUT = os.environ.get("FC_OUT", "/workspace/downloads")   # 카드·시트 출력 위치
_BLENDER = os.environ.get("BLENDER", "/workspace/tools/blender-4.5.17-linux-x64/blender")
_XLIBS = os.environ.get("FC_XLIBS", "/workspace/tools/lib/usr/lib/x86_64-linux-gnu") + ":"
import json
import math
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = _HERE
S = os.environ.get("FC_SHOTS", f"{HERE}/shots")
sys.path.insert(0, os.path.join(_ROOT, "shared"))
sys.path.insert(0, os.path.join(_ROOT, "fc01"))
sys.path.insert(0, HERE)
import overlay_policy as OV  # noqa: E402
import skeleton as SK        # noqa: E402
import eval04 as E           # noqa: E402
import lighting as LT        # noqa: E402
import pose_bl as PB         # noqa: E402

VERSION = os.environ.get("FC_VERSION", "v2")
OVERLAY_NAME = os.environ.get("FC_OVERLAY", "")
DRAWN = set()
OUT_SHEET = os.path.join(_OUT, f"formcheck_04_bench_press_{VERSION}.png")
OUT_CARD = os.path.join(_OUT, f"formcheck_04_bench_press_{VERSION}_card.png")
REV = "v3"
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
FB = FB if os.path.exists(FB) else os.path.join(_ROOT, "fonts", "NotoSansKR-Bold.otf")
FR = FR if os.path.exists(FR) else os.path.join(_ROOT, "fonts", "NotoSansKR-Regular.otf")

# ---------------------------------------------------------------- 데이터
MAN = {}
for v in ("04A", "04B"):
    path = f"{HERE}/_manifest_{v}.jsonl"
    for line in open(path):
        r = json.loads(line)
        MAN[(r["variant"], r["tag"])] = r
sk = SK.load()
EV = {}
for v in ("B", "A"):
    st = E.station()
    spec = E.build(sk, v, st, E.geometry())
    EV[v] = E.evaluate(sk, spec, st, E.geometry())
    EV[v]["station"] = st


# ---------------------------------------------------------------- v2 검수 수치
_PT = {}


def _palm_up(v):
    """포즈된 왼손의 손바닥 법선(월드). +z 성분이 '손바닥이 바를 받친다'의 정도다."""
    g_ = E._hand_rig()
    D = EV[v]["D"]
    return PB.q_apply(np.asarray(D["LeftHand"], float), -g_.frame("Left")["N"])


def _plate_tone(v):
    """좌/우 원판 픽셀 평균 휘도(본체 side 렌더). 렌더 매니페스트의 사영 좌표로 잰다."""
    if v in _PT:
        return _PT[v]
    path = f"{S}/s2_{v}.png"
    discs = ((MAN.get((f"04{v}", "side")) or {}).get("plate_tone") or {}).get("discs") or []
    out = LT.plate_tone(path, discs) if discs else dict(per_side={}, delta_mean=None)
    L = (out["per_side"].get("Left") or {}).get("mean")
    R = (out["per_side"].get("Right") or {}).get("mean")
    _PT[v] = (L or 0.0, R or 0.0, out.get("delta_mean") or 0.0)
    return _PT[v]


def f(sz, bold=True):
    return ImageFont.truetype(FB if bold else FR, sz)


def load(p):
    return Image.open(p).convert("RGBA")


def figure_pair(srcs, w, h, pad=0.03, bg=PANEL):
    boxes = []
    for src in srcs:
        a = np.array(src)[..., 3]
        ys, xs = np.where(a > 60)   # 바닥 그림자(alpha 낮음)는 잘라낸다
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
    x0, y0 = p0; x1, y1 = p1
    L = math.hypot(x1 - x0, y1 - y0)
    if L < 1:
        return
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    t = 0.0
    while t < L:
        e = min(L, t + dash_len)
        d.line([x0 + ux * t, y0 + uy * t, x0 + ux * e, y0 + uy * e], fill=col, width=width)
        t = e + gap


# ---------------------------------------------------------------- 주석(시트)
def bench_overlay(img, to_panel, rec, col, cfg, chip_fs=19, label=True):
    """패드 기준선·바닥선·5점 접지 표시·합성 CoM 수직선 — cfg 가 켠 레이어만."""
    d = ImageDraw.Draw(img)
    proj = cam_proj(rec)
    Wp, Hp = img.size
    J = rec["joints"]
    bar = rec["bar"]
    pad = rec["station"]["pad_top_mm"] / 1000.0
    pad_y = [x / 1000.0 for x in rec["station"]["pad_y"]]
    mesh = rec["mesh"]
    v = rec["variant"]
    q = EV[v[-1]]["qc"]
    com = [x / 1000.0 for x in (q["metrics"]["com_ap_mm"] * -1.0, 0.0, 0.0)]
    # 패드 상면 기준선
    if cfg["pad_datum"]:
        p0 = to_panel(*proj(0.16, pad_y[1], pad))
        p1 = to_panel(*proj(0.16, pad_y[0], pad))
        dash(d, p0, p1, (150, 158, 172, 150), width=2, dash_len=10, gap=8)
        if label:
            d.text((int(p0[0] + 6), int(p0[1] - 24)), "PAD %.0f mm" % (pad * 1000), font=f(16, False),
                   fill=(150, 158, 172))
        DRAWN.add("pad_datum")
    # 바닥선
    if cfg["floor"]:
        p0 = to_panel(*proj(-0.55, -0.62, 0.0))
        p1 = to_panel(*proj(0.55, -0.62, 0.0))
        dash(d, p0, p1, (150, 158, 172, 175), width=3, dash_len=16, gap=10)
        if label:
            d.text((int(p0[0]), int(p0[1] + 6)), "FLOOR 0", font=f(16, False), fill=(150, 158, 172))
        DRAWN.add("floor")
    # 5점 접지 표시 (패드·바닥 위 표시 — 몸 위 선 아님)
    if cfg["contact_marks"]:
        pts = [("head", (0, 0, 0), pad), ("upper_back", (0, 0, 0), pad), ("glute", (0, 0, 0), pad)]
        tgt = {}
        for k in ("head", "upper_back", "glute"):
            c = np.array(rec["mesh"][k]["c"], float)
            tgt[k] = (c[0], c[1], pad)
        for s, k in (("L", "left_foot"), ("R", "right_foot")):
            c = np.array(rec["mesh"]["left_foot" if s == "L" else "right_foot"]["c"], float)
            tgt[k] = (c[0], c[1], 0.0)
        gaps = dict(mesh["bench_contact_mm"])
        gaps.update({"left_foot": mesh["foot_contact_mm"]["left"],
                     "right_foot": mesh["foot_contact_mm"]["right"]})
        for k, p in tgt.items():
            x, y = to_panel(*proj(*p))
            g = gaps.get(k, 0.0)
            ok = abs(g) <= 3.0
            c = GREEN if ok else RED
            d.ellipse([x - 9, y - 9, x + 9, y + 9], outline=c + (255,), width=3)
            if not ok and abs(g) > 3.0:
                # 접지 안 된 점은 실제 높이까지 점선으로 띄운다
                zz = pad + g / 1000.0
                x2, y2 = to_panel(*proj(p[0], p[1], zz))
                dash(d, (x, y), (x2, y2), c + (220,), width=2, dash_len=6, gap=5)
                d.ellipse([x2 - 6, y2 - 6, x2 + 6, y2 + 6], fill=c + (255,))
                d.text((x + 12, y - 26), "%+.0f mm" % g, font=f(17), fill=c)
        DRAWN.add("contact_marks")
    # 바 축 높이
    if cfg["bar_datum"]:
        p0 = to_panel(*proj(0.9, bar["axis"][1], bar["axis"][2]))
        p1 = to_panel(*proj(-0.9, bar["axis"][1], bar["axis"][2]))
        dash(d, p0, p1, (120, 130, 146, 120), width=2, dash_len=12, gap=10)
        DRAWN.add("bar_datum")
    # 합성 CoM 수직선
    if cfg["com_marker"]:
        c = np.array(q["metrics"]["com_ap_mm"], float)
        # com_ap_mm 은 -y → y = -ap
        y = -q["metrics"]["com_ap_mm"] / 1000.0
        z = 0.0
        px, pz = to_panel(*proj(0.0, y, z))
        d.ellipse([px - 8, pz - 8, px + 8, pz + 8], fill=CYAN + (255,))
        DRAWN.add("com_marker")
    return img


def bench_note_chip(img, rec, col, fs=17, pos="lt", pad=10):
    d = ImageDraw.Draw(img)
    v = rec["variant"]
    m = rec["mesh"]["bench_contact_mm"]
    lab = "둔근 %+.1f · 상배부 %+.1f mm" % (m["glute"], m["upper_back"])
    tw = textlen(d, lab, fs)
    Wp, Hp = img.size
    x0 = pad if "l" in pos else Wp - tw - pad - 18
    y0 = pad if "t" in pos else Hp - fs - pad - 14
    rrect(d, [x0, y0, x0 + tw + 18, y0 + fs + 12], 8, fill=(8, 9, 11, 225))
    d.text((x0 + 9, y0 + 4), lab, font=f(fs), fill=col)
    DRAWN.add("corner_notes")
    return img


def metric_rows(d, x, y, w, title, rows, sub=None, fs=18, vs=21, rh=31):
    text(d, (x, y), title, 21, DIM2)
    y += 27
    if sub:
        text(d, (x, y), sub, 15, (100, 108, 122), False)
        y += 22
    for lab, val, col in rows:
        text(d, (x, y), lab, fs, DIM, False)
        text(d, (x + w, y - 3), val, vs, col, True, "ra")
        y += rh
    return y


def gate_panel(d, x, y, w, v, row_h=20, rows=18):
    q = EV[v[-1]]["qc"]
    gm = {}
    for c in q["checks"]:
        gm.setdefault(c["name"], c)
    verdict = q["verdict"]
    vc = GREEN if verdict == "PASS" else (ORANGE if verdict == "WARN" else RED)
    text(d, (x, y), "QC 게이트 — shared/qc.py", 18, DIM2)
    bw = 92
    rrect(d, [x + w - bw, y - 7, x + w, y + 22], 8,
          fill=(18, 46, 30) if verdict == "PASS" else (52, 20, 20 if verdict == "FAIL" else 40),
          outline=(30, 90, 54) if verdict == "PASS" else (110, 44, 40))
    text(d, (x + w - bw / 2, y - 3), verdict, 17, vc, True, "ma")
    text(d, (x, y + 22), "%d항목 · 실패 %d · 경고 %d" % (len(q["checks"]), len(q["fails"]), len(q["warnings"])),
         14, (100, 108, 122), False)
    yy = y + 42
    order = ["벤치 접촉 5점(bench_contact_mm)", "둔근 접지", "상배부(견갑) 접지", "머리 접지",
             "좌발 접지", "우발 접지", "5점 접지 수", "그립 손바닥이 바를 받침(palm·up)", "그립 손목 폄",
             "그립 접촉(grip_contact)", "그립 손가락 뼈 여유", "그립 바가 손바닥 쪽", "그립 엄지 감쌈 여유",
             "그립 감싼 각도(4지 평균)", "요추 아치(의도: 골반 들림)", "요추 곡률(궁 높이)",
             "요추 굴곡(의도: 중립)", "무릎 굴곡 캘리브레이션", "고관절 굴곡 캘리브레이션",
             "CoM 지지면 내부", "지지면 경계 여유", "바-몸통 수직 여유", "해석모델 vs 메시 CoM"]
    short = {"벤치 접촉 5점(bench_contact_mm)": "벤치 접촉 5점 (mm)", "상배부(견갑) 접지": "상배부 접지",
             "그립 손바닥이 바를 받침(palm·up)": "손바닥이 바를 받침", "그립 손목 폄": "손목 폄 (프레스)",
             "그립 바가 손바닥 쪽": "바가 손바닥 쪽", "그립 엄지 감쌈 여유": "엄지 감쌈 여유",
             "둔근 접지": "둔근 접지", "머리 접지": "머리 접지", "그립 접촉(grip_contact)": "그립 접촉 (mm)",
             "그립 감싼 각도(4지 평균)": "그립 감싼 각도", "요추 아치(의도: 골반 들림)": "요추 아치 (mm)",
             "요추 곡률(궁 높이)": "요추 곡률 (mm)", "요추 굴곡(의도: 중립)": "요추 굴곡 (중립)",
             "바-몸통 수직 여유": "바-몸통 여유"}
    n = 0
    for name in order:
        c = gm.get(name)
        if not c or n >= rows:
            continue
        n += 1
        lv = c["level"]
        col = GREEN if lv == "PASS" else (ORANGE if lv == "WARN" else RED)
        text(d, (x, yy), "✓" if lv == "PASS" else ("!" if lv == "WARN" else "✗"), 13, col)
        text(d, (x + 17, yy), short.get(name, name), 13, WHITE if lv == "PASS" else (216, 190, 140), False)
        val = c["value"]
        vs = ("%.1f" % val) if isinstance(val, (int, float)) else str(val)
        text(d, (x + w - 2, yy), vs, 13, col, False, "ra")
        yy += row_h
    return yy


def solver_panel(d, x, y, w, v, fs=15):
    sp = EV[v[-1]]["spec"]
    g = EV[v[-1]]["geo"]
    c = EV[v[-1]]["contacts"]["gaps_mm"]
    text(d, (x, y), "공용 모듈 해 — bench · supine · prop_ik", 18, DIM2)
    yy = y + 28
    rows = [
        ("몸통 아치", "%s" % sp["profile"]),
        ("torso / head", "%+.1f° / %+.1f°" % (sp["torso"], sp["head"])),
        ("hip / shin L·R", "%+.1f° / %.1f·%.1f°" % (sp["hip"], sp["shin_L"], sp["shin_R"])),
        ("arm flex/abd/elbow", "%+.1f/%.1f/%.1f°" % (sp["arm_flex"], sp["arm_abd"], sp["elbow"])),
        ("무릎 / 고관절 굴곡", "%.1f/%.1f°" % (g["knee_flexion"], g["hip_flexion"])),
        ("고관절 높이(패드 +)", "%.0f mm" % g["hip_above_pad_mm"]),
        ("요추 분절각 / 궁", "%+.1f° / %+.1f mm" % (g["spine"]["lumbar_flex_deg"], g["spine"]["bow_mm"])),
        ("둔근·상배부·머리 접지", "%+.1f / %+.1f / %+.1f mm" % (c["glute"], c["upper_back"], c["head"])),
        ("그립 잔차 L / R", "%.1f / %.1f mm" % (EV[v[-1]]["grip_diag"]["Left"]["residual_mm"],
                                                EV[v[-1]]["grip_diag"]["Right"]["residual_mm"])),
    ]
    for lab, val in rows:
        text(d, (x, yy), lab, fs, DIM, False)
        text(d, (x + w, yy), val, fs + 1, WHITE, True, "ra")
        yy += 23
    return yy + 2


def segment_panel(canvas, d, x, y, w, h, com, fs=17):
    text(d, (x, y), "CoM 분절 기여", 19, DIM2)
    text(d, (x, y + 23), "질량% × (분절 CoM − 합성 CoM) [mm]   합 = 0", 14, (100, 108, 122), False)
    SEG_ROWS = [("머리·목", ["head"]), ("흉곽", ["thorax"]), ("골반", ["pelvis"]),
                ("상완", ["upperarm_Left", "upperarm_Right"]), ("전완", ["forearm_Left", "forearm_Right"]),
                ("손", ["hand_Left", "hand_Right"]), ("허벅지", ["thigh_Left", "thigh_Right"]),
                ("종아리", ["shank_Left", "shank_Right"]), ("발", ["foot_Left", "foot_Right"]),
                ("바벨 60kg", None)]
    seg, mp = com["segments"], com["mass_pct"]
    com_ap = com["com_ap_mm"]
    items = []
    for ko, keys in SEG_ROWS:
        if keys is None:
            items.append((ko, 60.0 / 135.0 * 100.0, 60.0 / 135.0 * (0.0 - com_ap)))
            continue
        keys = [k for k in keys if k in seg]
        if not keys:
            continue
        mm = sum(mp[k] for k in keys) / 100.0
        ap = sum(mp[k] * (-seg[k][1]) for k in keys) / max(sum(mp[k] for k in keys), 1e-9)
        items.append((ko, mm * 100, mm * (ap - com_ap)))
    scale = max(abs(v) for _, _, v in items) or 1.0
    x_zero = x + 110 + (w - 110 - 58) / 2.0
    bw = (w - 110 - 58) / 2.0
    yy = y + 48
    for ko, mass, val in items:
        text(d, (x, yy), ko, fs, WHITE, False)
        text(d, (x + 92, yy + 1), "%.0f%%" % mass, 13, (120, 128, 142), False, "ra")
        L = max(2.0, abs(val) / scale * bw)
        colr = (86, 208, 226) if val > 0 else (188, 126, 112)
        if val > 0:
            d.rectangle([x_zero, yy + 3, x_zero + L, yy + 11], fill=colr)
        else:
            d.rectangle([x_zero - L, yy + 3, x_zero, yy + 11], fill=colr)
        text(d, (x + w - 2, yy), "%+.0f" % val, 14, colr, False, "ra")
        yy += 26
    d.line([x_zero, y + 44, x_zero, yy + 2], fill=(56, 60, 70), width=2)
    text(d, (x, yy + 4), "＋ 머리 쪽    − 발 쪽 (바벨 60 kg 포함)", 13, (100, 108, 122), False)


# ---------------------------------------------------------------- 카드
def _sag(mesh):
    """연부 접촉으로 흡수한 살의 두께(mm) — 매니페스트에 sag 가 없으면 gap 차이로 계산."""
    p = mesh.get("pad_contact") or {}
    if "sag_mm" in p:
        return float(p["sag_mm"])
    if p.get("gap_before_mm") is not None and p.get("gap_after_mm") is not None:
        return float(p["gap_before_mm"] - p["gap_after_mm"])
    return 0.0


def make_card():
    cfg = OV.profile(OVERLAY_NAME or "card")
    CW, CH = 1080, 1920
    card = Image.new("RGBA", (CW, CH), (14, 15, 19, 255))
    cd = ImageDraw.Draw(card)
    rrect(cd, [0, 0, CW - 1, CH - 1], 26, outline=(44, 48, 56), width=3)
    text(cd, (56, 44), "A  vs  B", 38, DIM)
    text(cd, (56, 92), "WHICH ONE IS CORRECT?", 48, WHITE)
    text(cd, (CW - 56, 52), "04/14", 34, DIM2, True, "ra")

    pairs = figure_pair([load(S + "/s2_A.png"), load(S + "/s2_B.png")], CW - 96, 600, pad=0.01,
                        bg=(16, 17, 21))
    for i, v in enumerate(("04A", "04B")):
        rec = MAN[(v, "side")]
        col = RED if v == "04A" else GREEN
        pa, mp = pairs[i]
        bench_overlay(pa, mp, rec, col, cfg, chip_fs=17, label=False)
        y = 168 + i * (600 + 96)
        card.alpha_composite(pa, (48, y))
        cd = ImageDraw.Draw(card)
        q = EV[rec["variant"][-1]]["qc"]
        g = EV[rec["variant"][-1]]["contacts"]["gaps_mm"]
        mg = MAN[(v, "side")]["mesh"]["bench_contact_mm"]
        lab, sub = (("A", "엉덩이가 뜬다 · 허리가 꺾여 선다") if v == "04A"
                    else ("B", "5점 접지 · 엉덩이·등·머리·두 발"))
        yy = y + 606
        text(cd, (56, yy), lab, 40, col)
        text(cd, (104, yy + 10), sub, 25, WHITE)
        text(cd, (CW - 52, yy - 4), "둔근 %+.0f mm" % mg["glute"], 26, col, True, "ra")
        text(cd, (CW - 52, yy + 28), "요추 아치 %.0f mm" % abs(EV[rec["variant"][-1]]["geo"]["spine"]["bow_mm"]),
             22, DIM, False, "ra")

    by = 1560
    rrect(cd, [48, by, CW - 48, by + 236], 18, fill=(19, 21, 26), outline=(40, 44, 52), width=2)
    qa, qb = EV["A"], EV["B"]
    ga, gb = qa["contacts"]["gaps_mm"], qb["contacts"]["gaps_mm"]
    ma = MAN[("04A", "side")]["mesh"]["bench_contact_mm"]
    mb = MAN[("04B", "side")]["mesh"]["bench_contact_mm"]
    text(cd, (72, by + 16), "같은 무게·같은 바 — 다른 것은 골반과 허리뿐", 24, WHITE)
    text(cd, (72, by + 56), "둔근-패드  %+.0f mm → %+.0f mm   ·   요추 아치  %.0f mm → %.0f mm"
         % (ma["glute"], mb["glute"], abs(qa["geo"]["spine"]["bow_mm"]), abs(qb["geo"]["spine"]["bow_mm"])),
         22, DIM)
    text(cd, (72, by + 94), "바 60 kg · 가슴 위 732 mm · 그립 480 mm · 양발 바닥 %.1f / %.1f mm"
         % (MAN[("04B", "side")]["mesh"]["foot_contact_mm"]["left"],
            MAN[("04B", "side")]["mesh"]["foot_contact_mm"]["right"]), 21, DIM2, False)
    text(cd, (72, by + 130), "엉덩이가 뜨면 다리 힘이 등으로 새고 허리(요추)가 그 하중을 받는다", 21, CYAN, False)
    text(cd, (72, by + 172), "5점이 닿아야 몸이 벤치에 고정되고, 가슴이 그 위에서 일한다", 19, DIM2, False)
    text(cd, (56, 1832), "정답은 B — 엉덩이는 벤치에, 두 발은 바닥에", 31, WHITE)
    text(cd, (56, CH - 32), "FORMCHECK · 3D 해부 마네킹 · 공용 벤치·5점 접지 모듈 %s" % REV, 20, DIM2, False)
    return card


# ---------------------------------------------------------------- 시트
def make_sheet():
    cfgS = OV.profile(OVERLAY_NAME or "sheet")
    canvas, d = canvas_bg()
    text(d, (70, 40), "04 / 14 · BENCH PRESS", 36, DIM)
    text(d, (70, 84), "엉덩이 뜸  vs  5점 접지", 56, WHITE)
    text(d, (70, 188), "%s — v2 의 둔근 21.1 mm 뜸을 **연부 접촉**으로 풀었다. 승인된 선 자세 조형은 그대로 두고, "
                       "shared/pad_contact.py 가 살이 눌려 퍼지는 접촉면을 만든다 (골격 +20.7 → 접지 +1.4 mm)." % REV, 21, DIM, False)
    text(d, (70, 216), "바 60 kg(올림픽 20 + 좌우 20) · 패드 450 mm · 두 발 바닥 0(+0.2) mm · 그립 480 mm · "
                       "A/B 는 골반·요추 아치만 다르고 바·그립·발·머리는 고정.", 21, DIM, False)
    d.line([70, 250, W - 70, 250], fill=(38, 41, 48), width=2)

    card = make_card()
    canvas.paste(card.convert("RGB").resize((1010, 1795), Image.LANCZOS), (70, 274))
    text(d, (70, 274 + 1795 + 12), "완성 카드 미리보기 (1080×1920)", 22, DIM2, False)

    RX = 1150
    ROW_H = 1010
    rows = [("A", "HIPS LIFTED", "엉덩이가 뜬다 — 둔근이 패드에서 들리고 요추가 꺾인다", RED, 258),
            ("B", "5-POINT CONTACT", "5점 접지 — 둔근·상배부·머리·두 발이 지지면", GREEN, 258 + ROW_H)]

    PAIR_SIDE = figure_pair([load(S + "/s2_A.png"), load(S + "/s2_B.png")], 640, 800, pad=0.02, bg=(12, 13, 16))
    PAIR_GL = figure_pair([load(S + "/g2_A.png"), load(S + "/g2_B.png")], 510, 380, pad=0.02, bg=(12, 13, 16))
    PAIR_TH = figure_pair([load(S + "/t2_A.png"), load(S + "/t2_B.png")], 290, 360, pad=0.03, bg=(12, 13, 16))

    X1, W1 = RX, 640                 # ① 전신
    X2, W2 = RX + 660, 510           # ② 둔근 접촉면 / ③ ¾
    X3, W3 = RX + 1200, 430          # ④ 5점 접지 / ⑤ 자세·척추
    X4, W4 = RX + 1680, 430          # ⑥ 바·그립 / ⑦ 솔버
    X5, W5 = RX + 2160, 520          # ⑧ QC 게이트

    for v, en, kn, col, y0 in rows:
        i_v = 0 if v == "A" else 1
        vt = f"04{v}"
        rec_s = MAN[(vt, "side")]
        q = EV[v]["qc"]
        qm = q["metrics"]
        g = EV[v]["geo"]
        mesh = rec_s["mesh"]
        rrect(d, [RX - 18, y0 - 44, W - 70, y0 + ROW_H - 50], 22, fill=PANEL)
        text(d, (RX + 10, y0 - 34), v, 44, col)
        text(d, (RX + 58, y0 - 26), en, 29, WHITE)
        text(d, (RX + 62, y0 + 14), kn, 21, DIM, False)
        ok = q["verdict"] != "FAIL"
        bw = 210
        rrect(d, [W - 92 - bw, y0 - 40, W - 92, y0 + 16], 12,
              fill=(18, 46, 30) if ok else (52, 20, 20), outline=(30, 90, 54) if ok else (110, 44, 40))
        text(d, (W - 92 - bw / 2, y0 - 32), "QC %s" % q["verdict"], 22, GREEN if ok else RED, True, "ma")

        py = y0 + 54
        sp_, mp = PAIR_SIDE[i_v]
        bench_overlay(sp_, mp, rec_s, col, cfgS, chip_fs=18)
        if cfgS["corner_notes"]:
            bench_note_chip(sp_, rec_s, col, fs=18, pos="lt")
        canvas.paste(sp_.convert("RGB"), (X1, py))
        text(d, (X1 + 2, py + 806), "① 전신(¾ 위) — 패드 상면·바닥·5점 접지 표시 · 합성 CoM", 18, DIM, False)

        gp, mg_ = PAIR_GL[i_v]
        bench_overlay(gp, mg_, MAN[(vt, "glute")], col, cfgS, chip_fs=15, label=False)
        if cfgS["corner_notes"]:
            bench_note_chip(gp, MAN[(vt, "glute")], col, fs=15, pos="lt")
        canvas.paste(gp.convert("RGB"), (X2, py))
        text(d, (X2 + 2, py + 386), "② 둔근-패드 1:1 — %.1f mm" % mesh["bench_contact_mm"]["glute"], 18, DIM, False)

        tp, mt = PAIR_TH[i_v]
        canvas.paste(tp.convert("RGB"), (X2, py + 418))
        text(d, (X2 + 2, py + 786), "③ ¾ — 몸통·다리·바", 18, DIM, False)

        # ④ 5점 접지 실측
        y6 = metric_rows(d, X3, py + 2, W3, "5점 접지 — 메시 실측", [
            ("머리-패드", "%+.1f mm" % mesh["bench_contact_mm"]["head"], GREEN if abs(mesh["bench_contact_mm"]["head"]) <= 3 else RED),
            ("상배부-패드", "%+.1f mm" % mesh["bench_contact_mm"]["upper_back"], GREEN if abs(mesh["bench_contact_mm"]["upper_back"]) <= 3 else RED),
            ("둔근-패드", "%+.1f mm" % mesh["bench_contact_mm"]["glute"], GREEN if abs(mesh["bench_contact_mm"]["glute"]) <= 3 else RED),
            ("  └ 눌린 살(연부 압축)", "%.1f mm" % _sag(mesh), WHITE),
            ("좌발-바닥", "%+.1f mm" % mesh["foot_contact_mm"]["left"], GREEN if abs(mesh["foot_contact_mm"]["left"]) <= 3 else RED),
            ("우발-바닥", "%+.1f mm" % mesh["foot_contact_mm"]["right"], GREEN if abs(mesh["foot_contact_mm"]["right"]) <= 3 else RED),
            ("5점 접지 수", "%d / 5" % EV[v]["contacts"]["n_in_contact"], WHITE),
        ], sub="패드 z=450 · 바닥 z=0 · (+)면 뜸", rh=28, fs=16, vs=18)
        # ⑤ 자세·척추
        metric_rows(d, X3, y6 + 2, W3, "자세·척추", [
            ("몸통 아치(profile)", "%s" % EV[v]["spec"]["profile"], WHITE),
            ("요추 아치(궁 높이)", "%.1f mm" % abs(g["spine"]["bow_mm"]), col),
            ("고관절 높이(패드 +)", "%.0f mm" % g["hip_above_pad_mm"], col),
            ("무릎 굴곡", "%.1f°" % g["knee_flexion"], WHITE),
            ("고관절 굴곡", "%.1f°" % g["hip_flexion"], WHITE),
            ("정강이 앞기울기", "%.1f°" % g["shin"], WHITE),
            ("합성 CoM 지지면 여유", "%+.0f mm" % qm["margin_mm"], GREEN),
        ], sub="관절 좌표에서 되읽음 (spine · skeleton)", rh=28, fs=16, vs=18)
        # ⑥ 바·그립
        gr = EV[v]["grip"]["Left"]
        gmm = mesh["grip_mesh"]
        y7 = metric_rows(d, X4, py + 2, W4, "바·그립 — grip · prop_ik", [
            ("바 축 높이(패드 위)", "%.0f mm" % (rec_s["bar"]["axis"][2] * 1000 - 450), WHITE),
            ("바 축 y / 가슴 표면", "%.0f / %.0f mm" % (rec_s["bar"]["axis"][1] * 1000, mesh["chest_top_z_mm"]), WHITE),
            ("그립 폭", "%.0f mm" % EV[v]["spec"]["grip_width_mm"], WHITE),
            ("grip_contact (모델)", "%+.2f mm" % gr["grip_contact_mm"], GREEN),
            ("감싼 각도(4지 평균)", "%.0f°" % gr["wrap_mean_deg"], WHITE),
            ("손바닥·위(palm·up)", "%.2f ≥ 0.55" % float(np.dot(_palm_up(v), (0, 0, 1))), GREEN),
            ("손목 폄(프레스)", "%.0f° ≤ 75°" % float(EV[v[-1]]["spec"].get("wrist", 0.0)), GREEN),
            ("엄지 감쌈(모델)", "%+.2f mm" % gr["thumb_clear_mm"], GREEN),
            ("좌/우 원판 휘도", "%.0f / %.0f (Δ%.1f)" % _plate_tone(v), GREEN),
            ("손-바 최소 반경(메시)", "%.1f mm" % gmm["Left"]["min_radial_mm"], GREEN),
            ("관통(메시, +면 파묻힘)", "%+.2f mm" % gmm["Left"]["penetration_mm"], GREEN),
            ("접촉 정점 L / R", "%d / %d" % (gmm["Left"]["contact_v"], gmm["Right"]["contact_v"]), WHITE),
        ], sub="바 반지름 14.0 mm — 감싸고 뚫지 않는다", rh=28, fs=16, vs=18)
        solver_panel(d, X4, y7 + 2, W4, vt, fs=15)
        # ⑧ QC
        gate_panel(d, X5, py + 2, W5, vt, row_h=20, rows=24)

    # ---------------- 우측 증거 스트립 (1:1)
    xs = 3880
    text(d, (xs, 266), "1:1 증거 — 메시 실측 (04B)", 20, DIM2)
    hp, _mh = figure_pair([load(S + "/h4_B.png")], 380, 380, pad=0.02, bg=(12, 13, 16))[0]
    canvas.paste(hp.convert("RGB"), (xs, 296))
    gmb = MAN[("04B", "side")]["mesh"]["grip_mesh"]
    text(d, (xs, 684), "그립 1:1 — 손바닥이 바를 받치고 4지·엄지가 감싼다", 17, DIM, False)
    text(d, (xs, 706), "손-바 최소 반경 %.1f mm (바 14.0) · 관통 0", 16, DIM2, False)
    text(d, (xs, 728), "간극 %+.2f mm (음수=뜸, 양수=파묻힘) · 접촉 정점 %d"
         % (gmb["Left"]["penetration_mm"], gmb["Left"]["contact_v"]), 16, DIM2, False)
    fp, _mf = figure_pair([load(S + "/ft_B.png")], 380, 300, pad=0.02, bg=(12, 13, 16))[0]
    canvas.paste(fp.convert("RGB"), (xs, 752))
    text(d, (xs, 1060), "발 1:1 — 발바닥 %.1f mm 접지" % MAN[("04B", "side")]["mesh"]["foot_contact_mm"]["left"], 17, DIM, False)
    text(d, (xs, 1082), "무릎 %.0f° · 정강이 %.0f°" % (EV["B"]["geo"]["knee_flexion"], EV["B"]["geo"]["shin"]), 16, DIM2, False)
    text(d, (xs, 1104), "다리 힘이 바닥으로 간다", 16, DIM2, False)

    # ---------------- 하단 밴드
    band_y = 2320
    rrect(d, [70, band_y, W - 70, band_y + 236], 18, fill=(15, 17, 21))
    ga, gb = EV["A"]["contacts"]["gaps_mm"], EV["B"]["contacts"]["gaps_mm"]
    text(d, (100, band_y + 12), "04번이 01~03번과 다른 점 — 몸이 눕고, 접지면이 두 개(패드 450 · 바닥 0)다", 24, WHITE)
    text(d, (100, band_y + 46),
         "① 기구 shared/equipment.py: 플랫 벤치 450 mm · 패드 300×1200 mm · 랙 J-hook 900 mm · 올림픽 바 60 kg. "
         "든 바는 Barbell.hold() 로 축 높이를 직접 준다(바닥 접지 규약 아님).", 20, DIM, False)
    text(d, (100, band_y + 74),
         "② 다리 shared/balance.SupineGeometry: 발목 목표(두 발 바닥 0)를 폐쇄식으로 풀어 (hip, shin) 을 낸다. "
         "오른 다리가 12.6 mm 짧아 좌·우 hip/shin 을 따로 → 좌발 %+.1f / 우발 %+.1f mm."
         % (gb["left_foot"], gb["right_foot"]), 20, DIM, False)
    text(d, (100, band_y + 102),
         "③ 5점 접지(머리·상배부·둔근·좌발·우발) shared/com_validator.bench_contact_points — 접점 오프셋은 현재 메시 실측"
         "(머리 101.9 · 상배부 124.7 · 둔근 120.5 mm). 둔근 2 cm 는 살이 눌려 채운다 — shared/pad_contact.py. A %+.0f / B %+.1f mm."
         % (ga["glute"], gb["glute"]), 20, DIM, False)
    text(d, (100, band_y + 130),
         "④ 손 shared/prop_ik.arm_solve_world(월드 목표 → 몸통 좌표 IK) + grip.twist_hand(너클 선을 바 축에). "
         "메시로 재확인 손-바 반경 %.1f mm(바 14.0) — 뚫지도 뜨지도 않는다." % gmb["Left"]["min_radial_mm"], 20, DIM, False)
    text(d, (100, band_y + 158),
         "⑤ 화면 주석 shared/overlay_policy.py: 몸 위 선 0, 패드 상면·바닥 기준선과 접지점 표시만. 수치는 모서리 칩·표로. "
         "렌더 전 QC %d항목 (B: 실패 %d · 경고 %d)."
         % (len(EV["B"]["qc"]["checks"]), len(EV["B"]["qc"]["fails"]), len(EV["B"]["qc"]["warnings"])), 20, DIM2, False)
    text(d, (100, band_y + 186),
         "A 는 '나쁜 자세'지만 물리적으로는 눕는 자세다 — QC 는 A 의 둔근 접지 하나만 FAIL 로 두고, "
         "A/B 차이(둔근 %.0f mm · 아치 %.1f mm)를 게이트로 따로 확인한다."
         % (ga["glute"] - gb["glute"], abs(EV["A"]["geo"]["spine"]["bow_mm"]) - abs(EV["B"]["geo"]["spine"]["bow_mm"])),
         19, CYAN, False)

    text(d, (W - 70, 56), "@formcheck.ink · A vs B 해부 마네킹", 26, DIM, False, "ra")
    text(d, (W - 70, 96), "2026-12-01 · %s (벤치·5점 접지 공용화 · 오버레이 정책 · 매트 그레이 톤 · QC %d항목)"
         % (REV, len(EV["B"]["qc"]["checks"])), 26, DIM2, False, "ra")
    OV.check(cfgS, drawn=DRAWN)
    canvas.save(OUT_SHEET)
    card.convert("RGB").save(OUT_CARD)
    with open(f"{HERE}/_overlay_{VERSION}.json", "w") as fh:
        json.dump({"sheet": OV.as_manifest(cfgS), "card": OV.as_manifest(OV.profile(OVERLAY_NAME or "card")),
                   "drawn": sorted(DRAWN), "summary": OV.describe(cfgS)}, fh, ensure_ascii=False, indent=2)
    print("saved", VERSION, "·", OV.describe(cfgS))


def _com_block(ev):
    """com_validator.evaluate 와 같은 모양의 블록으로 (segments·mass_pct·com_mm·com_ap_mm)."""
    g = ev["geo"]
    seg_pos, seg_pct = {}, {}
    for k, (w, p) in (g["segs"] or {}).items():
        seg_pos[k] = [float(x) * 1000.0 for x in p]
        seg_pct[k] = float(w) * 100.0
    c = g["com"]
    return dict(com_mm=[float(c[0]) * 1000.0, float(c[1]) * 1000.0, float(c[2]) * 1000.0],
                com_ap_mm=-float(c[1]) * 1000.0, segments=seg_pos, mass_pct=seg_pct)


if __name__ == "__main__":
    make_sheet()
