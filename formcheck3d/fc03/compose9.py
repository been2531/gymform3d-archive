"""compose9 — 03번 deadlift_setup 검수 시트 + 카드 (공용 척추·기구·그립 모듈).

    python3 compose9.py                       # rev.2 (몸 위 척추선 제거 + 매트 그레이)
    FC_VERSION=v2 python3 compose9.py         # 같은 것 (기본값)
    FC_SHOTS=shots python3 compose9.py        # rev.1 샷으로 합성(비교용)
    FC_OVERLAY=diagnostic python3 compose9.py # 내부 진단용(몸 위 선 켬) — 납품 금지

산출물
  downloads/formcheck_03_deadlift_setup_<ver>.png       4400×2600 검수 시트
  downloads/formcheck_03_deadlift_setup_<ver>_card.png  1080×1920 카드

rev.2 변경 — 몸 위 척추선(실선·점선·노드) 제거
  몸통 위에 겹쳐 그리던 척추 오버레이는 `shared/overlay_policy.py` 로 분리했다.
  프로파일 `card`·`sheet` 는 몸 위 레이어가 0 이고, 바닥·지지면·합성 CoM 수직선만 남긴다.
  수치는 패널 모서리 칩(`corner_notes`)으로 뺐다. 04~14번도 같은 프로파일을 쓴다.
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
# 샷 디렉터리 — rev.2 는 매트 그레이 톤으로 다시 렌더한 shots_v2 를 쓴다.
S = os.environ.get("FC_SHOTS", f"{HERE}/shots_v2")
if not os.path.isdir(S):
    raise SystemExit(f"shot dir missing: {S} (FC_SHOTS 로 지정)")
if os.path.join(_ROOT, "shared") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "shared"))
import overlay_policy as OV  # noqa: E402

VERSION = os.environ.get("FC_VERSION", "v2")
OVERLAY_NAME = os.environ.get("FC_OVERLAY", "")   # 진단용 override (기본은 단계별 프로파일)
DRAWN = set()                                     # 실제로 그린 주석 레이어 (OV.check 입력)
OUT_SHEET = os.path.join(_OUT, f"formcheck_03_deadlift_setup_{VERSION}.png")
OUT_CARD = os.path.join(_OUT, f"formcheck_03_deadlift_setup_{VERSION}_card.png")
REV = "rev.2"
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

MAN = {}
for v in ("03A", "03B"):
    for line in open(f"{HERE}/_manifest_{v}.jsonl"):
        r = json.loads(line)
        MAN[(r["variant"], r["tag"])] = r

QC = {}
for line in open(f"{HERE}/_qc03.jsonl"):
    r = json.loads(line)
    if "variant" in r:
        QC[r["variant"]] = r


def f(sz, bold=True):
    return ImageFont.truetype(FB if bold else FR, sz)


def load(p):
    return Image.open(p).convert("RGBA")


def figure_pair(srcs, w, h, pad=0.03, bg=PANEL):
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


# ---------------------------------------------------------------- 주석
def spine_overlay(img, to_panel, rec, col, cfg, fs=22):
    """척추 관절선·노드·중립 기준 점선 — **cfg 가 켠 레이어만** 그린다.

    rev.2 부터 `card`·`sheet` 프로파일은 전부 OFF 라 이 함수는 아무것도 그리지 않는다.
    몸 위 선은 발광·실루엣을 끊어서, 수치는 `spine_note_chip`(모서리)으로 뺐다.
    """
    if not (cfg["spine_curve"] or cfg["spine_nodes"] or cfg["spine_chord"] or cfg["spine_label"]):
        return img
    d = ImageDraw.Draw(img)
    proj = cam_proj(rec)
    J = rec["joints"]
    names = ["Hips", "Spine02", "Spine01", "Spine", "neck"]
    pts = [to_panel(*proj(*J[n])) for n in names]
    if cfg["spine_chord"]:                      # 현(직선): Hips → Spine
        dash(d, pts[0], pts[3], YELLOW + (215,), width=3, dash_len=12, gap=8)
        DRAWN.add("spine_chord")
    if cfg["spine_curve"]:
        d.line(pts[:4], fill=col + (255,), width=5, joint="curve")
        DRAWN.add("spine_curve")
    if cfg["spine_nodes"]:
        for p in pts[:4]:
            d.ellipse([p[0] - 6, p[1] - 6, p[0] + 6, p[1] + 6], fill=col + (255,))
        DRAWN.add("spine_nodes")
    if cfg["spine_label"]:
        q = QC[rec["variant"]]
        lab = "요추 굴곡 %.1f° · 궁 %.1f mm" % (q["spine"]["lumbar_flex_deg"], q["spine"]["bow_mm"])
        tw = textlen(d, lab, fs)
        px, py = pts[1]
        rrect(d, [px + 12, py - fs - 12, px + 12 + tw + 20, py + 8], 8, fill=(8, 9, 11, 232))
        d.text((px + 22, py - fs - 8), lab, font=f(fs), fill=col)
        DRAWN.add("spine_label")
    return img


def spine_note_chip(img, rec, col, fs=19, pos="lt", pad=10):
    """몸 위가 아니라 **패널 모서리**에 붙는 수치 칩 (cfg['corner_notes'])."""
    d = ImageDraw.Draw(img)
    q = QC[rec["variant"]]
    lab = "요추 굴곡 %.1f° · 궁 %.1f mm" % (q["spine"]["lumbar_flex_deg"], q["spine"]["bow_mm"])
    tw = textlen(d, lab, fs)
    Wp, Hp = img.size
    x0 = pad if "l" in pos else Wp - tw - pad - 18
    y0 = pad if "t" in pos else Hp - fs - pad - 14
    rrect(d, [x0, y0, x0 + tw + 18, y0 + fs + 12], 8, fill=(8, 9, 11, 225))
    d.text((x0 + 9, y0 + 4), lab, font=f(fs), fill=col)
    DRAWN.add("corner_notes")
    return img


def side_overlay(img, to_panel, rec, col, cfg, fs=22, com_fs=20, chip_fs=20):
    """바닥선 · 지지면 · 합성 CoM 수직투영 · 바 기준선 — cfg 가 켠 레이어만.

    rev.2: 몸 위 척추선은 없고, **바닥에 닿는 기준선**만 남긴다(카드는 이들도 미사용).
    """
    d = ImageDraw.Draw(img)
    proj = cam_proj(rec)
    Wp, Hp = img.size
    com = rec["com"]
    J = rec["joints"]
    bar = rec["bar"]
    # 바닥선(발 앞)
    fx, fy = to_panel(*proj(J["LeftToeBase"][0], J["LeftToeBase"][1], 0.0))
    if cfg["floor"]:
        for x in range(int(max(0, fx - 460)), int(min(Wp - 8, fx + 120)), 20):
            d.line([x, fy, x + 10, fy], fill=(150, 158, 172, 175), width=3)
        d.text((10, int(min(Hp - 24, fy + 6))), "FLOOR 0", font=f(18, False), fill=(150, 158, 172))
        DRAWN.add("floor")
    # 바 축 높이선
    if cfg["bar_datum"]:
        bx0, by0 = to_panel(*proj(0.0, bar["axis"][1], bar["axis"][2]))
        d.line([0, by0, Wp, by0], fill=(120, 130, 146, 120), width=2)
        d.text((10, int(by0 - 26)), "BAR %.0f mm" % (bar["axis"][2] * 1000), font=f(17, False),
               fill=(150, 158, 172))
        DRAWN.add("bar_datum")
    # 지지면
    if cfg["support"]:
        rear, front = com["support"]["ap_mm"]
        x0 = to_panel(*proj(0.0, rear / 1000.0, 0.0))[0]
        x1 = to_panel(*proj(0.0, front / 1000.0, 0.0))[0]
        d.line([x0, fy + 14, x1, fy + 14], fill=(126, 138, 156, 255), width=9)
        for xx in (x0, x1):
            d.line([xx, fy + 7, xx, fy + 21], fill=(126, 138, 156, 255), width=4)
        DRAWN.add("support")
    # CoM(합성)
    cx, cy, cz = [v / 1000.0 for v in com["com_mm"]]
    px, pz = to_panel(*proj(cx, cy, cz))
    fx2, fz2 = to_panel(*proj(cx, cy, 0.0))
    if cfg["com_drop"]:
        for yy in range(int(pz), int(fz2), 18):
            d.line([px, yy, px, min(yy + 10, fz2)], fill=CYAN + (205,), width=3)
        d.ellipse([px - 8, fz2 - 8, px + 8, fz2 + 8], fill=CYAN + (255,))
        DRAWN.add("com_drop")
    if cfg["com_marker"]:
        d.ellipse([px - 9, pz - 9, px + 9, pz + 9], fill=(11, 12, 14, 255), outline=CYAN + (255,), width=4)
        d.text((px + 14, pz - 30), "CoM", font=f(com_fs), fill=CYAN)
        DRAWN.add("com_marker")
    if not cfg["corner_notes"]:
        return img
    # 칩
    off = com["offset_mm"]
    l1 = "CoM %+.1f mm (지지면 중심)" % off
    l2 = "지지면 %.0f mm · 여유 %+.0f mm" % (com["support"]["ap_mm"][1] - com["support"]["ap_mm"][0],
                                            com["margin_mm"])
    w1 = textlen(d, l1, chip_fs); w2 = textlen(d, l2, chip_fs - 5, False)
    cw = int(max(w1, w2) + 26)
    rrect(d, [Wp - cw - 10, 8, Wp - 10, 8 + chip_fs * 2 + 26], 8, fill=(8, 9, 11, 232))
    d.text((Wp - cw - 4, 12), l1, font=f(chip_fs), fill=GREEN if abs(off) <= 30 else ORANGE)
    d.text((Wp - cw - 4, 12 + chip_fs + 7), l2, font=f(chip_fs - 5, False), fill=(170, 178, 192))
    return img


def metric_rows(d, x, y, w, title, rows, sub=None, fs=19, vs=22, rh=34, unit=""):
    text(d, (x, y), title, 21, DIM2)
    y += 27
    if sub:
        text(d, (x, y), sub, 15, (100, 108, 122), False)
        y += 22
    for lab, val, col in rows:
        text(d, (x, y), lab, fs, DIM, False)
        text(d, (x + w, y - 4), val, vs, col, True, "ra")
        y += rh
    return y


def gate_panel(d, x, y, w, v, row_h=21, rows=16):
    q = QC[v]
    gm = {c["name"]: c for c in q["checks"]}
    verdict = q["verdict"]
    vc = GREEN if verdict == "PASS" else (ORANGE if verdict == "WARN" else RED)
    text(d, (x, y), "렌더 전 QC 게이트 — shared/qc.py (기존 + 기구·척추·그립)", 19, DIM2)
    bw = 96
    rrect(d, [x + w - bw, y - 7, x + w, y + 23], 8,
          fill=(18, 46, 30) if verdict == "PASS" else (52, 20, 20),
          outline=(30, 90, 54) if verdict == "PASS" else (110, 44, 40))
    text(d, (x + w - bw / 2, y - 3), verdict, 18, vc, True, "ma")
    text(d, (x, y + 24), f"{len(q['checks'])}항목 전체 · 실패 {len(q['fails'])} · 경고 {len(q['warnings'])}",
         15, (100, 108, 122), False)
    yy = y + 46
    order = ["CoM 지지면 내부", "지지면 경계 여유", "CoM 기준점 오프셋", "플레이트 바닥 접지",
             "바-정강이 수평거리", "바-중족부 정렬", "견갑골-바 수직 정렬", "그립 접촉(grip_contact)",
             "그립 손가락 뼈 여유", "그립 감싼 각도(4지 평균)", "요추 굴곡(의도: 말림)", "요추 굴곡(의도: 중립)",
             "요추 곡률(궁 높이)", "흉추 굴곡", "무릎 굴곡(자연 범위)", "고관절 굴곡(자연 범위)",
             "몸통 앞숙임", "무팔 CoM 지지면 여유", "해석모델 vs 메시 CoM"]
    short = {"CoM 기준점 오프셋": "CoM 기준점 오프셋(중족부)", "그립 접촉(grip_contact)": "그립 접촉 (mm)",
             "그립 감싼 각도(4지 평균)": "그립 감싼 각도(4지 평균)", "요추 굴곡(의도: 말림)": "요추 굴곡(말림 의도)",
             "요추 굴곡(의도: 중립)": "요추 굴곡(중립 의도)", "무릎 굴곡(자연 범위)": "무릎 굴곡(힙힌지 밴드)",
             "고관절 굴곡(자연 범위)": "고관절 굴곡", "몸통 앞숙임": "몸통 앞숙임"}
    n = 0
    for name in order:
        c = gm.get(name)
        if not c or n >= rows:
            continue
        n += 1
        lv = c["level"]
        col = GREEN if lv == "PASS" else (ORANGE if lv == "WARN" else RED)
        text(d, (x, yy), "✓" if lv == "PASS" else ("!" if lv == "WARN" else "✗"), 14, col)
        text(d, (x + 18, yy), short.get(name, name), 14, WHITE if lv == "PASS" else (216, 190, 140), False)
        val = c["value"]
        vs = ("%.1f" % val) if isinstance(val, (int, float)) else str(val)
        text(d, (x + w - 2, yy), vs, 14, col, False, "ra")
        yy += row_h
    return yy


def solver_panel(d, x, y, w, v):
    q = QC[v]
    a = q["angles"]
    text(d, (x, y), "공용 모듈 해 — closure + balance + spine + prop_ik", 19, DIM2)
    yy = y + 28
    for lab, val in (("골반 뒤쪽(hip_back)", "%.0f mm" % q["metrics"]["hip_back_mm"]),
                     ("hip / shin", "%.1f° / %.1f°" % (a["hip"], a["shin"])),
                     ("torso / head", "%.1f° / %.1f°" % (a["torso"], a.get("head", 0))),
                     ("arm_flex / abd / elbow", "%.1f° / %.1f° / %.1f°" % (a.get("arm_flex", 0), a.get("arm_abd", 0), a.get("elbow", 0))),
                     ("무릎 굴곡 / 고관절 굴곡", "%.1f° / %.1f°" % (q["metrics"]["knee_flexion"], q["metrics"]["hip_flexion"])),
                     ("척추 프로파일", q["profile"]),
                     ("그립 잔차 L/R", "%.1f / %.1f mm" % (q["grip_diag"]["Left"]["residual_mm"], q["grip_diag"]["Right"]["residual_mm"]))):
        text(d, (x, yy), lab, 15, DIM, False)
        text(d, (x + w, yy), val, 16, WHITE, True, "ra")
        yy += 24
    return yy + 2


# ---------------------------------------------------------------- 카드
def make_card():
    cfg = OV.profile(OVERLAY_NAME or "card")
    CW, CH = 1080, 1920
    card = Image.new("RGBA", (CW, CH), (14, 15, 19, 255))
    cd = ImageDraw.Draw(card)
    rrect(cd, [0, 0, CW - 1, CH - 1], 26, outline=(44, 48, 56), width=3)
    text(cd, (56, 44), "A  vs  B", 38, DIM)
    text(cd, (56, 92), "WHICH ONE IS CORRECT?", 48, WHITE)
    text(cd, (CW - 56, 52), "03/14", 34, DIM2, True, "ra")

    pairs = figure_pair([load(S + "/l3_A.png"), load(S + "/l3_B.png")], CW - 96, 600, pad=0.01, bg=(20, 22, 27))
    for i, v in enumerate(("03A", "03B")):
        rec = MAN[(v, "lumbar")]
        col = RED if v == "03A" else GREEN
        pa, mp = pairs[i]
        spine_overlay(pa, mp, rec, col, cfg, fs=20)
        if cfg["corner_notes"]:
            spine_note_chip(pa, rec, col, fs=17, pos="lt")
        y = 168 + i * (600 + 96)
        card.alpha_composite(pa, (48, y))
        cd = ImageDraw.Draw(card)
        q = QC[v]
        lab, sub = (("A", "허리 말림 · 요추가 굽고 골반이 말린다") if v == "03A"
                    else ("B", "중립 척추 · 엉덩이로 접고 등은 일직선"))
        yy = y + 606
        text(cd, (56, yy), lab, 40, col)
        text(cd, (104, yy + 10), sub, 25, WHITE)
        text(cd, (CW - 52, yy - 4), "요추 %.0f°" % q["spine"]["lumbar_flex_deg"], 26, col, True, "ra")
        text(cd, (CW - 52, yy + 28), "곡률 %.0f mm" % q["spine"]["bow_mm"], 22, DIM, False, "ra")

    by = 1560
    rrect(cd, [48, by, CW - 48, by + 236], 18, fill=(19, 21, 26), outline=(40, 44, 52), width=2)
    qa, qb = QC["03A"], QC["03B"]
    text(cd, (72, by + 16), "같은 무게·같은 바 위치 — 다른 것은 척추 분배 하나뿐", 24, WHITE)
    text(cd, (72, by + 56), "요추 굴곡  %.1f° → %.1f°   ·   곡률  %.0f mm → %.0f mm"
         % (qb["spine"]["lumbar_flex_deg"], qa["spine"]["lumbar_flex_deg"],
            qb["spine"]["bow_mm"], qa["spine"]["bow_mm"]), 22, DIM)
    text(cd, (72, by + 94), "바 60 kg · 중족부 위 · 플레이트 하단 0 mm · 양손 그립 접촉 %.1f mm"
         % qb["grip"]["Left"]["grip_contact_mm"], 21, DIM2, False)
    text(cd, (72, by + 130), "말린 등은 허리(요추)가 버티고, 중립 등은 엉덩이·햄스트링이 버틴다", 21, CYAN, False)
    text(cd, (72, by + 172), "요추가 굽는 순간 척추 세울근의 지렛대가 사라지고 디스크 뒤쪽에 하중이 실린다", 19, DIM2, False)
    text(cd, (56, 1832), "정답은 B — 등은 일직선, 접는 곳은 엉덩이", 31, WHITE)
    text(cd, (56, CH - 32), "FORMCHECK · 3D 해부 마네킹 · 공용 척추·기구 모듈 %s" % REV, 20, DIM2, False)
    return card


# ---------------------------------------------------------------- 시트
def make_sheet():
    cfgS = OV.profile(OVERLAY_NAME or "sheet")
    canvas, d = canvas_bg()
    text(d, (70, 40), "03 / 14 · DEADLIFT", 36, DIM)
    text(d, (70, 84), "허리 말림  vs  중립 척추", 56, WHITE)
    text(d, (70, 188), "%s — 다리 각은 폐쇄식(closure), 어깨·손은 바에 붙는 2-link IK(prop_ik), "
                       "척추는 요추·흉추 분배(spine) — 손으로 넣은 각도가 하나도 없다." % REV, 22, DIM, False)
    text(d, (70, 218), "바 60 kg(올림픽 20 + 좌우 20) · 450 mm 플레이트 → 축 225 mm · 그립 480 mm · "
                       "플레이트 하단 0.0 mm · A/B 는 척추 분배만 다르고 바·발·중족부는 고정.", 22, DIM, False)
    d.line([70, 252, W - 70, 252], fill=(38, 41, 48), width=2)

    card = make_card()
    canvas.paste(card.convert("RGB").resize((1010, 1795), Image.LANCZOS), (70, 274))
    text(d, (70, 274 + 1795 + 14), "완성 카드 미리보기 (1080×1920)", 24, DIM2, False)

    RX = 1150
    ROW_H = 1000
    rows = [("A", "LUMBAR FLEXION", "허리 말림 — 요추가 굽고 골반이 뒤로 말린다", RED, 262),
            ("B", "NEUTRAL SPINE", "중립 척추 — 엉덩이로 접고 등은 일직선", GREEN, 262 + ROW_H)]

    PAIRS = {t: figure_pair([load(S + "/s2_A.png"), load(S + "/s2_B.png")], 700, 850, pad=0.03)
             for t in ("side",)}
    LUM = figure_pair([load(S + "/l3_A.png"), load(S + "/l3_B.png")], 560, 420, pad=0.02)
    FR = figure_pair([load(S + "/f2_A.png"), load(S + "/f2_B.png")], 330, 420, pad=0.03)

    for v, en, kn, col, y0 in rows:
        i_v = 0 if v == "A" else 1
        vt = f"03{v}"
        rec_s = MAN[(vt, "side")]
        rec_l = MAN[(vt, "lumbar")]
        rec_f = MAN[(vt, "front")]
        q = QC[vt]
        qm = q["metrics"]
        rrect(d, [RX - 20, y0 - 46, W - 70, y0 + ROW_H - 46], 22, fill=PANEL)
        text(d, (RX + 10, y0 - 34), v, 46, col)
        text(d, (RX + 62, y0 - 26), en, 31, WHITE)
        text(d, (RX + 68, y0 + 16), kn, 22, DIM, False)
        ok = q["verdict"] == "PASS"
        bw = 160
        rrect(d, [W - 90 - bw, y0 - 40, W - 90, y0 + 18], 12,
              fill=(18, 46, 30) if ok else (52, 20, 20), outline=(30, 90, 54) if ok else (110, 44, 40))
        text(d, (W - 90 - bw / 2, y0 - 32), f"QC {q['verdict']}", 24, GREEN if ok else RED, True, "ma")

        py = y0 + 58
        # ① 측면 전신 — 몸 위 척추선 없음, 바닥·지지면·합성 CoM 만
        sp_, mp = PAIRS["side"][i_v]
        side_overlay(sp_, mp, rec_s, col, cfgS, chip_fs=19)
        spine_overlay(sp_, mp, rec_s, col, cfgS, fs=20)
        if cfgS["corner_notes"]:
            spine_note_chip(sp_, rec_s, col, fs=19, pos="lt")
        canvas.paste(sp_.convert("RGB"), (RX, py))
        text(d, (RX + 4, py + 856), "① 측면 — 요추 발광·실루엣 · 합성 CoM · 지지면 · 바 높이",
             19, DIM, False)

        # ② 허리(척추) 확대 — 발광으로 곡률을 보이고, 수치는 모서리 칩
        lp, ml = LUM[i_v]
        spine_overlay(lp, ml, rec_l, col, cfgS, fs=18)
        if cfgS["corner_notes"]:
            spine_note_chip(lp, rec_l, col, fs=17, pos="lt")
        canvas.paste(lp.convert("RGB"), (RX + 716, py))
        text(d, (RX + 720, py + 426), "② 요추 확대 — 곡률(궁 높이) %.0f mm" % rec_l["spine"]["bow_mm"], 19, DIM, False)

        # ③ 정면
        fp, mf = FR[i_v]
        canvas.paste(fp.convert("RGB"), (RX + 716, py + 452))
        text(d, (RX + 720, py + 876), "③ 정면 — 손은 바 바깥, 무릎은 팔 안쪽", 19, DIM, False)

        # ④ 실측
        mx = RX + 1310
        y6 = metric_rows(d, mx, py + 4, 470, "척추 실측 — 메시 관절", [
            ("요추 굴곡 (골반→요추 상단)", "%.1f°" % rec_l["spine"]["lumbar_flex_deg"], col),
            ("요추 곡률 (궁 높이)", "%.1f mm" % rec_l["spine"]["bow_mm"], col),
            ("흉추 굴곡", "%.1f°" % rec_l["spine"]["thoracic_flex_deg"], WHITE),
            ("골반 경사", "%.1f°" % rec_l["spine"]["pelvis_deg"], WHITE),
            ("몸통 앞숙임(어깨선)", "%.1f°" % rec_s["meas"]["torso_incline"], WHITE),
        ], sub="관절 좌표에서 되읽음 (shared/spine.measure)")
        ms = rec_s["meas"]
        y6 = metric_rows(d, mx, y6 + 4, 470, "자세·기구", [
            ("무릎 굴곡", "%.1f°" % ms["Left"]["knee_flexion"], WHITE),
            ("고관절 굴곡", "%.1f°" % ms["Left"]["hip_flexion"], WHITE),
            ("정강이 앞기울기", "%.1f°" % ms["Left"]["shin_incline"], WHITE),
            ("바-정강이(메시, −면 닿음)", "%.1f mm" % rec_s["shin_mesh_gap_mm"], WHITE),
            ("플레이트 하단", "%.2f mm" % rec_s["plate_gap_mm"], GREEN),
            ("합성 CoM vs 발 중심", "%+.1f mm" % qm["offset_mm"], GREEN if abs(qm["offset_mm"]) <= 30 else ORANGE),
            ("지지면 경계 여유", "%+.0f mm" % qm["margin_mm"], GREEN),
            ("견갑골-바 수평", "%+.0f mm" % q["align"]["shoulder_over_bar_mm"], WHITE),
        ], sub="바 60 kg 합성 / 바·발은 A/B 고정", rh=30, fs=17, vs=19)

        # ⑤ 그립
        gr = q["grip"]["Left"]
        y6 = metric_rows(d, mx, y6 + 6, 430, "그립 접촉 — shared/grip.py", [
            ("grip_contact (손바닥 여유)", "%+.1f mm" % gr["grip_contact_mm"], GREEN),
            ("손가락 뼈 여유", "%.1f mm" % gr["bone_clear_mm"], GREEN),
            ("감싼 각도 (4지 평균)", "%.0f°" % gr["wrap_mean_deg"], WHITE),
            ("바 지름 / 손가락 반경", "%.0f / %.1f mm" % (gr["bar_r_mm"] * 2, gr["finger_r_mm"]), WHITE),
        ], sub="prop_ik 가 손바닥 앵커를 바 축 위에 놓는다", rh=30, fs=17, vs=19)

        # ⑥ 솔버 + QC
        x7 = RX + 1820
        y7 = solver_panel(d, x7, py + 4, 480, vt)
        gate_panel(d, x7, y7 + 12, 480, vt, row_h=19, rows=16)

        # ⑦ CoM 분절 기여
        x8 = RX + 2340
        segment_panel(canvas, d, x8, py + 4, 440, 330, rec_s["com"])

    # ---------------- 우측 증거 스트립 (그립·기구 1:1)
    xs = 3960
    text(d, (xs, 268), "1:1 증거 — 메시 실측", 22, DIM2)
    hnd = load(S + "/h4.png")
    hp, _mh = figure_pair([hnd], 380, 380, pad=0.02)[0]
    canvas.paste(hp.convert("RGB"), (xs, 300))
    text(d, (xs, 686), "그립 1:1 — 손가락이 바를 감싼다", 17, DIM, False)
    text(d, (xs, 708), "grip_contact %+.1f mm · 뼈 여유 %.1f mm" % (QC["03B"]["grip"]["Left"]["grip_contact_mm"],
                                                                 QC["03B"]["grip"]["Left"]["bone_clear_mm"]), 16, DIM2, False)
    barimg = load(S + "/barB.png")
    bp, _mb = figure_pair([barimg], 380, 300, pad=0.02)[0]
    canvas.paste(bp.convert("RGB"), (xs, 760))
    text(d, (xs, 1066), "바·플레이트 — 하단 %.1f mm 접지" % abs(MAN[("03B", "bar")]["plate_gap_mm"]), 17, DIM, False)
    text(d, (xs, 1088), "정강이-바(메시) %.0f mm = 닿아 있음" % MAN[("03B", "bar")]["shin_mesh_gap_mm"], 16, DIM2, False)

    # ---------------- 하단 밴드
    band_y = 2300
    rrect(d, [70, band_y, W - 70, band_y + 252], 18, fill=(15, 17, 21))
    text(d, (100, band_y + 14), "03번이 01·02번과 다른 점 — 환경이 '바닥에 놓인 바'이고, 손이 그 바에 붙는다", 25, WHITE)
    text(d, (100, band_y + 52),
         "① 바 규격은 shared/equipment.py: 올림픽 2200 mm · 샤프트 28 mm · 450 mm 플레이트 → 축 225 mm, "
         "플레이트 하단 z=0. 정강이-바 수평거리는 관절선+정강이 반경으로 계산하고 메시로 재확인한다.", 21, DIM, False)
    text(d, (100, band_y + 84),
         "② 손은 shared/prop_ik.py: 손바닥 앵커(u=너클-6 mm, n=손바닥면-r)가 바 축 위에 오도록 어깨 고정 2-link IK. "
         "너클 선은 바 축과 평행하게 트위스트만 보정 — 손이 바를 뚫거나 뜨지 않는다(grip_contact %.1f mm)."
         % QC["03B"]["grip"]["Left"]["grip_contact_mm"], 21, DIM, False)
    text(d, (100, band_y + 116),
         "③ 척추는 shared/spine.py: 골반·요추·흉추 분배만 바꿔 누적 각(어깨선)을 보존한다 → A/B 단일변수. "
         "요추 굴곡 7.0° → 19.0°, 궁 높이 8.6 → 23.3 mm (같은 몸통 각).", 21, DIM, False)
    text(d, (100, band_y + 148),
         "④ 화면 주석은 shared/overlay_policy.py: 몸 위에는 척추선·관절 노드·중립 기준 점선을 그리지 않고, "
         "바닥·지지면·합성 CoM 수직선만 남긴다. 수치는 몸 위가 아닌 패널 모서리 칩으로 뺐다.", 21, DIM, False)
    text(d, (100, band_y + 180),
         "⑤ 렌더 전 QC 25항목: 기존 물리·해부·자연자세 + 플레이트 접지·바-정강이·바-중족부·견갑-바·그립·요추/흉추. "
         "렌더는 Blender Cycles 오쏘 · A/B 동일 카메라·조명 · 그림자 접지.", 21, DIM2, False)
    text(d, (100, band_y + 212),
         "A 는 '나쁜 자세'지만 물리적으로는 서는 자세다 — 그래서 QC 는 A 도 PASS 로 두고, "
         "A/B 차이(요추 12.0°·곡률 14.7 mm)를 게이트로 따로 확인한다.", 20, CYAN, False)

    text(d, (W - 70, 58), "@formcheck.ink · A vs B 해부 마네킹", 27, DIM, False, "ra")
    text(d, (W - 70, 100), "2026-12-01 · %s (몸 위 척추선 제거 — overlay_policy · 매트 그레이 바디 톤 body_material · QC 25항목)" % REV,
         27, DIM2, False, "ra")
    OV.check(cfgS, drawn=DRAWN)
    canvas.save(OUT_SHEET)
    card.convert("RGB").save(OUT_CARD)
    with open(f"{HERE}/_overlay_{VERSION}.json", "w") as fh:
        json.dump({"sheet": OV.as_manifest(cfgS), "card": OV.as_manifest(OV.profile(OVERLAY_NAME or "card")),
                   "drawn": sorted(DRAWN), "summary": OV.describe(cfgS)}, fh, ensure_ascii=False, indent=2)
    print("saved", VERSION, "·", OV.describe(cfgS))


def segment_panel(canvas, d, x, y, w, h, com, fs=18):
    text(d, (x, y), "CoM 분절 기여", 20, DIM2)
    text(d, (x, y + 24), "질량% × (분절 CoM − 합성 CoM) [mm]   합 = 0", 14, (100, 108, 122), False)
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
    x_zero = x + 116 + (w - 116 - 62) / 2.0
    bw = (w - 116 - 62) / 2.0
    yy = y + 50
    for ko, mass, v in items:
        text(d, (x, yy), ko, fs, WHITE, False)
        text(d, (x + 96, yy + 1), "%.0f%%" % mass, 14, (120, 128, 142), False, "ra")
        L = max(2.0, abs(v) / scale * bw)
        colr = (86, 208, 226) if v > 0 else (188, 126, 112)
        if v > 0:
            d.rectangle([x_zero, yy + 3, x_zero + L, yy + 12], fill=colr)
        else:
            d.rectangle([x_zero - L, yy + 3, x_zero, yy + 12], fill=colr)
        text(d, (x + w - 2, yy), "%+.0f" % v, 15, colr, False, "ra")
        yy += 28
    d.line([x_zero, y + 46, x_zero, yy + 2], fill=(56, 60, 70), width=2)
    text(d, (x, yy + 4), "＋ 앞으로 당김    − 뒤로 당김 (바벨 60 kg 포함)", 14, (100, 108, 122), False)


if __name__ == "__main__":
    make_sheet()
