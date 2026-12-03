"""com_validator — 공용 **지지면(Support Polygon) · 질량중심(CoM)** 검증기. (rev.6)

01번 스쿼트만을 위한 계산이 아니라, 02~14번 모든 동작이 같은 코드로 판정되도록 만든 공용 모듈이다.
Blender 없이 돌아간다(관절 좌표 + 접지점 좌표만 있으면 된다). 리그/렌더와 분리되어 있다.

────────────────────────────────────────────────────────────────────────────
1. 좌표계 (pose_bl 과 동일)
   +X = 캐릭터 왼쪽, +Y = 뒤, -Y = 앞(FRONT), +Z = 위. 단위 m.
   앞뒤(AP) 좌표  ap = -y  (클수록 앞).  화면 기준 '발 중앙 대비 mm' 로 보고한다.

2. 분절 질량 (Winter 2009 Table 4.1, pelvis/thorax 분해는 표준 분해값)
   head+neck 8.1 · thorax 35.5 · pelvis 14.2 · upperarm 2.8×2 · forearm 1.6×2 · hand 0.6×2
   thigh 10.0×2 · shank 4.65×2 · foot 1.45×2                     → 합 100.0
   분절 CoM 위치 분율은 Winter/de Leva 근위 기준값.
   외부 중량(바벨·덤벨·케틀벨)은 load 로 질량과 위치를 넣어 같은 식에 더한다.

3. 지지면(Support Polygon)
   접지점(자세 후 지면 z≈0 에 닿은 메시 정점)을 '접지 패치'로 묶고, 그 합의 **볼록 껍질**을 지지면으로
   쓴다. CoM 수직 투영이 껍질 안에 들어와야 PASS. 여유(margin)는 껍질 경계까지의 최단거리다.
   → 접지 패치가 좁아지면(뒤꿈치 들림) 지지면이 저절로 좁아지고 판정도 자동으로 엄해진다.

4. 동작 유형(support_mode) — 지지면 구성만 바꾸면 어떤 동작이든 같은 식으로 판정된다
   dual_foot     양발 평발(스쿼트·데드리프트·카프레이즈)          : 좌발+우발 접지
   forefoot      뒤꿈치 들림(앞발볼 접지)                        : 앞발볼·발가락 접지만
   split_stance  런지·스텝(앞발+뒷발)                            : 두 접지 패치(사이 포함)
   four_point    푸시업·플랭크(양손+양발)                         : 손 접지 + 발 접지
   single_foot   한 발 균형                                       : 한 접지 패치
   seat          벤치프레스·힙스러스트(벤치/바닥 지지)            : 지정 지지 세그먼트 접지
   각 모드는 `requires` 로 "각 발 접지면마다 CoM 이 그 위에 있어야 한다" 같은 추가 검사를 켠다.

5. 브리프 규약(01번)
   B(평발)  : 뒤꿈치 0mm 접지, CoM 이 발 중앙(접지면 AP 중심) 위.
   A(뒤꿈치): 접지면이 앞발볼로 이동 → CoM 이 '발볼 중심 ±30mm' 안.
   둘 다 PASS 해야 "실제 사람이 맨바닥에서 버틸 수 있는 자세"로 본다.

사용
    import com_validator as CV
    res = CV.evaluate(P, {"left_foot": pts, "right_foot": pts}, mode="dual_foot",
                      reference="left_foot", require_ap_cover=True)
    res["verdict"]  # PASS / FAIL, res["checks"] 에 항목별 수치와 한계
"""
from __future__ import annotations

import json
import math

import numpy as np

# ---------------------------------------------------------------- 분절 질량 모델
LIMB_SEGMENTS = [
    ("upperarm", 0.028, "Arm", "ForeArm", 0.435),
    ("forearm", 0.016, "ForeArm", "Hand", 0.430),
    ("thigh", 0.100, "UpLeg", "Leg", 0.433),
    ("shank", 0.0465, "Leg", "Foot", 0.433),
]
M_HEAD = 0.081
M_THORAX = 0.355
M_PELVIS = 0.142
M_HAND = 0.006
M_FOOT = 0.0145
THORAX_FRAC = 0.62
HEAD_FRAC = 0.52

SUPPORT_MODES = {
    "dual_foot": dict(desc="양발 평발 접지", groups=["left_foot", "right_foot"],
                      require_ap_cover=True, default_reference="mid_foot"),
    "forefoot": dict(desc="뒤꿈치 들림 — 앞발볼 접지", groups=["left_forefoot", "right_forefoot"],
                     require_ap_cover=True, default_reference="ball_center"),
    "split_stance": dict(desc="런지·스텝 — 앞발+뒷발", groups=["front_foot", "rear_foot"],
                         require_ap_cover=False, default_reference="all"),
    "four_point": dict(desc="푸시업·플랭크 — 양손+양발", groups=["hands", "feet"],
                       require_ap_cover=False, default_reference="all"),
    "single_foot": dict(desc="한 발 균형", groups=["left_foot"], require_ap_cover=True,
                        default_reference="mid_foot"),
    "seat": dict(desc="벤치·바닥 지지(벤치프레스·힙스러스트)", groups=["seat"], require_ap_cover=False,
                 default_reference="all"),
    "bench_5pt": dict(desc="벤치 5점 접지(머리·상배부·둔근·좌발·우발)",
                      groups=["head", "upper_back", "glute", "left_foot", "right_foot"],
                      require_ap_cover=False, default_reference="all"),
    # 매달림·지지(풀업·친업·딥스) — 지지면은 **양손 봉 접점**이다. 발은 지지면이 아니므로
    # 들어오면 안 된다(14·15 착수 전 준비, 2026-12-03). 지금까지는 호출부가 groups 를
    # 직접 넘기는 폴백으로만 돌았다.
    "hang": dict(desc="매달림·봉 지지(풀업·친업·딥스) — 지지면 = 양손 접점",
                 groups=["hands"], require_ap_cover=False, default_reference="all"),
}

# ---------------------------------------------------------------- 누운 자세(벤치) 5점 접지
# 벤치 패드에 닿아야 하는 세 몸통 점의 **메시 실측 오프셋**.
#   몸통 좌표계(x=0, y=+뒤(등 쪽), z=+머리 쪽)에서 잰 값 — formcheck_rig_v5.blend,
#   앙와위(root_pitch −90)·중립 척추 포즈에서 부위별 z 최하점으로 캘리브레이션했다(2026-12-01).
#   head       : Head 관절 + (0, 0.108, 0.090)   → 메시 뒤통수 최하점과 0.3 mm 이내
#   upper_back : Spine01 관절 + (0, 0.124, 0.060) → 어깨뼈/흉추 뒤면
#   glute      : 좌우 UpLeg(고관절) 중점 + (0, 0.143, 0.014) → 둔근 뒤면
# 오프셋은 **해당 본의 회전**으로 돌려 쓴다(골반 전방경사·요추 신전이 있으면 접점도 같이 돈다).
BENCH_CONTACT_OFFSETS = {
    "head": (0.0, 0.1019, 0.090),
    "upper_back": (0.0, 0.1247, -0.032),
    # 둔근 접점 — **현재 리그 메시 실측**(fc04/probe_glute_offset.py, 2026-12-02).
    # v2 까지의 0.1412 는 둔근 조형(후방돌출 14.96 cm) 이전 값이다. v1 조형이 둔근을 2 cm 줄여
    # (glute_rework, 선 자세 12.79 cm) 실제 표면은 고관절 중점에서 0.1205 m 다 — 이 값을 쓰지 않으면
    # 골격 모델이 둔근을 2 cm 더 두껍게 보고 앙와위 접지 수치가 메시와 어긋난다(04B 21.1 mm).
    # 남은 2 cm 는 살이 패드에 눌려 퍼지는 성분(shared/pad_contact.py)으로 채운다.
    "glute": (0.0, 0.1205, 0.0414),
}
BENCH_CONTACT_BONES = {"head": "Head", "upper_back": "Spine", "glute": "Hips"}
# 상배부(어깨뼈) 접점의 척추 위치 — Spine01(흉추 하단)에만 두면 아치(요추 신전)가
# 접점 높이에 거의 반영되지 않는다. 어께뼈는 Spine(흉추 상단) 쪽에 있으므로 섞어 쓴다.
BENCH_UPPER_BACK_MIX = 0.65      # 0.35·Spine01 + 0.65·Spine
BENCH_CONTACT_ORDER = ("head", "upper_back", "glute", "left_foot", "right_foot")
BENCH_CONTACT_KO = {"head": "머리", "upper_back": "상배부(견갑)", "glute": "둔근",
                    "left_foot": "좌발", "right_foot": "우발"}
# 해석 솔 점(skeleton.sole)과 **실제 메시 발바닥**의 상수 차이(mm). 메시가 3.8 mm 아래다
# (formcheck_rig_v5, 앙와위·발 평평 실측). 접지 QC 는 메시 기준으로 보고한다.
SOLE_MESH_OFFSET_MM = -3.8


# ---------------------------------------------------------------- 기본 유틸
def _v(p):
    return np.asarray(p, float)


def ap_of(p):
    """앞뒤 좌표(클수록 앞)."""
    return -float(_v(p)[1])


def segment_coms(P, hands=None, feet=None, head_top=None):
    """관절 좌표 dict → (질량분율, 월드 CoM) 목록."""
    out = {}
    hips = _v(P["Hips"])
    neck = _v(P["neck"])
    out["thorax"] = (M_THORAX, hips + THORAX_FRAC * (neck - hips))
    hip_mid = 0.5 * (_v(P["LeftUpLeg"]) + _v(P["RightUpLeg"]))
    out["pelvis"] = (M_PELVIS, hip_mid + 0.20 * (hips - hip_mid))
    ht = _v(head_top) if head_top is not None else (
        neck + 1.4 * (_v(P["Head"]) - neck) if "Head" in P else neck + np.array([0, 0, 0.20]))
    out["head"] = (M_HEAD, neck + HEAD_FRAC * (ht - neck))
    for s in ("Left", "Right"):
        for name, mass, a, b, frac in LIMB_SEGMENTS:
            pa, pb = _v(P[f"{s}{a}"]), _v(P[f"{s}{b}"])
            out[f"{name}_{s}"] = (mass, pa + frac * (pb - pa))
        h0 = _v(P[f"{s}Hand"])
        out[f"hand_{s}"] = (M_HAND, _v(hands[s]) if (hands and s in hands) else h0)
        a0 = _v(P[f"{s}Foot"])
        out[f"foot_{s}"] = (M_FOOT, _v(feet[s]) if (feet and s in feet) else a0 + 0.5 * (_v(P[f"{s}ToeBase"]) - a0))
    return out


def total_com(P, hands=None, feet=None, head_top=None, load=None, body_mass_kg=75.0):
    """전신(+외부 중량) CoM.

    load: [{"mass_kg": 60, "pos": [x,y,z]}, ...]  — 바벨·덤벨 등. 없으면 맨몸.
    """
    segs = segment_coms(P, hands=hands, feet=feet, head_top=head_top)
    m_body = float(body_mass_kg)
    acc = np.zeros(3)
    m_tot = 0.0
    for w, p in segs.values():
        acc += (w * m_body) * p
        m_tot += w * m_body
    for ld in (load or []):
        m = float(ld.get("mass_kg", 0.0))
        acc += m * _v(ld["pos"])
        m_tot += m
    return acc / max(m_tot, 1e-9), segs, m_tot


# ---------------------------------------------------------------- 외부 부하 합성 CoM
def composite_com(P, load=None, hands=None, feet=None, head_top=None, body_mass_kg=75.0):
    """인체 + 외부 중량(바벨 등) **합성 CoM**. 맨몸 CoM 도 같이 돌려준다.

    바벨을 든 자세에서는 몸만의 CoM 으로 판정하면 틀린다 — 60 kg 바가 손에 걸리면
    합성 CoM 이 10~30 mm 앞으로 당겨지고, 그만큼 지지면 여유가 줄어든다.
    """
    c_body, segs, m_body = total_com(P, hands=hands, feet=feet, head_top=head_top,
                                    body_mass_kg=body_mass_kg)
    c_all, _segs2, m_all = total_com(P, hands=hands, feet=feet, head_top=head_top,
                                    load=load, body_mass_kg=body_mass_kg)
    return dict(com=c_all, com_body=c_body, mass_kg=m_all, body_mass_kg=m_body,
                load_mass_kg=m_all - m_body, segs=segs,
                ap_mm=ap_of(c_all) * 1000.0, body_ap_mm=ap_of(c_body) * 1000.0,
                shift_mm=(ap_of(c_all) - ap_of(c_body)) * 1000.0)


def bar_alignment(P, com, bar, side="Left", shoulder_offset_mm=None, midfoot_from="foot"):
    """합성 CoM 투영 vs **바 수직선** · **중족부** (데드리프트 셋업의 두 기준).

    com: 합성 CoM(월드 m) — composite_com()["com"]
    bar: equipment.Barbell (또는 .axis() 를 가진 어떤 기구)
    """
    c = _v(com)
    a = bar.axis() if hasattr(bar, "axis") else bar
    y_bar = float(a["point"][1])
    z_bar = float(a["point"][2])
    ap_bar = -y_bar * 1000.0
    ankle = _v(P[f"{side}Foot"])
    toe = _v(P[f"{side}ToeBase"])
    y_mid = 0.5 * (float(ankle[1]) + float(toe[1]))
    ap_mid = -y_mid * 1000.0
    sh = _v(P[f"{side}Arm"])
    ap_sh = -float(sh[1]) * 1000.0
    return dict(com_ap_mm=round(ap_of(c) * 1000.0, 1), bar_ap_mm=round(ap_bar, 1),
                midfoot_ap_mm=round(ap_mid, 1),
                com_to_bar_mm=round(ap_of(c) * 1000.0 - ap_bar, 1),
                com_to_midfoot_mm=round(ap_of(c) * 1000.0 - ap_mid, 1),
                shoulder_over_bar_mm=round(ap_sh - ap_bar, 1),
                shoulder_z_mm=round(float(sh[2]) * 1000.0, 1), bar_z_mm=round(z_bar * 1000.0, 1),
                shoulder_above_bar_mm=round((float(sh[2]) - z_bar) * 1000.0, 1))


# ---------------------------------------------------------------- 지지면(볼록 껍질)
def convex_hull_2d(pts):
    """Andrew monotone chain. pts: Nx2 → 껍질 정점(반시계)."""
    P = sorted({(round(float(x), 6), round(float(y), 6)) for x, y in pts})
    if len(P) <= 2:
        return [np.array(p) for p in P]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in P:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(P):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return [np.array(v) for v in lower[:-1] + upper[:-1]]


def poly_area(poly):
    if len(poly) < 3:
        return 0.0
    A = 0.0
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        A += x1 * y2 - x2 * y1
    return abs(A) * 0.5


def poly_signed_distance(px, py, poly):
    """껍질 내부면 +, 외부면 − 인 최단거리(m)."""
    if len(poly) < 3:
        return -1.0
    # 껍질이 반시계라고 가정하고 각 에지의 안쪽 거리 최솟값
    d = 1e9
    n = len(poly)
    inside = True
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        ex, ey = bx - ax, by - ay
        L = math.hypot(ex, ey)
        if L < 1e-9:
            continue
        # 점의 좌측/우측
        cr = ex * (py - ay) - ey * (px - ax)
        if cr < 0:
            inside = False
        d = min(d, abs(cr) / L)
    return d if inside else -d


def support_polygon(groups):
    """groups: {name: Nx3 접지점} → 지지면 정보(껍질, 면적, AP/좌우 범위, 패치별 구간)."""
    allpts, patches = [], {}
    for name, pts in groups.items():
        A = np.asarray(pts, float)
        if not len(A):
            continue
        allpts.append(A[:, :2])
        patches[name] = dict(
            n=int(len(A)),
            ap_mm=[round(float(-A[:, 1].max()) * 1000, 1), round(float(-A[:, 1].min()) * 1000, 1)],
            ap_center_mm=round(float(-0.5 * (A[:, 1].min() + A[:, 1].max())) * 1000, 1),  # 기하 중앙
            ap_mean_mm=round(float(-A[:, 1].mean()) * 1000, 1),                        # 정점 밀도 평균
            x_mm=[round(float(A[:, 0].min()) * 1000, 1), round(float(A[:, 0].max()) * 1000, 1)],
            z_mm=round(float(np.percentile(A[:, 2], 98)) * 1000, 1),
        )
    if not allpts:
        raise ValueError("접지점이 없다 — contact patches 를 확인하라")
    XY = np.vstack(allpts)
    hull = convex_hull_2d(XY)
    ap = -XY[:, 1]
    return dict(
        hull=[[round(float(x), 4), round(float(y), 4)] for x, y in hull],
        area_cm2=round(poly_area(hull) * 1e4, 1),
        ap_mm=[round(float(ap.min()) * 1000, 1), round(float(ap.max()) * 1000, 1)],
        ap_center_mm=round(float(0.5 * (ap.min() + ap.max())) * 1000, 1),
        x_mm=[round(float(XY[:, 0].min()) * 1000, 1), round(float(XY[:, 0].max()) * 1000, 1)],
        n=int(len(XY)),
        patches=patches,
    )


# ---------------------------------------------------------------- 판정
def _check(name, value, ok, limit, unit="mm"):
    v = value
    if isinstance(v, (int, float)) or hasattr(v, "__float__"):
        try:
            v = round(float(v), 1)
        except Exception:
            pass
    return dict(name=name, value=v, limit=limit, unit=unit, ok=bool(ok))


def evaluate(P, groups, mode="dual_foot", *, load=None, hands=None, feet=None, head_top=None,
             reference=None, ap_tolerance_mm=20.0, min_margin_mm=0.0, body_mass_kg=75.0,
             require_ap_cover=None, extra=None):
    """동작 유형별 지지면으로 CoM 수직 투영을 판정한다.

    P        : 관절 좌표 dict (m).  Left/Right + Hips/neck/Head/UpLeg/Leg/Foot/ToeBase/Arm/ForeArm/Hand
    groups   : {접지 패치 이름: Nx3 접지점(m)}  — 이름 규약은 SUPPORT_MODES 참고
    mode     : support_mode (SUPPORT_MODES 키 또는 임의 문자열: groups 를 그대로 쓴다)
    reference: 오프셋 기준 패치 이름. "all"(지지면 전체), 패치 이름, 또는 "mid_foot" / "ball_center"
    ap_tolerance_mm : 기준점 대비 허용 오프셋
    min_margin_mm   : 지지면 경계까지 최소 여유
    load     : 외부 중량 [{"mass_kg":..,"pos":[..]}]
    """
    cfg = SUPPORT_MODES.get(mode, dict(desc=mode, groups=list(groups), require_ap_cover=False,
                                       default_reference="all"))
    if require_ap_cover is None:
        require_ap_cover = cfg.get("require_ap_cover", False)

    c, segs, m_tot = total_com(P, hands=hands, feet=feet, head_top=head_top, load=load,
                               body_mass_kg=body_mass_kg)
    sup = support_polygon(groups)
    hull = [np.array(p) for p in sup["hull"]]
    com_ap = ap_of(c) * 1000.0
    com_x = float(c[0]) * 1000.0

    margin = float(poly_signed_distance(com_x / 1000.0, -com_ap / 1000.0, hull) * 1000.0)
    inside = bool(margin >= 0.0)

    # 기준점
    ref = reference or cfg.get("default_reference", "all")
    ref_ap = None
    if ref == "all":
        ref_ap = sup["ap_center_mm"]
    elif ref == "mid_foot" and "left_foot" in sup["patches"]:
        ref_ap = sup["patches"]["left_foot"]["ap_center_mm"]
    elif ref == "ball_center" and "left_forefoot" in sup["patches"]:
        ref_ap = sup["patches"]["left_forefoot"]["ap_center_mm"]
    elif ref in sup["patches"]:
        ref_ap = sup["patches"][ref]["ap_center_mm"]
    if ref_ap is None:
        ref_ap = sup["ap_center_mm"]

    checks = [
        _check("CoM 지지면 내부", margin, inside, ">= 0", "mm"),
        _check("지지면 경계 여유", margin, margin >= min_margin_mm, f">= {min_margin_mm}", "mm"),
        _check(f"CoM 오프셋(기준 {ref})", com_ap - ref_ap, abs(com_ap - ref_ap) <= ap_tolerance_mm,
               f"±{ap_tolerance_mm}", "mm"),
    ]
    if require_ap_cover:
        for name, p in sup["patches"].items():
            lo = min(p["ap_mm"])
            hi = max(p["ap_mm"])
            ok = bool(lo <= com_ap <= hi)
            checks.append(_check(f"{name} 접지면 위", 0.0, ok, f"[{lo:.0f},{hi:.0f}]", "mm"))
    for e in (extra or []):
        checks.append(e)

    verdict = "PASS" if all(c_["ok"] for c_ in checks) else "FAIL"
    return dict(
        mode=mode, mode_desc=cfg.get("desc", mode),
        com_mm=[round(float(c[0]) * 1000, 1), round(float(c[1]) * 1000, 1), round(float(c[2]) * 1000, 1)],
        com_ap_mm=round(com_ap, 1), com_x_mm=round(com_x, 1),
        support=sup,
        reference=ref, reference_ap_mm=ref_ap,
        offset_mm=round(com_ap - ref_ap, 1),
        margin_mm=round(margin, 1),
        inside=inside,
        mass_kg=round(m_tot, 2),
        load=load or [],
        segments={k: [round(float(x) * 1000, 1) for x in p] for k, (w, p) in segs.items()},
        mass_pct={k: round(100 * w, 2) for k, (w, p) in segs.items()},
        checks=checks, verdict=verdict,
    )


def summary_line(res):
    return (f"[{res['mode']}] CoM {res['com_ap_mm']:+.1f}mm (기준 {res['reference']} "
            f"{res['reference_ap_mm']:.1f}) offset {res['offset_mm']:+.1f}mm "
            f"margin {res['margin_mm']:+.1f}mm → {res['verdict']}")


# ---------------------------------------------------------------- 누운 자세: 5점 접지
def _q_apply(q, v):
    """쿼터니언(x,y,z,w) 회전 — pose_bl 을 import 하지 않으려고 여기 둔다."""
    x, y, z, w = [float(t) for t in q]
    u = np.array([x, y, z])
    v = np.asarray(v, float)
    return v * (1 - 2 * (u @ u)) + 2 * u * (u @ v) + 2 * w * np.cross(u, v)


def bench_contact_points(pos, D, offsets=None, pad_z=0.45, floor_z=0.0, soles=None,
                         sole_offset_mm=None):
    """누운 자세의 **5점 접지**(머리·상배부·둔근·좌발·우발) 접촉점과 접지면까지 거리.

    pos      : 관절 좌표(월드 m). 누운 자세(FK 결과)를 그대로 준다.
    D        : 본별 절대 회전(pose_v4 규약) — 접점 오프셋을 그 본의 회전으로 돌린다.
    soles    : {"Left": Nx3, "Right": Nx3} 발바닥 후보 점(없으면 발목 머리로 대신한다).
    반환 gaps_mm 은 **+ = 떠 있음, 0 = 접지, − = 파묻힘**.

    벤치프레스에서 결함은 "둔근이 뜬다"이고, 동시에 발이 뜨는 경우도 같이 잡아야 한다
    (발이 뜨면 다리 드라이브가 끊긴다) → 다섯 점을 한 번에 돌려준다.
    """
    off = dict(BENCH_CONTACT_OFFSETS)
    off.update(offsets or {})
    P = {k: np.asarray(v, float) for k, v in pos.items()}
    anchors = {
        "head": P["Head"],
        "upper_back": (1.0 - BENCH_UPPER_BACK_MIX) * P["Spine01"] + BENCH_UPPER_BACK_MIX * P["Spine"],
        "glute": 0.5 * (P["LeftUpLeg"] + P["RightUpLeg"]),
    }
    pts, gaps = {}, {}
    for name in ("head", "upper_back", "glute"):
        b = BENCH_CONTACT_BONES[name]
        q = D.get(b)
        o = np.asarray(off[name], float)
        pts[name] = anchors[name] + (_q_apply(q, o) if q is not None else o)
        gaps[name] = round((float(pts[name][2]) - float(pad_z)) * 1000.0, 1)
    for side in ("Left", "Right"):
        key = f"{side.lower()}_foot"
        pts_sole = np.asarray(soles[side], float) if (soles and side in soles) else \
            np.array([P[f"{side}Foot"]], float)
        lo = pts_sole[int(np.argmin(pts_sole[:, 2]))]
        pts[key] = lo
        off_f = SOLE_MESH_OFFSET_MM if sole_offset_mm is None else float(sole_offset_mm)
        gaps[key] = round((float(lo[2]) - float(floor_z)) * 1000.0 + off_f, 1)
    body = [gaps[k] for k in ("head", "upper_back", "glute")]
    feet = [gaps["left_foot"], gaps["right_foot"]]
    return dict(points={k: [round(float(x), 4) for x in v] for k, v in pts.items()},
                gaps_mm=gaps,
                bench_contact_mm=max(body),          # 몸통에서 가장 뜬 점(=5점 접지의 결함 크기)
                foot_contact_mm=max(feet),
                n_in_contact=int(sum(1 for g in gaps.values() if abs(g) <= 3.0)),
                offsets=off, pad_z_m=float(pad_z), floor_z_m=float(floor_z))


def bench_checks(contacts, limits=None, name_prefix=""):
    """5점 접지 수치 → QC 항목(`qc.evaluate(extra=…)` 에 그대로 넣는다).

    bench_contact_mm : 몸통 세 점(머리·상배부·둔근) 중 **가장 뜬** 거리. 0 = 다 닿음.
    """
    lim = dict(contact_tol_mm=3.0, float_fail_mm=25.0, depth_fail_mm=-6.0, points_min=5)
    lim.update(limits or {})
    out = []
    g = contacts["gaps_mm"]

    def add(name, value, limit, level, ok, group="벤치 접지", unit="mm"):
        out.append(dict(name=name_prefix + name, value=round(float(value), 1), limit=limit,
                        level=level, ok=bool(ok), group=group, unit=unit))

    bc = contacts["bench_contact_mm"]
    if bc < lim["depth_fail_mm"]:
        lv = "FAIL"
    elif bc > lim["float_fail_mm"]:
        lv = "FAIL"
    elif bc > lim["contact_tol_mm"]:
        lv = "WARN"
    else:
        lv = "PASS"
    add("벤치 접촉 5점(bench_contact_mm)", bc, f"≤{lim['contact_tol_mm']:g}", lv,
        lv == "PASS")
    for key in ("head", "upper_back", "glute", "left_foot", "right_foot"):
        v = g[key]
        tol = lim["contact_tol_mm"]
        lv2 = "PASS" if abs(v) <= tol else ("WARN" if abs(v) <= 2 * tol else "FAIL")
        add(f"{BENCH_CONTACT_KO[key]} 접지", v, f"±{tol:g}", lv2, lv2 == "PASS")
    n = contacts["n_in_contact"]
    lv3 = "PASS" if n >= lim["points_min"] else ("WARN" if n == lim["points_min"] - 1 else "FAIL")
    add("5점 접지 수", n, f"= {lim['points_min']}", lv3, lv3 == "PASS", unit="/5")
    return out


# ---------------------------------------------------------------- 자체 시험(모드 일반성)
def _rig_pose(hip=0.0, knee=0.0, torso=0.0, arm=0.0, elbow=0.0):
    """pose_v4 와 같은 규약으로 관절 좌표를 합성한다(치수는 마네킹 실측 근사).

    hip  = 넙다리가 수직에서 앞으로 기운 각
    knee = 180 - 무릎굴곡
    knee→ankle 벡터의 앞기울기 = hip + knee - 180  (음수 = 무릎이 발목보다 앞)
    """
    L1, L2, LT = 0.42, 0.42, 0.50
    d = lambda a, L: np.array([0.0, -math.sin(math.radians(a)), -math.cos(math.radians(a))]) * L
    hipj = np.array([0.0, 0.0, 1.0])
    knee_j = hipj + d(hip, L1)
    shin = hip + knee - 180.0
    ankle = knee_j + d(shin, L2)
    neck = hipj + np.array([0.0, -math.sin(math.radians(torso)) * LT, math.cos(math.radians(torso)) * LT])
    P = {"Hips": hipj, "neck": neck,
         "Head": neck + np.array([0, -math.sin(math.radians(torso)) * 0.10, 0.14])}
    for s, sg in (("Left", 1), ("Right", -1)):
        P[f"{s}Shoulder"] = neck + np.array([sg * 0.06, 0, -0.03])
        P[f"{s}Arm"] = P[f"{s}Shoulder"] + np.array([sg * 0.04, 0, 0])
        P[f"{s}ForeArm"] = P[f"{s}Arm"] + d(arm, 0.28)
        P[f"{s}Hand"] = P[f"{s}ForeArm"] + d(arm + elbow, 0.26)
        P[f"{s}UpLeg"] = hipj + np.array([sg * 0.09, 0, 0])
        P[f"{s}Leg"] = P[f"{s}UpLeg"] + d(hip, L1)
        P[f"{s}Foot"] = P[f"{s}Leg"] + d(shin, L2)
        P[f"{s}ToeBase"] = P[f"{s}Foot"] + np.array([0, -0.12, -0.04])
    return P


def _sole(ankle, x=0.09, heel_back=0.11, toe_fwd=0.137, n=7, z=0.0):
    """발목 좌표로부터 평발 접지면(뒤꿈치~발끝)을 만든다."""
    ys = np.linspace(ankle[1] + heel_back, ankle[1] - toe_fwd, n)
    return [(x, float(y), z) for y in ys]


def _forefoot(ankle, x=0.09, ball_back=0.01, toe_fwd=0.12, n=6, z=0.0):
    """발목 좌표로부터 뒤꿈치를 든 접지면(발볼~발끝, 지지면이 좁다)."""
    ys = np.linspace(ankle[1] + ball_back, ankle[1] - toe_fwd, n)
    return [(x, float(y), z) for y in ys]


def selftest():
    ok = True

    # 공통 유틸 검사
    sq = [np.array([0, 0]), np.array([1, 0]), np.array([1, 1]), np.array([0, 1])]
    assert abs(poly_area(sq) - 1.0) < 1e-9
    assert poly_signed_distance(0.5, 0.5, sq) > 0
    assert poly_signed_distance(1.4, 0.5, sq) < 0

    # 1) 서기(dual_foot) — 발을 관절 위치 그대로 놓으면 지지면 안
    Ps = _rig_pose(torso=3, arm=5)
    gl = dict(left_foot=_sole(Ps["LeftFoot"]), right_foot=_sole(Ps["RightFoot"], x=-0.09))
    r1 = evaluate(Ps, gl, mode="dual_foot", reference="left_foot", ap_tolerance_mm=60)
    print(" selftest 1  서기:", summary_line(r1))
    ok &= r1["verdict"] == "PASS"

    # 2) v6 스쿼트 B(평발) — 같은 규약으로 세운 자세가 지지면 안에 들어와야 한다
    Psq = _rig_pose(hip=88, knee=59, torso=40)   # shin = 88+59-180 = -33 → 무릎이 33° 앞
    gsq = dict(left_foot=_sole(Psq["LeftFoot"]), right_foot=_sole(Psq["RightFoot"], x=-0.09))
    r2 = evaluate(Psq, gsq, mode="dual_foot", reference="left_foot", ap_tolerance_mm=40)
    print(" selftest 2  스쿼트 B(평발):", summary_line(r2))
    ok &= r2["verdict"] == "PASS"

    # 3) 같은 깊이에서 뒤꿈치를 들면(forefoot) — 접지면이 좁아지고 CoM 이 발볼 위인지
    Psa = _rig_pose(hip=88, knee=52, torso=42)     # 무릎이 40° 앞 + 몸통 42° (heel lift 보상)
    gff = dict(left_forefoot=_forefoot(Psa["LeftFoot"]), right_forefoot=_forefoot(Psa["RightFoot"], x=-0.09))
    r3 = evaluate(Psa, gff, mode="forefoot", reference="ball_center", ap_tolerance_mm=30)
    print(" selftest 3  스쿼트 A(뒤꿈치 들림):", summary_line(r3))
    ok &= r3["verdict"] == "PASS"

    # 4) rev.5 의 '벽짚기' 자세 — 몸통이 뒤로 서고 다리만 앞으로 → 지지면 밖(FAIL 이어야 정상)
    Pw = _rig_pose(hip=85, knee=55, torso=-12, arm=10)
    gw = dict(left_foot=_sole(Pw["LeftFoot"]), right_foot=_sole(Pw["RightFoot"], x=-0.09))
    r4 = evaluate(Pw, gw, mode="dual_foot", reference="left_foot", ap_tolerance_mm=40)
    print(" selftest 4  rev.5 벽짚기:", summary_line(r4))
    ok &= r4["verdict"] == "FAIL"

    # 5) 플랭크/푸시업(four_point) — 양손+양발 지지
    Pp = _rig_pose(torso=82, arm=30, elbow=0)
    gh = [(0.32, -0.62, 0.0), (0.32, -0.72, 0.0), (0.28, -0.67, 0.0),
          (-0.32, -0.62, 0.0), (-0.32, -0.72, 0.0), (-0.28, -0.67, 0.0)]
    gf = [(0.09, 0.10, 0.0), (0.09, 0.02, 0.0), (-0.09, 0.10, 0.0), (-0.09, 0.02, 0.0)]
    r5 = evaluate(Pp, dict(hands=gh, feet=gf), mode="four_point", ap_tolerance_mm=250)
    print(" selftest 5  푸시업(four_point):", summary_line(r5))
    ok &= r5["verdict"] == "PASS"

    # 6) 런지(split_stance) — 앞발·뒷발 두 접지면
    gsp = dict(front_foot=_sole(Psq["LeftFoot"]),
               rear_foot=_forefoot(Psq["RightFoot"], x=-0.09))
    r6 = evaluate(Psq, gsp, mode="split_stance", ap_tolerance_mm=120)
    print(" selftest 6  런지(split_stance):", summary_line(r6))

    # 7) 외부 중량(데드리프트 60kg) — 바벨이 CoM 을 앞으로 당긴다
    bar = [{"mass_kg": 60.0, "pos": [0.0, -0.05, 0.24]}]
    r7a = evaluate(Ps, gl, mode="dual_foot", reference="left_foot", ap_tolerance_mm=60)
    r7 = evaluate(Ps, gl, mode="dual_foot", reference="left_foot", ap_tolerance_mm=60, load=bar)
    print(f" selftest 7  중량: 맨몸 {r7a['offset_mm']:+.1f}mm → 60kg {r7['offset_mm']:+.1f}mm")
    ok &= (r7["offset_mm"] - r7a["offset_mm"]) > 10.0

    print("SELFTEST", "OK" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    selftest()
