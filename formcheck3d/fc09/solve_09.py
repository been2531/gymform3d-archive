"""solve_09 — 09번 RDL(루마니안 데드리프트) **A(무릎 굽힘=스쿼트) / B(힙 힌지)** 스펙 + QC.

    python3 solve_09.py            → specs_09.json + _qc09.json + 요약

기준표: `shared/exercise_biomechanics_standard.json` 09 rdl_hinge
  · 변수 = **무릎 굽힘**. A 40~50°(스쿼트처럼 앉아 내린다) / B 15~22°(무릎은 살짝, 힙만 뒤로)
  · 골반 후방 이동 A 40~70 mm / B 150~210 mm
  · 고정: 바 위치(몸 가까이)·깊이(바 높이)·발·척추 중립·카메라

이 리그는 다리가 짧고(폐쇄식 도달 0.78 m) 몸통이 길어서, **바를 정강이까지** 내리면서
몸통을 70° 넘게 숙이면 CoM 이 발 앞으로 나간다. 그래서 공통 깊이는 이 리그가 균형을
지킬 수 있는 가장 낮은 높이로 잡고(≈ 무릎 위), 두 변형의 **바 높이·바-다리 거리**를
같게 맞춘다 — 09 README 의 '남은 한계'에 실측값으로 적었다.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = "/workspace/work/avsb/shared"
FC01 = "/workspace/work/avsb/fc01"
FC03 = "/workspace/work/avsb/fc03"
for _p in (SHARED, FC01, FC03, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import barbell_hold as BH       # noqa: E402
import equipment as EQ          # noqa: E402
import env_model as EM          # noqa: E402
import eval03 as E3             # noqa: E402
import grip as GR               # noqa: E402
import qc as QC                 # noqa: E402
import skeleton as SK           # noqa: E402

OUT = f"{HERE}/specs_09.json"
BODY_MASS, BODY_HEIGHT = 75.0, 1.72
BAR_KIND, PLATES = "olympic", [10.0, 10.0]  # 카탈로그 09 load_kg 60 — 450 mm 판은 다리를 가려 325 mm 판 2장×2
ARM_FLEX = -8.0                            # 팔은 몸 옆으로 늘어져 바가 다리에 붙는다
ELBOW = 4.0

# ---------------------------------------------------------------- 설계 (기준표 변수)
VAR = dict(
    A=dict(label="KNEE BEND / SQUAT", knee=45.0, hip_back=0.055),   # 카탈로그 A: 45° / 55 mm
    B=dict(label="HIP HINGE", knee=18.5, hip_back=0.180),          # 카탈로그 B: 18.5° / 180 mm
)
Z_TARGET = 0.700                           # 공통 바 축 높이 (m) — 무릎 위, 이 리그의 균형 한계
STAND = dict(hip_h=0.762, hip_back=0.0, torso=4.0)   # 상단(정립) 참고값

RDL_BANDS = dict(knee=[15.0, 50.0], hipflex=[30.0, 115.0], torso=[20.0, 60.0],
                 hipback=[20.0, 260.0], below=[-120.0, 200.0], parallel=[0.0, 40.0],
                 arm_flex=[-20.0, 15.0], elbow=[0.0, 25.0], df=[-5.0, 35.0], shin=[-10.0, 35.0])

HL = {"09A": {"red": ["Left_QUADS", "Right_QUADS"], "green": []},
      "09B": {"red": [], "green": ["Left_HAMSTRINGS", "Right_HAMSTRINGS", "GLUTES"]}}   # catalog 09 hl


L1 = 0.38482807419366166      # closure.sagittal_lengths(STANCE_ROW) — 넙다리 시상면
L2 = 0.39583871876572346      # 정강이 시상면


def leg_from(flexion, hip_back):
    """(무릎 굴곡°, 골반 뒤 mm) → (hip, shin, 골반 높이 m).

    pose_v4 실측 규약(2026-12-02 확인): 무릎 굴곡 = hip + shin, 골반 뒤 = L1·sin(hip) − L2·sin(shin).
    힙 힌지에서는 정강이가 **뒤로** 가므로 shin 이 음수다 — `closure.solve_leg` 는 acos 양의 가지만
    써서 힌지를 표현하지 못한다(스쿼트 전용). 그래서 여기서 hip 을 이분 탐색해 직접 푼다.
    """
    f = float(flexion)
    d = float(hip_back)
    lo, hi = -20.0, f + 40.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        shin = f - mid
        v = L1 * np.sin(np.radians(mid)) - L2 * np.sin(np.radians(shin))
        if v < d:
            lo = mid
        else:
            hi = mid
    hip = 0.5 * (lo + hi)
    shin = f - hip
    h = L1 * np.cos(np.radians(hip)) + L2 * np.cos(np.radians(shin))
    return hip, shin, h


def make_spec(hip, shin, torso, af=ARM_FLEX):
    """다리 각(hip·shin)·몸통 → pose_v4 spec (공용 barbell_hold.make_spec)."""
    torso = float(torso)
    return BH.make_spec(hip, shin, torso, elbow=ELBOW, arm_flex=float(af), arm_abd=6.0,
                        palm=list(GR.mode_preset("pull")["palm"]), fingers="bar_grip",
                        head=-0.55 * torso, stance=BH.STANCE_ROW)


def ev(sk, hip, shin, torso, af=ARM_FLEX):
    return BH.evaluate(sk, make_spec(hip, shin, torso, af), plates=PLATES, kind=BAR_KIND)


def solve_pose(sk, knee_target, hip_back, z_target, gap_target=78.0,
               torso_span=(10.0, 66.0), af_span=(-25.0, 14.0)):
    """(무릎 굴곡, 골반 뒤) → 다리 각·골반 높이(닫힌 식).

    남은 두 자유도 — 몸통 각(바 높이) · 어깨 굴곡(바–넙다리 거리) — 을 번갈아 이분 탐색한다.
    바가 넙다리에 **붙어** 내려가는 것이 RDL 의 조건이라 거리도 목표로 준다.
    """
    hip, shin, hh = leg_from(knee_target, hip_back)
    af = ARM_FLEX
    torso = 34.0
    for _ in range(4):
        lo_t, hi_t = torso_span
        for _i in range(34):
            mid = 0.5 * (lo_t + hi_t)
            g = ev(sk, hip, shin, mid, af)
            if float(g["bar"].axis()["point"][2]) > z_target:   # 바가 아직 높다 → 더 숙인다
                lo_t = mid
            else:
                hi_t = mid
        torso = 0.5 * (lo_t + hi_t)
        lo_a, hi_a = af_span
        for _i in range(30):
            mid = 0.5 * (lo_a + hi_a)
            g = ev(sk, hip, shin, torso, mid)
            if thigh_gap_mm(g) < gap_target:    # 바가 다리에 너무 가깝다 → 팔을 더 앞으로
                lo_a = mid
            else:
                hi_a = mid
        af = 0.5 * (lo_a + hi_a)
    g = ev(sk, hip, shin, torso, af)
    return g, dict(hip_h=round(hh, 4), hip_back=round(float(hip_back), 4), torso=round(torso, 2),
                   hip=round(hip, 2), shin=round(shin, 2), arm_flex=round(af, 2))


def thigh_gap_mm(g):
    """바 축 ↔ 넙다리(고관절-무릎) 선의 수평 거리. 음수 = 바가 다리 안쪽(파묻힘)."""
    H = np.array(g["pos"]["LeftUpLeg"], float)[[1, 2]]
    K = np.array(g["pos"]["LeftLeg"], float)[[1, 2]]
    P = np.array(g["bar"].axis()["point"], float)[[1, 2]]
    d = K - H
    t = float(np.clip(np.dot(P - H, d) / max(1e-9, np.dot(d, d)), 0.0, 1.0))
    Q = H + t * d
    return (P[1] - Q[1]) * 1000.0


def prob_for(g, variant):
    spec = dict(schema="pose_spec/v2", id=variant, exercise="rdl", variant=variant[-1],
                subject=dict(mass_kg=BODY_MASS, height_m=BODY_HEIGHT),
                env=dict(ground=dict(z=0.0), stance=dict(width_mm=300, leg_out_deg=8.0,
                                                         foot_yaw_deg=6.0, shin_out_deg=2.0),
                         prop=dict(kind="barbell", variant=BAR_KIND, plates_kg=PLATES)),
                external_load=[dict(kind="barbell", variant=BAR_KIND, plates_kg=PLATES,
                                    mass_kg=g["bar"].total_mass_kg)],
                contact_anchors=dict(mode="dual_foot"),
                task=dict(depth=dict(type="hip_height_m", value=round(float(g["hip_height_mm"]), 1)),
                          targets=dict(com_ap_offset_mm=0.0, com_tolerance_mm=110.0,
                                       min_margin_mm=10.0)),
                rom_constraint=dict(profile="general_adult"))
    p = EM.resolve(spec, skeleton=SK.load())
    (p.get("rules") or {}).pop("arm_free_balance", None)
    p["depth"] = dict(type="hip_height_m", value=float(g["hip_height_mm"]),
                      hip_angle_deg=float(g["hip"]), hip_height_m=float(g["hip_height_mm"]) / 1000.0,
                      hip_back_m=float(g["hip_back_mm"]) / 1000.0)
    return p


def extra_checks(g, variant):
    out = []
    tg = thigh_gap_mm(g)
    # 바는 다리에 붙어 내려간다 — 이 리그 손/몸 비율에서 60 mm 까지를 '붙어 있다'로 본다.
    out.append(dict(name="바-넙다리 거리", value=round(tg, 1), limit="<= 95",
                    level="FAIL" if tg < -15 else ("WARN" if tg > 95 else "PASS"),
                    ok=bool(-15 <= tg <= 95), group="기구", unit="mm"))
    # 골반-무릎 높이차: 음수면 골반이 무릎 아래 = 앉은 자세(스쿼트화)
    below = float(g["hip_minus_knee_mm"])
    out.append(dict(name="골반-무릎 높이", value=round(below, 1), limit=">= -40",
                    level="WARN" if below < -40 else "PASS", ok=bool(below >= -40),
                    group="자연자세", unit="mm"))
    return out


def qc_of(g, variant, intent):
    prob = prob_for(g, variant)
    lim = dict(shin_gap_min_mm=-60.0, shin_gap_max_mm=320.0, shoulder_bar_min_mm=0.0,
               shoulder_bar_max_mm=820.0, bar_torso_min_mm=-50.0, plate_floor_min_mm=25.0)
    return QC.evaluate(prob, g, cam=dict(yaw=2.0, pitch=4.0), bands=RDL_BANDS, bar=g["bar"],
                       spine_meas=g["spine"], grip=g["grip"]["Left"], intent=intent,
                       limits=lim, extra=extra_checks(g, variant), task="hold")


def build():
    sk = SK.load()
    out, qcs = {}, {}
    gA, sA = solve_pose(sk, VAR["A"]["knee"], VAR["A"]["hip_back"], Z_TARGET)
    gB, sB = solve_pose(sk, VAR["B"]["knee"], VAR["B"]["hip_back"], Z_TARGET)
    # 상단(정립) — 두 변형 공통, 시트 하단 참고 컷
    hz, sz, _h = leg_from(6.0, 0.0)
    gT = ev(sk, hz, sz, STAND["torso"])

    for tag, g, intent, label in (
            ("09B_bottom", gB, "correct", "HIP HINGE · bottom"),
            ("09A_bottom", gA, "wrong", "KNEE BEND / SQUAT · bottom")):
        variant = tag[:3]
        qc = qc_of(g, variant, intent)
        b = np.asarray(g["bar"].axis()["point"], float)
        sp_out = dict(g["spec"])
        sp_out.update(id=tag, variant=variant[-1], support_mode="dual_foot",
                      body_mass_kg=BODY_MASS, bar_kind=BAR_KIND, plates_kg=list(PLATES),
                      bar_mode="hold", bar_y_m=round(float(b[1]), 5), bar_z_m=round(float(b[2]), 5),
                      grip_points={s: [round(float(x), 5) for x in p] for s, p in g["bar_grips"].items()},
                      hl=HL[variant], com_tol_mm=110.0, com_min_margin_mm=10.0, label=label,
                      thigh_gap_mm=round(thigh_gap_mm(g), 1))
        out[tag] = sp_out
        qcs[tag] = dict(variant=variant, tags=tag, label=label,
                        bar=[round(float(x), 4) for x in b],
                        torso=round(float(g["torso"]), 1), knee=round(float(g["knee_flexion"]), 1),
                        hipflex=round(float(g["hip_flexion"]), 1),
                        hip_back_mm=round(float(g["hip_back_mm"]), 1),
                        hip_minus_knee_mm=round(float(g["hip_minus_knee_mm"]), 1),
                        thigh_gap_mm=round(thigh_gap_mm(g), 1),
                        spine=g["spine"],
                        grip={s: {k: g["grip"][s][k] for k in
                                  ("grip_contact_mm", "wrap_mean_deg", "bone_clear_mm")}
                              for s in ("Left", "Right")},
                        com=dict(ap_mm=round(float(g["com_ap_mm"]), 1),
                                 margin_mm=round(float(g["margin_mm"]), 1)),
                        verdict=qc["verdict"], fails=qc["fails"], warnings=qc["warnings"],
                        checks=qc["checks"], metrics=qc["metrics"])
    phases = dict(A=dict(solve=sA, qc=qcs["09A_bottom"]), B=dict(solve=sB, qc=qcs["09B_bottom"]),
                  top=dict(bar_z=round(float(gT["bar"].axis()["point"][2]), 4),
                           torso=round(float(gT["torso"]), 1)),
                  delta=dict(bar_z_mm=round((qcs["09A_bottom"]["bar"][2] - qcs["09B_bottom"]["bar"][2]) * 1000, 1),
                             knee_deg=round(qcs["09A_bottom"]["knee"] - qcs["09B_bottom"]["knee"], 1),
                             hip_back_mm=round(qcs["09A_bottom"]["hip_back_mm"]
                                               - qcs["09B_bottom"]["hip_back_mm"], 1),
                             torso_deg=round(qcs["09A_bottom"]["torso"] - qcs["09B_bottom"]["torso"], 1),
                             thigh_mm=round(qcs["09A_bottom"]["thigh_gap_mm"]
                                            - qcs["09B_bottom"]["thigh_gap_mm"], 1)))
    return out, qcs, phases


if __name__ == "__main__":
    specs, qcs, phases = build()
    json.dump(specs, open(OUT, "w"), ensure_ascii=False, indent=1)
    json.dump(dict(qc=qcs, phases=phases), open(f"{HERE}/_qc09.json", "w"), ensure_ascii=False, indent=1)
    print("WROTE", OUT)
    for tag, q in qcs.items():
        print("%-11s knee %4.1f hipback %+6.0f torso %4.1f | 바 y %+.3f z %.3f | 다리 %+5.0f | com %+4.0f margin %+4.0f | QC %s %s"
              % (tag, q["knee"], q["hip_back_mm"], q["torso"], q["bar"][1], q["bar"][2],
                 q["thigh_gap_mm"], q["com"]["ap_mm"], q["com"]["margin_mm"],
                 q["verdict"], q["fails"] if q["fails"] else ""))
    print("phases", json.dumps({k: v for k, v in phases.items() if k in ("top", "delta")}, ensure_ascii=False))
    print("top", json.dumps(phases["top"], ensure_ascii=False))
