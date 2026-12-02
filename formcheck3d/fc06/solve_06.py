"""solve_06 — 06번 플랭크(HIP SAG vs STRAIGHT LINE) **v2** 스펙 + 평가 + QC.

    python3 solve_06.py            → specs_06.json + 요약 출력

v2 에서 바뀐 것
  ① 아래팔 접지를 **축 중점(45 mm) → 원뿔 표면**으로 (`balance.ProneGeometry`). v1 은 팔꿈치 살이
     바닥에 36.6 mm 파묻혀 있었다(메시 실측). 이제 몸 높이를 표면이 닿도록 풀고, 그만큼 올라간
     발끝은 root pitch 로 다시 맞춘다.
  ② 손을 **바닥 접지 프리셋**(`grip.ground_preset("floor_flat")`)으로 — 손바닥을 펴고 손가락을
     모아 매트에. v1 은 rest 손(부챗살처럼 벌어진 손가락)이 43 mm 떠 있었다.
  ③ QC 게이트: `qc.prone_checks`(플랭크 4점 엎드림 전용) — B 전 항목 PASS, A 는 **의도 항목만 FAIL**.

A/B 는 골반 정렬(힙 처짐)만 다르다 — 아래팔·발 위치·손·카메라 고정.
"""
import os
# --- 경로 해석: 저장소를 어디에 두어도 동작한다 (FC_OUT · FC_BLEND · BLENDER · FC_XLIBS 로 덮어쓰기)
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)              # formcheck3d/
_OUT = os.environ.get("FC_OUT", "/workspace/downloads")   # 카드·시트 출력 위치
_BLENDER = os.environ.get("BLENDER", "/workspace/tools/blender-4.5.17-linux-x64/blender")
_XLIBS = os.environ.get("FC_XLIBS", "/workspace/tools/lib/usr/lib/x86_64-linux-gnu") + ":"
import json
import sys

import numpy as np

sys.path.insert(0, os.path.join(_ROOT, "shared"))
sys.path.insert(0, os.path.join(_ROOT, "fc01"))

import balance as BAL   # noqa: E402
import grip as GR       # noqa: E402
import pose_bl as PB    # noqa: E402
import qc as QC         # noqa: E402
import skeleton as SK   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{HERE}/specs_06.json"

# ---------------------------------------------------------------- 설계값
GROUND = "floor_flat"
WRIST_TARGET_MM = 45.0     # 손바닥 살(어금니 근육)이 매트에 닿을 때의 손목 관절 높이(메시 실측)
BASE = dict(
    hip=-9.0, shin=9.0, torso=0.0, head=8.0,
    arm_flex=90.0, arm_abd=8.0, elbow=78.0, wrist=-10.0,
    ankle=-45.0, toe=0.0, leg_out=8.0, shin_out=0.0, foot_yaw=5.0,
    root_pitch=80.0, palm=[0.0, -1.0, 0.0], fingers="floor_flat",
    body_mass_kg=75.0, support_mode="four_point",
)

DESIGN = {
    "B": dict(hip=-9.0, shin=9.0, profile="neutral", label="STRAIGHT LINE",
              intent="straight",
              hl={"red": [], "green": ["GLUTES", "CORE", "RECTUS_ABDOMINIS"]}),
    "A": dict(hip=-25.0, shin=25.0, profile="lumbar_extended", label="HIP SAG",
              intent="hip_sag",
              hl={"red": ["ERECTOR_SPINAE", "RECTUS_ABDOMINIS"], "green": []}),
}


def spec(key):
    d = dict(DESIGN[key])
    s = dict(BASE)
    s.update(hip=d["hip"], shin=d["shin"], profile=d["profile"])
    s.update(id=f"06{key}", variant=key, exercise="plank_hold", hl=d["hl"],
             label=d["label"], ground=GROUND)
    return s


def hand_metrics(gr, r, side="Left"):
    """모델 손 접지 수치 — 손목·손 회전은 ProneGeometry 해에서 그대로 꺼낸다."""
    D = r["D"]
    wrist = np.asarray(r["pos"][f"{side}Hand"], float)
    hand_D = np.asarray(D[f"{side}Hand"], float)
    n = PB.q_apply(hand_D, -gr.frame(side)["N"])
    g = GR.ground_metrics(gr, side, wrist, hand_D, n, preset=r["spec"].get("fingers", "floor_flat"),
                          scale=GR.scale_for(0.0) if False else 1.0, floor_z=0.0)
    pm = GR.palm_point_world(gr, side, wrist, hand_D)
    g["palm_point_m"] = [round(float(x), 4) for x in pm]
    g["palm_normal"] = [round(float(x), 4) for x in n / (np.linalg.norm(n) + 1e-12)]
    return g


def measure(r, gr):
    geo = r["_geo"]
    P = r["pos"]
    S = 0.5 * (P["LeftArm"] + P["RightArm"])
    T = 0.5 * (P["LeftToeBase"] + P["RightToeBase"])
    H = 0.5 * (P["LeftUpLeg"] + P["RightUpLeg"])
    a = np.array([S[1], S[2]])
    b = np.array([T[1], T[2]])
    h = np.array([H[1], H[2]])
    u = (b - a) / np.linalg.norm(b - a)
    n = np.array([-u[1], u[0]])
    if n[1] < 0:
        n = -n
    hum = 0.5 * (P["LeftForeArm"] + P["RightForeArm"]) - S
    fore = P["LeftHand"] - P["LeftForeArm"]
    c = r["contacts"]
    hm = hand_metrics(gr, r)
    m = dict(
        body_line_deg=float(r["body_line_deg"]),
        body_line_std=float(geo.body_line_std(pos=P)),
        rest_line_deg=float(geo.rest_body_line_deg()),
        hip_offset_mm=round(float((h - a) @ n) * 1000.0, 1),
        hip_height_mm=float(r["hip_height_mm"]),
        knee_flexion=round(float(r["knee_flexion"]), 1),
        elbow_flexion=round(float(r["elbow_flexion"]), 1),
        shoulder_flexion=round(float(r["shoulder_flexion"]), 1),
        lumbar_flex_deg=round(float(r["spine"]["lumbar_flex_deg"]), 2),
        bow_mm=round(float(r["spine"]["bow_mm"]), 2),
        forearm_up_deg=round(float(np.degrees(np.arcsin((P["LeftHand"][2] - P["LeftForeArm"][2])
                                                       / (np.linalg.norm(fore) + 1e-12)))), 1),
        humerus_vert_deg=round(float(np.degrees(np.arccos(
            abs(hum[2]) / (np.linalg.norm(hum) + 1e-12)))), 1),
        elbow_shoulder_dy_mm=round(float(hum[1]) * 1000.0, 1),
        forearm_surface={k: v for k, v in c["forearm"].items()},
        contacts={k: round(float(v), 1) for k, v in c["gaps_mm"].items()},
        n_in_contact=int(c["n_in_contact"]),
        root_pitch=round(float(r["spec"]["root_pitch"]), 2),
        shoulder_height_mm=round(float(S[2]) * 1000, 1),
        elbow_y_mm=round(float(P["LeftForeArm"][1]) * 1000, 1),
        wrist_z_mm=round(float(P["LeftHand"][2]) * 1000, 1),
        com=dict(ap_mm=round(float(r["com_ap_mm"]), 1), margin_mm=round(float(r["margin_mm"]), 1)),
        hand=hm,
        spine=dict(lumbar_flex_deg=round(float(r["spine"]["lumbar_flex_deg"]), 2),
                   bow_mm=round(float(r["spine"]["bow_mm"]), 2),
                   thoracic_flex_deg=round(float(r["spine"].get("thoracic_flex_deg", 0.0)), 2)),
    )
    return m


def build():
    sk = SK.load()
    gr = GR.HandRig()
    out = {}
    for k in ("B", "A"):
        sp = spec(k)
        # 팔은 **월드**에서 정한다 — 상완 수직(flex=pitch) · 전완 완만한 하향 · 손 수평(손목 0).
        # 손바닥이 매트에 평평하게 놓이면 손목 관절은 손바닥 살 두께(≈33 mm) 높이에 온다.
        # 전완 기울기를 그 높이에 맞추도록 팔꿈치 굽힘을 푼다 → 손바닥 기울기 0°(뒤틀림 없음).
        r = BAL.ProneGeometry(sk).evaluate(sp)
        p = float(r["spec"]["root_pitch"])
        gp = GR.ground_preset(GROUND, root_pitch=p)
        sp = dict(sp, arm_flex=p, elbow=88.0, wrist=gp["wrist"], palm=gp["palm"],
                  fingers=gp["fingers"], hand_roll=gp["hand_roll"],
                  finger_scale=gp["finger_scale"])
        el = 88.0
        for _ in range(9):
            r = BAL.ProneGeometry(sk).evaluate(sp)
            p = float(r["spec"]["root_pitch"])
            wz = float(r["pos"]["LeftHand"][2]) * 1000.0
            err = wz - WRIST_TARGET_MM
            if abs(err) < 0.4:
                break
            el = el - 0.22 * err          # 손목이 높으면 전완을 더 내린다(el 감소)
            el = max(70.0, min(96.0, el))
            gp = GR.ground_preset(GROUND, root_pitch=p)
            sp = dict(sp, arm_flex=p, elbow=el, wrist=gp["wrist"], palm=gp["palm"],
                      fingers=gp["fingers"], hand_roll=gp["hand_roll"],
                      finger_scale=gp["finger_scale"])
        r = BAL.ProneGeometry(sk).evaluate(sp)
        r["_geo"] = BAL.ProneGeometry(sk)
        m = measure(r, gr)
        checks = QC.prone_checks(m, spec=r["spec"], intent=DESIGN[k]["intent"])
        verdict, fails, warns = QC.prone_verdict(checks)
        out[f"06{k}"] = dict(spec=r["spec"], measured=m, qc=dict(verdict=verdict, fails=fails,
                                                                 warnings=warns, checks=checks))
    return out


if __name__ == "__main__":
    res = build()
    json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)
    print("WROTE", OUT)
    for k, v in res.items():
        m = v["measured"]
        q = v["qc"]
        print(f"{k} {v['spec']['label']:14s} pitch {m['root_pitch']:.2f} | 몸통선 {m['body_line_std']:.1f}°"
              f" | 골반 {m['hip_offset_mm']:+.1f} mm / 높이 {m['hip_height_mm']:.0f}"
              f" | 전완 {m['forearm_up_deg']:+.1f}° 팔꿈치 {m['elbow_flexion']:.1f}° 상완 {m['humerus_vert_deg']:.1f}°"
              f" | 접지 {m['n_in_contact']}/4 {m['contacts']}")
        print(f"    손: 바닥 {m['hand']['palm_gap_mm']:+.1f} / 손가락 {m['hand']['finger_gap_mm']:+.1f}"
              f" / 기울기 {m['hand']['palm_tilt_deg']:.1f}° | CoM {m['com']['margin_mm']:.0f}"
              f" | QC {q['verdict']} (FAIL {q['fails']} / WARN {q['warnings']})")
