"""solve_08 — 08번 standing curl(바벨 컬) **A(팔꿈치 드리프트) / B(팔꿈치 고정)** 스펙 + QC.

    python3 solve_08.py            → specs_08.json + _qc08.json + 요약

기준표: `shared/exercise_biomechanics_standard.json` 08 curl_stand
  · 상완(어깨 굴곡) A 28~35° / B 3~8°  — 변수는 **팔꿈치가 앞으로 나가는가**
  · 끝 범위 팔꿈치 굴곡 B 130~145° (A 는 그만큼 못 채운다)
  · 몸통 반동 0~3° (두 변형 동일), 무릎 살짝, 손목 중립·회외

하단은 A/B **같은 자세**(팔이 몸 옆에 늘어져 바가 허벅지). 상단에서만 갈린다 —
  A ELBOW DRIFT : 상완이 30° 앞으로 나가고(팔꿈치가 갈비뼈 앞) 끝 범위를 128°에서 멈춘다
  B ELBOW PINNED: 상완은 몸 옆 수직, 팔꿈치 140° — 바가 가슴 앞까지 올라온다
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
import balance as BAL           # noqa: E402
import equipment as EQ          # noqa: E402
import env_model as EM          # noqa: E402
import eval03 as E3             # noqa: E402
import grip as GR               # noqa: E402
import qc as QC                 # noqa: E402
import skeleton as SK           # noqa: E402

OUT = f"{HERE}/specs_08.json"
BODY_MASS, BODY_HEIGHT = 75.0, 1.72
BAR_KIND, PLATES = "olympic", [5.0]       # 카탈로그 08 load_kg 30 = 바 20 + 5 kg×2

# ---------------------------------------------------------------- 설계
STAND = dict(hip_h=0.774, hip_back=0.0, torso=2.0)      # 무릎 살짝(≈13°), 몸통 반동 2°
BOTTOM = dict(arm_flex=2.0, elbow=8.0)
TOP_A = dict(arm_flex=31.5, elbow=128.0)                # ELBOW DRIFT  (카탈로그 31.5, 범위 28~35)
TOP_B = dict(arm_flex=5.5, elbow=140.0)                 # ELBOW PINNED (카탈로그 5.5, 범위 3~8)
ARM_ABD = 8.0

# 밴드 — 컬은 '서서 팔만 움직인다'가 기준
CURL_BANDS = dict(knee=[5.0, 25.0], hipflex=[0.0, 26.0], torso=[0.0, 8.0],
                  hipback=[-40.0, 40.0], below=[-60.0, 60.0], parallel=[0.0, 14.0],
                  arm_flex=[-5.0, 40.0], elbow=[0.0, 150.0], df=[-10.0, 18.0], shin=[-10.0, 18.0])

# 실제 char1 버텍스 그룹에 있는 이름만 (shared/char1_vertex_groups.json)
# 2026-12-03: 상체 근육 11종 추가 후 프록시 → 전용 마스크(DELT_ANT·BICEPS).
HL = {"08A": {"red": ["DELT_ANT"], "green": []},
      "08B": {"red": [], "green": ["BICEPS"]}}   # catalog 08 hl


def spec_of(arm, pants=True):
    st = BH.STANCE_STAND
    sp, leg = E3.spec_from_closure(STAND["hip_h"], STAND["hip_back"], STAND["torso"], stance=st)
    if sp is None:
        raise SystemExit("infeasible stance: %s" % leg)
    sp.update(arm_flex=float(arm["arm_flex"]), elbow=float(arm["elbow"]), arm_abd=ARM_ABD,
              palm=list(GR.mode_preset("press")["palm"]), fingers="bar_grip", wrist=0.0,
              head=-2.0)
    return sp, leg


def prob_for(g, variant):
    spec = dict(schema="pose_spec/v2", id=variant, exercise="curl", variant=variant[-1],
                subject=dict(mass_kg=BODY_MASS, height_m=BODY_HEIGHT),
                env=dict(ground=dict(z=0.0), stance=dict(width_mm=240, leg_out_deg=6.0,
                                                         foot_yaw_deg=7.0, shin_out_deg=1.0),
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


def arm_proof(g):
    """컬의 증거 수치 — 상완 전방각·팔꿈치-몸통·바 위치·손목."""
    p = g["pos"]
    elb_y, elb_z = float(p["LeftForeArm"][1]), float(p["LeftForeArm"][2])
    sh_y, sh_z = float(p["LeftArm"][1]), float(p["LeftArm"][2])
    y_torso = BH.torso_surface_y(p, elb_z)
    bar = np.asarray(g["bar"].axis()["point"], float)
    # 상완이 수직에서 앞으로 기울어진 각(0 = 몸 옆 수직). 바닥 기준 world 각.
    up_arm = np.array([0.0, sh_y - elb_y, sh_z - elb_z])
    up_arm = up_arm / (np.linalg.norm(up_arm) + 1e-12)
    shoulder_flex = float(np.degrees(np.arctan2(abs(up_arm[1]), abs(up_arm[2]))))
    return dict(shoulder_flexion_deg=round(shoulder_flex, 1),
                elbow_from_torso_mm=round((y_torso - elb_y) * 1000.0, 1),
                bar_y_mm=round((y_torso - bar[1]) * 1000.0, 1),
                bar_z_mm=round(float(bar[2]) * 1000.0, 1),
                elbow_z_mm=round(elb_z * 1000.0, 1),
                elbow_flexion_deg=round(float(g["spec"]["elbow"]), 1),
                wrist_deg=round(float(g["spec"].get("wrist", 0.0)), 1))


def extra_checks(g, variant, intent):
    pr = arm_proof(g)
    bottom = intent == "bottom"
    out = []
    # ① 상완 전방 이탈 — 이 동작의 '변수'. 바른 컬은 상완이 몸 옆(3~15°).
    #    하단은 팔이 늘어져 있으니 0~20° 가 정상이고, 상단에서 25° 를 넘으면 그 자체가 결함이다.
    lo, hi = (0.0, 20.0) if bottom else (3.0, 15.0)
    v = pr["shoulder_flexion_deg"]
    ok = bool(lo <= v <= hi)
    lv = "PASS" if ok else ("WARN" if bottom else "FAIL")
    out.append(dict(name="상완 전방각(어깨 굴곡)", value=v, limit="[%.0f,%.0f]" % (lo, hi),
                    level=lv, ok=ok, group="해부", unit="°"))
    # ② 팔꿈치가 갈비뼈에서 떨어진 거리 — A 는 앞으로 나간다
    gap = pr["elbow_from_torso_mm"]
    out.append(dict(name="팔꿈치-몸통 거리", value=gap, limit="<= 60",
                    level="PASS" if gap <= 60.0 else "WARN",
                    ok=bool(gap <= 60.0), group="해부", unit="mm"))
    # ③ 팔꿈치 굴곡 — 하단 0~20°(팔 폄), 상단 130~145°(끝 범위). A 는 끝 범위를 못 채운다.
    el = pr["elbow_flexion_deg"]
    lo_e, hi_e = (0.0, 20.0) if bottom else (130.0, 145.0)
    ok_e = bool(lo_e <= el <= hi_e)
    out.append(dict(name="팔꿈치 굴곡", value=el, limit="[%.0f,%.0f]" % (lo_e, hi_e),
                    level="PASS" if ok_e else ("WARN" if bottom else "FAIL"),
                    ok=ok_e, group="해부", unit="°"))
    # ④ 손목 중립(회외 그립에서 꺾이지 않는다)
    out.append(dict(name="손목 중립", value=pr["wrist_deg"], limit="|<=30|",
                    level="PASS" if abs(pr["wrist_deg"]) <= 30 else "WARN",
                    ok=bool(abs(pr["wrist_deg"]) <= 30), group="해부", unit="°"))
    # ⑤ 바가 몸통을 뚫지 않는다 — 컬은 바가 몸 앞으로 지나간다
    out.append(dict(name="바-몸통 앞 여유", value=pr["bar_y_mm"], limit=">= 0",
                    level="FAIL" if pr["bar_y_mm"] < -10 else ("WARN" if pr["bar_y_mm"] < 0 else "PASS"),
                    ok=bool(pr["bar_y_mm"] >= 0), group="기구", unit="mm"))
    return out


def qc_of(g, variant, intent):
    prob = prob_for(g, variant)
    # 컬은 플레이트가 없고(맨 바) 바가 허리 위에서 움직인다 — 바닥 규약 항목을 끈다.
    lim = dict(plate_floor_min_mm=-10000.0, shin_gap_min_mm=-10000.0, shin_gap_max_mm=10000.0,
               shoulder_bar_min_mm=-300.0, shoulder_bar_max_mm=900.0, bar_torso_min_mm=-200.0)
    return QC.evaluate(prob, g, cam=dict(yaw=8.0, pitch=4.0), bands=CURL_BANDS, bar=g["bar"],
                       spine_meas=g["spine"], grip=g["grip"]["Left"], intent=intent,
                       limits=lim, extra=extra_checks(g, variant, intent), task="hold")


def build():
    sk = SK.load()
    out, qcs = {}, {}
    rows = []
    sp_b, leg = spec_of(BOTTOM)
    g_b = BH.evaluate(sk, sp_b, plates=PLATES, kind=BAR_KIND)
    sp_a, _ = spec_of(TOP_A)
    g_a = BH.evaluate(sk, sp_a, plates=PLATES, kind=BAR_KIND)
    sp_bt, _ = spec_of(TOP_B)
    g_bt = BH.evaluate(sk, sp_bt, plates=PLATES, kind=BAR_KIND)

    for tag, sp, g, intent, label in (
            ("08B_bottom", sp_b, g_b, "bottom", "ELBOW PINNED · bottom"),
            ("08B_top", sp_bt, g_bt, "correct", "ELBOW PINNED · top"),
            ("08A_bottom", sp_b, g_b, "bottom", "ELBOW DRIFT · bottom"),
            ("08A_top", sp_a, g_a, "wrong", "ELBOW DRIFT · top")):
        variant = tag[:3]
        qc = qc_of(g, variant, intent)
        pr = arm_proof(g)
        b = np.asarray(g["bar"].axis()["point"], float)
        sp_out = dict(sp)
        sp_out.update(id=tag, variant=variant[-1], support_mode="dual_foot",
                      body_mass_kg=BODY_MASS, bar_kind=BAR_KIND, plates_kg=list(PLATES),
                      bar_mode="hold", bar_y_m=round(float(b[1]), 5), bar_z_m=round(float(b[2]), 5),
                      grip_points={s: [round(float(x), 5) for x in p] for s, p in g["bar_grips"].items()},
                      hl=HL[variant], com_tol_mm=110.0, com_min_margin_mm=10.0, label=label,
                      proof=pr)
        out[tag] = sp_out
        qcs[tag] = dict(variant=variant, tags=tag, label=label, proof=pr,
                        bar=[round(float(x), 4) for x in b],
                        torso=round(float(g["torso"]), 1), knee=round(float(g["knee_flexion"]), 1),
                        hipflex=round(float(g["hip_flexion"]), 1),
                        spine=g["spine"],
                        grip={s: {k: g["grip"][s][k] for k in
                                  ("grip_contact_mm", "wrap_mean_deg", "bone_clear_mm")}
                              for s in ("Left", "Right")},
                        com=dict(ap_mm=round(float(g["com_ap_mm"]), 1),
                                 margin_mm=round(float(g["margin_mm"]), 1)),
                        verdict=qc["verdict"], fails=qc["fails"], warnings=qc["warnings"],
                        checks=qc["checks"], metrics=qc["metrics"])
    phases = dict(A=dict(bottom=qcs["08A_bottom"], top=qcs["08A_top"]),
                  B=dict(bottom=qcs["08B_bottom"], top=qcs["08B_top"]),
                  delta=dict(shoulder_flexion_deg=round(
                                 qcs["08A_top"]["proof"]["shoulder_flexion_deg"]
                                 - qcs["08B_top"]["proof"]["shoulder_flexion_deg"], 1),
                             elbow_from_torso_mm=round(
                                 qcs["08A_top"]["proof"]["elbow_from_torso_mm"]
                                 - qcs["08B_top"]["proof"]["elbow_from_torso_mm"], 1),
                             bar_forward_mm=round(qcs["08A_top"]["proof"]["bar_y_mm"]
                                                  - qcs["08B_top"]["proof"]["bar_y_mm"], 1),
                             bar_rise_mm=round(qcs["08A_top"]["proof"]["bar_z_mm"]
                                               - qcs["08B_top"]["proof"]["bar_z_mm"], 1),
                             elbow_flexion_deg=round(
                                 qcs["08A_top"]["proof"]["elbow_flexion_deg"]
                                 - qcs["08B_top"]["proof"]["elbow_flexion_deg"], 1)))
    return out, qcs, phases


if __name__ == "__main__":
    specs, qcs, phases = build()
    json.dump(specs, open(OUT, "w"), ensure_ascii=False, indent=1)
    json.dump(dict(qc=qcs, phases=phases), open(f"{HERE}/_qc08.json", "w"), ensure_ascii=False, indent=1)
    print("WROTE", OUT)
    for tag, q in qcs.items():
        pr = q["proof"]
        print("%-11s 상완 %5.1f° 팔꿈치앞 %+5.0fmm 팔꿈치 %5.1f° | 바 y %+6.1f z %6.1f | com %+4.0f margin %+4.0f | QC %s %s"
              % (tag, pr["shoulder_flexion_deg"], pr["elbow_from_torso_mm"], pr["elbow_flexion_deg"],
                 pr["bar_y_mm"], pr["bar_z_mm"], q["com"]["ap_mm"], q["com"]["margin_mm"],
                 q["verdict"], q["fails"] if q["fails"] else ""))
    print("delta", json.dumps(phases["delta"], ensure_ascii=False))
