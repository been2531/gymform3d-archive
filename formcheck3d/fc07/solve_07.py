"""solve_07 — 07번 bent_over_row(벤트오버 로우) **A(몸통 반동) / B(고정 힌지)** 스펙 + QC.

    python3 solve_07.py            → specs_07.json + 요약

  · 하단은 A/B **같은 자세**(몸통 40° 위, 무릎 ~22°, 바가 정강이 앞)에서 시작한다.
  · 상단에서만 갈린다 —
      A TORSO SWING : 힙이 신전돼 몸통이 16° 일어나고, 팔은 편 채로 바가 같이 올라간다(광배 이완)
      B LOCKED HINGE: 몸통 각 고정, 팔꿈치가 굽어 바를 옆구리로 당긴다(광배 수축)
  · QC: `qc.evaluate(task="hold")` — 들고 있는 바(플레이트 바닥·바 축 수평·바-몸통·바-정강이) + 척추(의도)
    + A/B 단일변수 게이트(몸통 각 변화 · 바-어깨 거리)
"""
from __future__ import annotations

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

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.join(_ROOT, "shared")
FC01 = os.path.join(_ROOT, "fc01")
FC03 = os.path.join(_ROOT, "fc03")
for _p in (SHARED, FC01, FC03, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import com_validator as CV     # noqa: E402
import env_model as EM         # noqa: E402
import equipment as EQ         # noqa: E402
import eval03 as E3            # noqa: E402
import eval07 as E7            # noqa: E402
import qc as QC                # noqa: E402
import skeleton as SK          # noqa: E402

OUT = f"{HERE}/specs_07.json"

# ---------------------------------------------------------------- 설계
BOTTOM = dict(hip_h=0.730, hip_back=0.230, torso=52.0)    # 몸통 44° 위 (측정 torso ≈ 46)
SWING_DEG = 16.0                                          # A: 힙 신전으로 몸통이 일어나는 각
BOTTOM_ARM = dict(arm_flex=2.0, elbow=4.0)

# 로우의 밴드 — 스펙(무릎 15~30 · 몸통 수평 위 15~45 · 팔 수직·팔꿈치 몸 가까이)
ROW_BANDS = dict(knee=[18.0, 36.0], hipflex=[55.0, 95.0], torso=[43.0, 54.0],
                 hipback=[80.0, 240.0], below=[-200.0, 200.0], parallel=[0.0, 46.0],
                 arm_flex=[-30.0, 16.0], elbow=[0.0, 125.0], df=[0.0, 30.0], shin=[-8.0, 22.0])
# 이 리그의 버텍스 그룹에는 광배·이두가 없다(코어·척추신전근·둔근·사지 근육만 있다).
# 그래서 B 의 초록은 **당기는 팔**(위팔·아래팔)로 표시한다 — 이야기는 같다: "팔이 당긴다".
HL = {"07A": {"red": ["ERECTOR_SPINAE", "GLUTES"], "green": []},
      "07B": {"red": [], "green": ["LeftArm", "RightArm", "LeftForeArm", "RightForeArm"]}}


def spec_from(hh, hb, torso, arm=None, profile="neutral"):
    sp, leg = E3.spec_from_closure(float(hh), float(hb), float(torso), stance=E7.STANCE,
                                   profile=profile)
    if sp is None:
        return None, leg
    arm = dict(BOTTOM_ARM, **(arm or {}))
    sp.update(arm_flex=float(arm["arm_flex"]), elbow=float(arm["elbow"]), arm_abd=6.0,
              palm=list(E7.GR.mode_preset("pull")["palm"]), fingers="bar_grip",
              head=-0.55 * float(torso))
    return sp, leg


def prob_for(g, variant):
    spec = dict(schema="pose_spec/v2", id=variant, exercise="bent_row", variant=variant[-1],
                subject=dict(mass_kg=E7.BODY_MASS, height_m=E7.BODY_HEIGHT),
                env=dict(ground=dict(z=0.0), stance=dict(width_mm=300, leg_out_deg=8.0,
                                                         foot_yaw_deg=6.0, shin_out_deg=2.0),
                         prop=dict(kind="barbell", variant="olympic", plates_kg=E7.PLATES)),
                external_load=[dict(kind="barbell", variant="olympic", plates_kg=E7.PLATES,
                                    mass_kg=g["bar"].total_mass_kg)],
                contact_anchors=dict(mode="dual_foot"),
                task=dict(depth=dict(type="hip_height_m", value=round(float(g["hip_height_mm"]), 1)),
                          targets=dict(com_ap_offset_mm=0.0, com_tolerance_mm=110.0,
                                       min_margin_mm=10.0)),
                rom_constraint=dict(profile="general_adult"))
    p = EM.resolve(spec, skeleton=SK.load())
    # 로우는 바를 **손에 들고** 있다 — '팔을 빼도 균형이 서는가' 규칙은 카운터밸런스용이라 뺀다
    (p.get("rules") or {}).pop("arm_free_balance", None)
    p["depth"] = dict(type="hip_height_m", value=float(g["hip_height_mm"]),
                      hip_angle_deg=float(g["hip"]), hip_height_m=float(g["hip_height_mm"]) / 1000.0,
                      hip_back_m=float(g["hip_back_mm"]) / 1000.0)
    return p


def bar_anchor(g):
    """바 축 중심(손에 들린 자리) 과 어깨-바 거리."""
    b = np.asarray(g["bar"].axis()["point"], float)
    sh = 0.5 * (np.asarray(g["pos"]["LeftArm"], float) + np.asarray(g["pos"]["RightArm"], float))
    return b, float(np.linalg.norm(b - sh)) * 1000.0


def solve_top_arm(sk, hh, hb, torso, target, span=((-45.0, 15.0), (40.0, 125.0)), iters=7):
    """상단 팔: (arm_flex, elbow) 를 잡아 바를 **옆구리(목표점)** 로 당긴다 — 결정적 격자 축소."""
    lo_a, hi_a = span[0]
    lo_e, hi_e = span[1]
    best = None
    for _ in range(int(iters)):
        for a in np.linspace(lo_a, hi_a, 5):
            for e in np.linspace(lo_e, hi_e, 5):
                sp, _leg = spec_from(hh, hb, torso, dict(arm_flex=a, elbow=e))
                if sp is None:
                    continue
                g = E7.evaluate(sk, sp)
                b = np.asarray(g["bar"].axis()["point"], float)
                cost = float(np.linalg.norm((b - np.asarray(target, float))[[1, 2]])) * 1000.0
                if best is None or cost < best[0]:
                    best = (cost, a, e, g)
        ca, ce = best[1], best[2]
        da, de = (hi_a - lo_a) * 0.25, (hi_e - lo_e) * 0.25
        lo_a = max(span[0][0], ca - da)
        hi_a = min(span[0][1], ca + da)
        lo_e = max(span[1][0], ce - de)
        hi_e = min(span[1][1], ce + de)
    return best


def qc_of(sk, g, variant, intent):
    prob = prob_for(g, variant)
    qc = QC.evaluate(prob, g, cam=dict(yaw=8.0, pitch=5.0), bands=ROW_BANDS, bar=g["bar"],
                     spine_meas=g["spine"], grip=g["grip"]["Left"], intent=intent,
                     extra=extra_checks(g), task="hold")
    return qc


def extra_checks(g):
    """로우 전용 추가 항목 — 양발 접지·바가 어깨 아래·그립 잔차."""
    out = []
    soles = g.get("soles_mm") or {}
    if soles:
        d = abs(float(soles["Left"]) - float(soles["Right"]))
        out.append(dict(name="양발 접지 높이차", value=round(d, 1), limit="<= 2.0",
                        level="FAIL" if d > 3.0 else ("WARN" if d > 2.0 else "PASS"),
                        ok=d <= 2.0, group="접지", unit="mm"))
    # 좌·우 손 앵커는 손 프레임이 정확한 거울이 아니라 ~8 mm 다르다 — 바는 그 **중점**에 놓이므로
    # 잔차는 각 손에서 절반(최대 5 mm)이다. 5 mm 까지 PASS.
    out += [dict(name="그립 잔차 L", value=g["grip_diag"]["Left"]["residual_mm"], limit="<= 5.0",
                 level="PASS" if g["grip_diag"]["Left"]["residual_mm"] <= 5.0 else "WARN",
                 ok=g["grip_diag"]["Left"]["residual_mm"] <= 5.0, group="그립", unit="mm"),
            dict(name="그립 잔차 R", value=g["grip_diag"]["Right"]["residual_mm"], limit="<= 5.0",
                 level="PASS" if g["grip_diag"]["Right"]["residual_mm"] <= 5.0 else "WARN",
                 ok=g["grip_diag"]["Right"]["residual_mm"] <= 5.0, group="그립", unit="mm")]
    return out


def build():
    sk = SK.load()
    out, qcs = {}, {}
    phases = {}
    # ---- 하단(A·B 공통)
    sp_b, leg = spec_from(BOTTOM["hip_h"], BOTTOM["hip_back"], BOTTOM["torso"], BOTTOM_ARM)
    if sp_b is None:
        raise SystemExit("infeasible bottom: %s" % leg)
    g_b = E7.evaluate(sk, sp_b)
    # ---- A 상단: 몸통이 SWING_DEG 만큼 일어난다(팔 각은 하단과 동일)
    sp_a = dict(sp_b, torso=float(BOTTOM["torso"] - SWING_DEG), head=-0.55 * (BOTTOM["torso"] - SWING_DEG))
    g_a = E7.evaluate(sk, sp_a)
    # ---- B 상단: 몸통 고정, 팔꿈치로 바를 옆구리(Spine01 앞)로
    b0 = np.asarray(g_b["bar"].axis()["point"], float)
    sh0 = 0.5 * (np.asarray(g_b["pos"]["LeftArm"], float) + np.asarray(g_b["pos"]["RightArm"], float))
    sp01 = np.asarray(g_b["pos"]["Spine01"], float)
    # 상단 목표 = 몸통축을 따라 어깨에서 0.32 m 내려간 자리 + 몸통 앞 0.11 m (바 축이 하부 늑골에 닿는다)
    sh0 = 0.5 * (np.asarray(g_b["pos"]["LeftArm"], float) + np.asarray(g_b["pos"]["RightArm"], float))
    hips = np.asarray(g_b["pos"]["Hips"], float)
    u_t = (hips - sh0) / (np.linalg.norm(hips - sh0) + 1e-12)
    n_f = np.array([0.0, -float(u_t[2]), float(u_t[1])])
    n_f = n_f / (np.linalg.norm(n_f) + 1e-12)
    # 엎드린 몸통에서는 "몸 앞"이 -Y 가 아니라 **아래**다 — 바는 몸통축 점에서 0.10 m 앞(수평)에 둔다.
    tp = sh0 + u_t * 0.34 + np.array([0.0, -0.10, 0.0])
    target = (0.0, float(tp[1]), float(tp[2]))
    cost, best_a, best_e, g_bt = solve_top_arm(sk, BOTTOM["hip_h"], BOTTOM["hip_back"],
                                               BOTTOM["torso"], target,
                                               span=((-80.0, 15.0), (30.0, 150.0)))
    sp_bt = dict(g_bt["spec"], hand_roll=5.0)
    g_bt = E7.evaluate(sk, sp_bt)      # 손목 뒤틀림 5° 반영해 다시
    sp_bt = dict(g_bt["spec"], hand_roll=5.0)

    for tag, sp, g, intent, label in (
            ("07B_bottom", sp_b, g_b, "neutral", "LOCKED HINGE · bottom"),
            ("07B_top", sp_bt, g_bt, "neutral", "LOCKED HINGE · top"),
            ("07A_bottom", sp_b, g_b, "neutral", "TORSO SWING · bottom"),
            ("07A_top", sp_a, g_a, "neutral", "TORSO SWING · top")):
        variant = tag[:3]
        qc = qc_of(sk, g, variant, intent)
        b, shbar = bar_anchor(g)
        sp_out = dict(sp)
        sp_out.update(id=tag, variant=variant[-1], support_mode="dual_foot",
                      body_mass_kg=E7.BODY_MASS, bar_kind="olympic", plates_kg=list(E7.PLATES),
                      bar_mode="hold",
                      bar_y_m=round(float(b[1]), 5), bar_z_m=round(float(b[2]), 5),
                      grip_points={s: [round(float(x), 5) for x in p] for s, p in g["bar_grips"].items()},
                      hl=HL[variant], com_tol_mm=110.0, com_min_margin_mm=10.0,
                      label=label)
        out[tag] = sp_out
        qcs[tag] = dict(variant=variant, tags=tag, label=label,
                        bar=[round(float(x), 4) for x in b], shoulder_bar_mm=round(shbar, 1),
                        torso=round(float(g["torso"]), 1), knee=round(float(g["knee_flexion"]), 1),
                        hipflex=round(float(g["hip_flexion"]), 1),
                        elbow=round(float(g["spec"]["elbow"]), 1), arm_flex=round(float(g["spec"]["arm_flex"]), 1),
                        spine=g["spine"], grip={s: {k: g["grip"][s][k] for k in
                                                    ("grip_contact_mm", "wrap_mean_deg", "bone_clear_mm")}
                                                for s in ("Left", "Right")},
                        com=dict(ap_mm=round(float(g["com_ap_mm"]), 1),
                                 margin_mm=round(float(g["margin_mm"]), 1)),
                        verdict=qc["verdict"], fails=qc["fails"], warnings=qc["warnings"],
                        checks=qc["checks"], metrics=qc["metrics"])
    phases["A"] = dict(swing_deg=round(float(g_a["torso"]) - float(g_b["torso"]), 1),
                       bar_rise_mm=round((float(g_a["bar"].axis()["point"][2])
                                          - float(g_b["bar"].axis()["point"][2])) * 1000, 1),
                       shoulder_bar_change_mm=round(shbar - qcs["07B_bottom"]["shoulder_bar_mm"], 1),
                       bottom=qcs["07A_bottom"], top=qcs["07A_top"])
    phases["B"] = dict(swing_deg=round(float(g_bt["torso"]) - float(g_b["torso"]), 1),
                       bar_rise_mm=round((float(g_bt["bar"].axis()["point"][2])
                                          - float(g_b["bar"].axis()["point"][2])) * 1000, 1),
                       shoulder_bar_change_mm=round(qcs["07B_top"]["shoulder_bar_mm"]
                                                    - qcs["07B_bottom"]["shoulder_bar_mm"], 1),
                       top_arm=dict(arm_flex=best_a, elbow=best_e, cost_mm=round(cost, 2)),
                       bottom=qcs["07B_bottom"], top=qcs["07B_top"])
    return out, qcs, phases


if __name__ == "__main__":
    specs, qcs, phases = build()
    json.dump(specs, open(OUT, "w"), ensure_ascii=False, indent=1)
    json.dump(dict(qc=qcs, phases=phases), open(f"{HERE}/_qc07.json", "w"), ensure_ascii=False, indent=1)
    print("WROTE", OUT)
    for tag, q in qcs.items():
        print("%-11s torso %5.1f knee %4.1f hipflex %5.1f | elbow %5.1f flex %+5.1f | bar y %+.3f z %.3f "
              "| 어깨-바 %5.1f | com %+5.0f margin %+5.0f | 그립 %+.2f | QC %s %s"
              % (tag, q["torso"], q["knee"], q["hipflex"], q["elbow"], q["arm_flex"],
                 q["bar"][1], q["bar"][2], q["shoulder_bar_mm"], q["com"]["ap_mm"],
                 q["com"]["margin_mm"], q["grip"]["Left"]["grip_contact_mm"], q["verdict"],
                 q["fails"] if q["fails"] else ""))
    print("phases", json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("bottom", "top")}
                                for k, v in phases.items()}, ensure_ascii=False))
