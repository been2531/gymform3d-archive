"""solve_03 — 03번 deadlift_setup **A(허리 말림) / B(중립 척추)** 를 공용 모듈만으로 푼다.

    python3 solve_03.py [--probe]

  ① 의도 스펙(pose_spec/v2 + 기구): 바 60 kg·정강이 앞·중족부 위
  ② (골반 높이·뒤쪽, 몸통) → `closure.solve_leg` 로 다리 각을 닫고 `eval03` 이 나머지를 푼다
  ③ A/B 는 **척추 분배만** 다르다 (`spine.PROFILES`) — 다리·바·CoM 통제
  ④ 렌더 전 QC: `qc.evaluate(bar=…, spine_meas=…, grip=…)` + A/B 단일변수 게이트
  ⑤ `specs_03.json` (렌더 입력) · `_qc03.jsonl`

★ 손으로 각도를 고치지 않는다. 값이 마음에 안 들면 (골반·몸통·효과)을 고치고 다시 푼다.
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
for _p in (SHARED, FC01, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import env_model as EM      # noqa: E402
import equipment as EQ      # noqa: E402
import qc as QC             # noqa: E402
import skeleton as SK       # noqa: E402
import spine as SP          # noqa: E402
import eval03 as E3         # noqa: E402

BODY_MASS = 75.0
BODY_HEIGHT = 1.72
PLATES = [20.0]             # 좌우 20 kg → 60 kg
GRIP_WIDTH = 480.0
# 설계점: 골반 높이 0.42 m · 뒤 0.20 m · 몸통 64° (공용 closure + eval03 이 다리 각을 낸다)
DESIGN = dict(hip_h=float(os.environ.get("FC_HIP_H", 0.46)), hip_back=0.24,
              torso=float(os.environ.get("FC_TORSO", 70.0)))
# 힙힌지 자세의 밴드 — `natural_pose_priors` 의 크라우치(스쿼트) 밴드를 그대로 쓰면
# 03번이 "스쿼트가 아니다"로 FAIL 한다. 척추·핸드북 범위는 `env_biomechanics_matrix.json`
# DL-LOAD-01(데드리프트 몸통 47~55°, 무릎 119~132 는 *내부각*)과 03 캘리브레이션에서 온다.
DEADLIFT_BANDS = dict(knee=[85.0, 112.0], hipflex=[110.0, 150.0], torso=[48.0, 66.0],
                      hipback=[120.0, 380.0], below=[-200.0, 200.0], parallel=[0.0, 40.0],
                      arm_flex=[-25.0, 20.0], elbow=[0.0, 20.0], df=[0.0, 40.0], shin=[-5.0, 30.0])
HL = {
    "03A": {"red": ["ERECTOR_SPINAE"], "green": []},
    "03B": {"red": [], "green": ["GLUTES"]},
}


def prob_for(g, variant):
    spec = dict(schema="pose_spec/v2", id=variant, exercise="deadlift", variant=variant[-1],
                subject=dict(mass_kg=BODY_MASS, height_m=BODY_HEIGHT),
                env=dict(ground=dict(z=0.0), stance=dict(width_mm=300, leg_out_deg=10.0,
                                                         foot_yaw_deg=7.0, shin_out_deg=0.0),
                         prop=dict(kind="barbell", variant="olympic", plates_kg=PLATES)),
                external_load=[dict(kind="barbell", variant="olympic", plates_kg=PLATES,
                                    mass_kg=g["bar"].total_mass_kg)],
                contact_anchors=dict(mode="dual_foot"),
                task=dict(depth=dict(type="hip_height_m", value=round(float(g["hip_height_mm"]), 1)),
                          targets=dict(com_ap_offset_mm=0.0, com_tolerance_mm=30.0, min_margin_mm=10.0)),
                rom_constraint=dict(profile="general_adult"))
    p = EM.resolve(spec, skeleton=SK.load())
    p["depth"] = dict(type="hip_height_m", value=float(g["hip_height_mm"]),
                      hip_angle_deg=float(g["hip"]), hip_height_m=float(g["hip_height_mm"]) / 1000.0,
                      hip_back_m=float(g["hip_back_mm"]) / 1000.0)
    return p


def tune_hip(sk, profile, bar, hip_h0, tol_mm=6.0, span=0.14):
    """척추 프로파일이 어깨를 올리면 손이 바에 닿지 않는다 → **골반을 그만큼 낮춰** 다시 세운다.

    (허리 말림은 골반 후방경사 + 요추 굽힘 → 어깨가 뒤·위로 올라간다. 바·발은 '환경'이라 고정이므로
     몸 쪽이 적응한다: 실제로도 등이 굽으면 골반이 더 내려간다.)
    """
    lo, hi = hip_h0 - span, hip_h0
    best = None
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        sp, leg = E3.spec_from_closure(mid, DESIGN["hip_back"], DESIGN["torso"], profile=profile)
        if sp is None:
            hi = mid
            continue
        g = E3.evaluate(sk, sp, bar=bar)
        if g["grip_diag"]["Left"]["residual_mm"] > tol_mm:
            hi = mid
        else:
            lo, best = mid, (g, leg)
    if best is None:
        sp, leg = E3.spec_from_closure(lo, DESIGN["hip_back"], DESIGN["torso"], profile=profile)
        best = (E3.evaluate(sk, sp, bar=bar), leg)
    return best[0], best[1], lo


def build(sk, profile, variant, bar):
    if profile == "neutral":
        sp, leg = E3.spec_from_closure(DESIGN["hip_h"], DESIGN["hip_back"], DESIGN["torso"], profile=profile)
        return E3.evaluate(sk, sp, bar=bar), leg, DESIGN["hip_h"]
    g, leg, hh = tune_hip(sk, profile, bar, DESIGN["hip_h"])
    return g, leg, hh


def main():
    sk = SK.load()
    do_probe = "--probe" in sys.argv
    bar = EQ.Barbell(kind="olympic", plates=PLATES)
    out, qcs = {}, {}
    for variant, profile in (("03B", "neutral"), ("03A", "lumbar_flexed")):
        g, leg, hh = build(sk, profile, variant, bar)
        prob = prob_for(g, variant)
        qc = QC.evaluate(prob, g, cam=dict(yaw=8.0, pitch=5.0), bar=g["bar"],
                         spine_meas=g["spine"], grip=g["grip"]["Left"],
                         intent=("flexed" if variant == "03A" else "neutral"),
                         bands=DEADLIFT_BANDS)
        sp = dict(g["spec"])
        sp.update(id=variant, variant=variant[-1], support_mode="dual_foot",
                  body_mass_kg=BODY_MASS, bar_kind="olympic", plates_kg=list(PLATES),
                  bar_y_m=round(float(g["bar"].axis()["point"][1]), 5),
                  grip_points={s: [round(float(x), 5) for x in p] for s, p in g["bar_grips"].items()},
                  hl=HL[variant], com_tol_mm=30.0, com_min_margin_mm=10.0,
                  load=[dict(id="barbell", mass_kg=g["bar"].total_mass_kg,
                             pos=[round(float(x), 5) for x in g["bar"].axis()["point"]])])
        out[variant] = sp
        qcs[variant] = dict(variant=variant, profile=profile, hip_h=round(hh, 4), leg=leg,
                            prob={k: prob[k] for k in ("id", "contact_mode", "depth")},
                            angles={k: round(float(v), 2) for k, v in sp.items() if isinstance(v, (int, float))},
                            spine=g["spine"], grip=g["grip"], grip_diag=g["grip_diag"],
                            align=g["bar_align"], arm=g["arm"],
                            com=dict(ap_mm=round(g["com_ap_mm"], 1), ref_mm=round(g["ref_ap"], 1),
                                     body_ap_mm=round(g["com_body_ap_mm"], 1),
                                     margin_mm=round(g["margin_mm"], 1),
                                     mass_kg=round(g["mass"], 2)),
                            support=g["support"], verdict=qc["verdict"],
                            warnings=qc["warnings"], fails=qc["fails"], checks=qc["checks"],
                            metrics=qc["metrics"])
        print("%s(%s) hh %.3f  hip %.1f shin %.1f torso %.1f knee %.1f | sh z %.3f bar %+.0f | reach L %.2f R %.2f | "
              "grip %+.1f/%+.1f mm | com %+.1f (ref %.1f) | spine lumbar %.1f bow %.1f | QC %s"
              % (variant, profile, hh, sp["hip"], sp["shin"], sp["torso"], g["knee_flexion"],
                 g["pos"]["LeftArm"][2], g["bar_align"]["shoulder_over_bar_mm"],
                 g["grip_diag"]["Left"]["residual_mm"], g["grip_diag"]["Right"]["residual_mm"],
                 g["grip"]["Left"]["grip_contact_mm"], g["grip"]["Right"]["grip_contact_mm"],
                 g["com_ap_mm"] - g["ref_ap"], g["ref_ap"], g["spine"]["lumbar_flex_deg"],
                 g["spine"]["bow_mm"], qc["verdict"]))
        for c in qc["checks"]:
            if c["level"] != "PASS":
                print("    %-4s %-32s %10s  %s" % (c["level"], c["name"], c["value"], c["limit"]))

    # ---- A/B 단일변수 게이트
    a, b = qcs["03A"], qcs["03B"]
    ab = SP.ab_separation(a["spine"], b["spine"], controls={
        "정강이 앞기울기(°)": (a["angles"]["shin"], b["angles"]["shin"], 1.5),
        "바 위치(y, mm)": (a["align"]["bar_ap_mm"], b["align"]["bar_ap_mm"], 1.0),
        "중족부(y, mm)": (a["align"]["midfoot_ap_mm"], b["align"]["midfoot_ap_mm"], 1.0),
    })
    if abs(a["hip_h"] - b["hip_h"]) > 0.002:
        ab.append(dict(name="A/B 골반 높이 차(허리 말림의 결과)", value=round((a["hip_h"] - b["hip_h"]) * 1000, 1),
                       limit="—", level="INFO", ok=True, group="A/B", unit="mm"))
    for c in ab:
        print("  A/B %-4s %-26s %8s %s" % (c["level"], c["name"], c["value"], c["limit"]))
    qcs["ab_gate"] = ab

    with open(os.path.join(HERE, "specs_03.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(os.path.join(HERE, "_qc03.jsonl"), "w") as f:
        for k, v in qcs.items():
            if isinstance(v, dict):
                f.write(json.dumps(dict(v, key=k), ensure_ascii=False, default=str) + "\n")
            else:
                f.write(json.dumps({k: v}, ensure_ascii=False, default=str) + "\n")
    print("WROTE specs_03.json")


if __name__ == "__main__":
    main()
