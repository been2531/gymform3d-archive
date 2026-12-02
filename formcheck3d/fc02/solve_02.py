"""solve_02 — 02번 squat_knees A/B 를 **공용 밸런스 IK** 로 푼다(각도 저작 없음).

    python3 solve_02.py [--probe] [--valgus 10]

1) 의도 스펙(pose_spec/v2) → env_model.resolve → PoseProblem   (깊이·스탠스·ROM 만 적는다)
2) balance.solve → 시상면 각도(hip·shin·torso·arm) + 진단      ← A/B **공통**(held_constant)
3) 전두면(변수)은 frontal_pose 가 hip·ankle 고정한 채 무릎만 회전:
      A valgus 10° · 대퇴 내회전 8° · 발 회전(회내) 5°   /   B valgus 0 · 0 · 0
4) fk_eval.evaluate + qc.evaluate(모델) → 렌더 전 판정
5) probe_pose2(Blender · 메시 실측) → 같은 판정을 실물 메시로 재확인 + 좌우 발 평탄화
6) specs_02.json (렌더 입력) + _qc02.jsonl

★ 손으로 각도를 고치지 않는다. 값이 마음에 안 들면 priors/제약을 고치고 다시 푼다.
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
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.join(_ROOT, "shared")
FC01 = os.path.join(_ROOT, "fc01")
for _p in (SHARED, FC01, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import env_model as EM       # noqa: E402
import balance as BAL        # noqa: E402
import qc as QC              # noqa: E402
import skeleton as SK        # noqa: E402
import fk_eval as FE         # noqa: E402

BLENDER = _BLENDER

# A/B 의 전두면 변수 — exercise_biomechanics_standard.json 02 a_vs_b 값
FRONTAL = {
    "02A": dict(valgus=10.0, femur_rot=8.0, foot_roll=0.0),    # KNEE VALGUS
    "02B": dict(valgus=0.0, femur_rot=0.0, foot_roll=0.0),     # KNEE TRACKING
}
HL = {
    "02A": {"red": ["Left_ADDUCTORS", "Right_ADDUCTORS", "Left_KNEE", "Right_KNEE"], "green": []},
    "02B": {"red": [], "green": ["Left_QUADS", "Right_QUADS"]},
}


def spec_v2(variant):
    """의도 스펙 — 각도가 아니라 조건만. 전두면 변수도 '무릎 내밈 각'이라는 의도로만 넣는다."""
    fr = FRONTAL[variant]
    return dict(
        schema="pose_spec/v2", id=variant, exercise="squat", variant=variant[-1],
        subject=dict(mass_kg=75.0, height_m=1.72, skeleton="formcheck_rig_v5"),
        env=dict(ground=dict(z=0.0), shoes=dict(heel_height_mm=0.0),
                 stance=dict(width_mm=300, leg_out_deg=12.0, foot_yaw_deg=8.0, shin_out_deg=-4.0),
                 prop=None),
        external_load=[],
        contact_anchors=dict(mode="dual_foot"),          # 두 변형 모두 평발 접지
        task=dict(depth=dict(type="hip_below_knee_mm", value=45.0),
                  targets=dict(com_ap_offset_mm=0.0, com_tolerance_mm=30.0, min_margin_mm=10.0)),
        rom_constraint=dict(profile="general_adult", overrides=dict(ankle_df=34.0)),
        intent=dict(ab_variable="knee_valgus", expect=variant[-1], **fr),
        view=dict(main="front", camera_yaw_deg=0.0, camera_pitch_deg=3.0),
    )


def to_render_spec(gg, variant, prob):
    """솔버 해(전두면 포함) → pose_v4(렌더) 스펙. 렌더 측 규약(hl/support_mode/com_tol)을 붙인다."""
    s = dict(gg["spec"])
    s.update(support_mode=prob["contact_mode"], hl=HL[variant],
             com_tol_mm=float(prob["com_tolerance_mm"]),
             com_min_margin_mm=float(prob["com_min_margin_mm"]),
             body_mass_kg=float(prob["subject"].get("mass_kg", 75.0)),
             fingers="relaxed_open",
             valgus=FRONTAL[variant]["valgus"], femur_rot=FRONTAL[variant]["femur_rot"],
             foot_roll=FRONTAL[variant]["foot_roll"])
    return s


def run_probe(specs, variant):
    tmp_specs = f"/tmp/spec02_{variant}.json"
    tmp_out = f"/tmp/probe02_{variant}.json"
    with open(tmp_specs, "w") as f:
        json.dump(specs, f)
    cmd = [BLENDER, "-b", "--factory-startup", "-noaudio", "-P", f"{HERE}/probe_pose2.py", "--",
           tmp_specs, variant, tmp_out]
    env = dict(os.environ, LD_LIBRARY_PATH=_XLIBS +
               os.environ.get("LD_LIBRARY_PATH", ""))
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=900)
    if not os.path.exists(tmp_out):
        print(r.stdout[-3000:]); print(r.stderr[-3000:])
        raise SystemExit("probe failed")
    return json.load(open(tmp_out))


def main():
    sk = SK.load()
    do_probe = "--probe" in sys.argv
    if "--valgus" in sys.argv:
        FRONTAL["02A"]["valgus"] = float(sys.argv[sys.argv.index("--valgus") + 1])

    # ---- 1) 시상면 자세는 한 번만 푼다(A/B 공통 = held_constant)
    prob = EM.resolve(spec_v2("02B"), skeleton=sk)
    g0, diag, _ = BAL.solve(prob, sk=sk, verbose=True)
    base = g0["spec"]
    print("sagittal  hip %.2f shin %.2f torso %.2f arm %.2f/%.2f  knee %.1f hipflex %.1f below %.0f back %.0f"
          % (base["hip"], base["shin"], base["torso"], base["arm_flex"], base["elbow"],
             g0["knee_flexion"], g0["hip_flexion"], g0["hip_minus_knee_mm"], g0["hip_back_mm"]))

    geo = BAL.LegGeometry(sk)
    result, diag_all = {}, {}
    for variant in ("02B", "02A"):
        fr = FRONTAL[variant]
        gg = FE.evaluate(prob, base["hip"], base["shin"], base["torso"], base["arm_flex"],
                         base["elbow"], base.get("ankle", 0.0), head=base.get("head"),
                         geo=geo, **fr)
        fm = FE.frontal_metrics(gg)
        qcm = QC.evaluate(prob, gg, cam=dict(yaw=8.0, pitch=5.0))
        print("%s(model) valgus %.0f  knee gap %.1f  knee→ball %.1f  femur %.1f shank %.1f  "
              "com %.1f margin %.1f  [%s]" % (
                  variant, fr["valgus"], fm["knee_gap_mm"], fm["Left_knee_over_ball_mm"],
                  fm["Left_femur_frontal_deg"], fm["Left_shank_frontal_deg"],
                  gg["com_ap_mm"], gg["margin_mm"], qcm["verdict"]))
        for c in qcm["checks"]:
            if c["level"] != "PASS":
                print("   %-4s %-30s %10s  %s" % (c["level"], c["name"], c["value"], c["limit"]))

        render_spec = to_render_spec(gg, variant, prob)
        mesh = None
        if do_probe:
            mesh = run_probe({variant: render_spec}, variant)
            render_spec = dict(mesh["leveled_spec"])
            g2 = FE.evaluate(prob, render_spec["hip"], render_spec["shin"], render_spec["torso"],
                             render_spec["arm_flex"], render_spec["elbow"],
                             render_spec.get("ankle", 0.0), head=render_spec.get("head"),
                             geo=geo, **fr)
            qcm = QC.evaluate(prob, g2, mesh=mesh, cam=dict(yaw=8.0, pitch=5.0))
            gg = g2
            print("%s(mesh)  verdict %s  com %.1f margin %.1f heel %s  qc %d항목 실패 %d 경고 %d" % (
                variant, qcm["verdict"], qcm["metrics"]["com_ap_mm"], qcm["metrics"]["margin_mm"],
                mesh["heel_mm"], len(qcm["checks"]), len(qcm["fails"]), len(qcm["warnings"])))
            for c in qcm["checks"]:
                if c["level"] != "PASS":
                    print("   %-4s %-30s %10s  %s" % (c["level"], c["name"], c["value"], c["limit"]))
        result[variant] = render_spec
        diag_all[variant] = dict(prob={k: prob[k] for k in ("id", "contact_mode", "heel_lift_mm",
                                                            "df_available_deg", "depth")},
                                 frontal=fr, frontal_metrics=fm,
                                 solver=diag, qc=qcm["metrics"], verdict=qcm["verdict"],
                                 warnings=qcm["warnings"], fails=qcm["fails"],
                                 checks=qcm["checks"], angles=dict(base, **fr), mesh=mesh)

    with open(os.path.join(HERE, "specs_02.json"), "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    with open(os.path.join(HERE, "_qc02.jsonl"), "w") as f:
        for v, d in diag_all.items():
            f.write(json.dumps(dict(variant=v, **d), ensure_ascii=False) + "\n")
    print("WROTE specs_02.json")


if __name__ == "__main__":
    main()
