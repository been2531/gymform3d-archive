"""solve_01 — 01번 squat_heels A/B 를 **공용 밸런스 IK** 로 푼다(각도 저작 없음).

    python3 solve_01.py [--probe] [--write specs_v7.json]

1) 의도 스펙(spec v2) → env_model.resolve → PoseProblem
2) balance.solve → q* (hip/shin/torso/arm) + 진단
3) qc.evaluate(모델) → 렌더 전 판정
4) probe_pose(Blender · 메시 실측) → 같은 판정을 실물 메시로 재확인 + 좌우 발 평탄화
5) specs_v7.json (렌더 입력 · pose_v4 스펙) + _manifest7_qc.jsonl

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
for p in (SHARED, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import env_model as EM      # noqa: E402
import balance as BAL       # noqa: E402
import qc as QC             # noqa: E402
import skeleton as SK       # noqa: E402

BLENDER = _BLENDER
HEEL_TARGET_A = 48.0        # calibration_targets 01 heel_lift_mm_A = [45, 55]
HL = {
    "01A": {"red": ["Left_PATELLAR", "Right_PATELLAR", "Left_ACHILLES", "Right_ACHILLES"], "green": []},
    "01B": {"red": [], "green": ["Left_QUADS", "Right_QUADS", "GLUTES"]},
}


def spec_v2(variant, heel_mm):
    return dict(
        schema="pose_spec/v2", id=variant, exercise="squat", variant=variant[-1],
        subject=dict(mass_kg=75.0, height_m=1.72, skeleton="formcheck_rig_v5"),
        env=dict(ground=dict(z=0.0), shoes=dict(heel_height_mm=heel_mm),
                 stance=dict(width_mm=300, leg_out_deg=12.0, foot_yaw_deg=8.0, shin_out_deg=0.0),
                 prop=None),
        external_load=[],
        contact_anchors=dict(mode="forefoot" if heel_mm > 5 else "dual_foot"),
        task=dict(depth=dict(type="hip_below_knee_mm", value=45.0),
                  targets=dict(com_ap_offset_mm=0.0, com_tolerance_mm=30.0, min_margin_mm=10.0)),
        rom_constraint=dict(profile="general_adult", overrides=dict(ankle_df=34.0)),
        intent=dict(ab_variable="heel_lift", expect=variant[-1]),
        view=dict(main="side", camera_yaw_deg=8.0, camera_pitch_deg=5.0),
    )


def to_render_spec(g, variant, prob):
    """솔버 해 → pose_v4(렌더) 스펙. 렌더 측 규약(hl/support_mode/com_tol)을 그대로 붙인다."""
    s = dict(g["spec"])
    s.update(support_mode=prob["contact_mode"], hl=HL[variant],
             com_tol_mm=float(prob["com_tolerance_mm"]),
             com_min_margin_mm=float(prob["com_min_margin_mm"]),
             body_mass_kg=float(prob["subject"].get("mass_kg", 75.0)),
             fingers="relaxed_open")
    return s


def run_probe(specs, variant, tmp_specs, tmp_out):
    with open(tmp_specs, "w") as f:
        json.dump(specs, f)
    cmd = [BLENDER, "-b", "--factory-startup", "-noaudio", "-P", f"{HERE}/probe_pose.py", "--",
           tmp_specs, variant, tmp_out]
    env = dict(os.environ, LD_LIBRARY_PATH=_XLIBS +
               os.environ.get("LD_LIBRARY_PATH", ""))
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
    if not os.path.exists(tmp_out):
        print(r.stdout[-3000:]); print(r.stderr[-3000:])
        raise SystemExit("probe failed")
    return json.load(open(tmp_out))


def main():
    sk = SK.load()
    do_probe = "--probe" in sys.argv
    out_specs = os.path.join(HERE, "specs_v7.json")
    if "--write" in sys.argv:
        out_specs = os.path.abspath(sys.argv[sys.argv.index("--write") + 1])

    result = {}
    diag_all = {}
    for variant, heel in (("01B", 0.0), ("01A", HEEL_TARGET_A)):
        prob = EM.resolve(spec_v2(variant, heel), skeleton=sk)
        g, diag, _ = BAL.solve(prob, sk=sk, verbose=True)
        qcm = QC.evaluate(prob, g, cam=dict(yaw=8.0, pitch=5.0))
        print("%s(model) %s  hip %.1f shin %.1f torso %.1f arm %.1f/%.1f  → knee %.1f hipflex %.1f "
              "hip_back %.0f below %+.0f com %.0f margin %.0f  [%s]" % (
                  variant, EM.describe(prob).split(']')[1].strip()[:0] or variant,
                  g["spec"]["hip"], g["spec"]["shin"], g["spec"]["torso"],
                  g["spec"]["arm_flex"], g["spec"]["elbow"], g["knee_flexion"], g["hip_flexion"],
                  g["hip_back_mm"], g["hip_minus_knee_mm"], g["com_ap_mm"], g["margin_mm"], qcm["verdict"]))
        for c in qcm["checks"]:
            if c["level"] != "PASS":
                print("   %-4s %-28s %8s  %s" % (c["level"], c["name"], c["value"], c["limit"]))

        render_spec = to_render_spec(g, variant, prob)
        mesh = None
        if do_probe:
            # A: 뒤꿈치 띄움을 목표(48mm)에 맞춘다 — 발 pitch 를 1회 보정 후 재계산
            for it in range(3):
                rec = run_probe({variant: render_spec}, variant,
                                f"/tmp/spec_{variant}.json", f"/tmp/probe_{variant}.json")
                mesh = rec
                if variant != "01A":
                    break
                got = rec["heel_mm"] or 0.0
                err = HEEL_TARGET_A - got
                print("   [probe] heel %.1f mm (target %.0f, err %+.1f) ankle %.1f" % (
                    got, HEEL_TARGET_A, err, render_spec.get("ankle", 0)))
                if abs(err) < 2.5:
                    break
                render_spec = dict(rec["leveled_spec"])
                render_spec["ankle"] = float(render_spec.get("ankle", 0.0)) + err / 1.64
            mesh = rec
            # 실물 메시 기준으로 다시 판정
            import importlib
            importlib.reload(BAL)
            g2 = BAL.LegGeometry(sk).evaluate(prob, render_spec["hip"], render_spec["shin"],
                                              render_spec["torso"], render_spec["arm_flex"],
                                              render_spec["elbow"], render_spec.get("ankle", 0.0),
                                              head=render_spec.get("head"))
            qcm = QC.evaluate(prob, g2, mesh=mesh, cam=dict(yaw=8.0, pitch=5.0))
            g = g2
            render_spec = dict(mesh["leveled_spec"])
            print("%s(mesh)  verdict %s  com %.1f margin %.1f heel %s" % (
                variant, qcm["verdict"], qcm["metrics"]["com_ap_mm"], qcm["metrics"]["margin_mm"],
                mesh["heel_mm"]))
            for c in qcm["checks"]:
                if c["level"] != "PASS":
                    print("   %-4s %-28s %8s  %s" % (c["level"], c["name"], c["value"], c["limit"]))
        result[variant] = render_spec
        diag_all[variant] = dict(prob={k: prob[k] for k in ("id", "contact_mode", "heel_lift_mm",
                                                            "df_available_deg", "depth")},
                                 solver=diag, qc=qcm["metrics"], verdict=qcm["verdict"],
                                 warnings=qcm["warnings"], fails=qcm["fails"],
                                 checks=qcm["checks"], angles=g["spec"], mesh=mesh)

    with open(out_specs, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    with open(os.path.join(HERE, "_qc7.jsonl"), "w") as f:
        for v, d in diag_all.items():
            f.write(json.dumps(dict(variant=v, **d), ensure_ascii=False) + "\n")
    print("WROTE", out_specs)


if __name__ == "__main__":
    main()
