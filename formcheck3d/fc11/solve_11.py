"""solve_11 — 11번 푸시업 A/B 스펙 솔버 (순수 numpy, Blender 불필요).

    python3 fc11/solve_11.py
    → fc11/specs_11.json (spec + measured + qc) · fc11/_qc11.json

의도만 적는다 — 손바닥은 바닥, 발끝은 바닥, 몸통선은 A 166° / B 180°, 팔꿈치 90°.
root pitch 는 `PushupGeometry` 가 풀고, 각도는 실측으로 되읽어 QC 밴드에 태운다.
"""
import json
import os
import sys

AVSB = "/workspace/work/avsb"
sys.path.insert(0, f"{AVSB}/shared")
sys.path.insert(0, f"{AVSB}/fc01")

import balance as BAL
import qc as QC

HERE = f"{AVSB}/fc11"

BASE = dict(
    hip=-4.0, shin=4.0, torso=0.0, head=-6.0,
    arm_flex=18.0, arm_abd=10.0, elbow=95.0,
    # v4 (2026-12-03 3차 지적) — 발등을 더 세우고( ankle 20→8 = 발 기울기 49°)
    # 발가락을 살짝 내려 **발끝 살**로 딛는다(toe_ext 30°). 종전(ankle 20 · toe_ext 0)은
    # 발가락 sole 이 바닥에 완전히 접혀 발이 '주먹'처럼 보였다.
    # toe_h_m: toe_ext 30° 에서 ToeBase 관절 ~ 발끝 살 (메시 실측 73.7 mm).
    ankle=8.0, leg_out=8.0, shin_out=0.0, foot_yaw=5.0,
    toe_ext=30.0, toe_h_m=0.0737,
    # 엄지까지 매트에 눕힌 손 프리셋(손목 관절 44 mm → 엄지 CMC 43·끝 13 mm)
    fingers="floor_flat_push", body_mass_kg=75.0,
    support_mode="four_point", profile="neutral", ground="floor_flat",
    exercise="pushup_rep", hand_roll=14.0, hand_roll_R=-14.0,
    finger_scale={"index": 1.8, "middle": 1.45, "ring": 1.3, "pinky": 1.25, "thumb": 1.0},
    # 3D 팔 사슬(2026-12-03 v3) — 해부 배치. 위팔은 옆 34°·수평에서 12° 아래로 빠져
    # 팔꿈치는 몸통 뒤·옆(손보다 0.09 m 뒤, 어깨보다 0.05 m 아래), 전완은 수직에서 22° 앞으로
    # 내려와 손이 어깨 **아래·약간 뒤**(−0.14 m)에 온다. 손목 폄 68°, 손 간격 449 mm.
    arm=dict(abduct=34.0, ua_drop=12.0, fore_tilt=22.0, hand_out=0.045),
)
# hand_roll 은 손 축이 변마다 좌우 반전이라 같은 +14 가 두 손을 반대로 기울인다(오른손 너클 36°·
# 새끼 29 mm 관통) → 오른손은 −14 로 따로 준다. finger_scale 은 손가락 끝이 매트에 닿는 값
# (06 플랭크 프리셋 1.35/1.2/1.15 에서 푸시업 손목 52° 폄 시 끝이 8 mm 떴다 — 메시 실측).
# wrist · toe · palm 은 PushupGeometry.place 가 root_pitch 에 맞춰 푼다(손 축 수평 · 발가락 평평):
#   wrist 는 arm 사슬이 정한다(전완 기울기 18° → 손목 폄 72°), toe = −root_pitch,
#   palm = 월드 −Z 를 몸통 좌표로. arm 키가 없으면 종전 평면 사슬 그대로(06 플랭크 등).

SPECS = {
    "11B": dict(BASE, id="11B", variant="B", label="STRAIGHT LINE", hip=-4.0, shin=4.0,
                hl={"red": [], "green": ["LeftArm", "RightArm", "LeftForeArm", "RightForeArm"]}),
    "11A": dict(BASE, id="11A", variant="A", label="HIP SAG", hip=-22.0, shin=16.0,
                hl={"red": ["ERECTOR_SPINAE", "CORE"], "green": []}),
}

TARGET_LINE = {"11A": (160.0, 170.0), "11B": (176.0, 184.0)}


def main():
    sk = BAL.SK.load()
    geo = BAL.PushupGeometry(sk)
    out, qc_all = {}, {}
    for vid, sp in SPECS.items():
        ev = geo.evaluate(sp)
        spec = dict(ev["spec"])
        spec["id"], spec["variant"] = vid, sp["variant"]
        meas = ev["meas"]
        line = geo.body_line_std(raw=ev["body_line_deg"])
        lo, hi = TARGET_LINE[vid]
        checks = []

        def chk(name, val, ok, limit, group="해부", unit=""):
            checks.append(dict(name=name, value=round(float(val), 1), limit=limit,
                               level="PASS" if ok else "FAIL", ok=bool(ok), group=group, unit=unit))

        chk("몸통선(%.0f~%.0f°)" % (lo, hi), line, lo <= line <= hi, "[%.0f,%.0f]" % (lo, hi), unit="°")
        # 팔꿈치 밴드는 공용 QC(qc.PUSHUP_LIMITS) 하나만 본다 — 두 곳에 적으면 갈라진다.
        e_lo, e_hi = QC.PUSHUP_LIMITS["elbow_flex"]
        chk("팔꿈치 굽힘(%.0f~%.0f°)" % (e_lo, e_hi), meas["Left"]["elbow_flexion"],
            e_lo <= meas["Left"]["elbow_flexion"] <= e_hi, "[%.0f,%.0f]" % (e_lo, e_hi), unit="°")
        # 어깨 굴곡은 plank(팔 수직) 기준 75~90° — 푸시업 하단은 팔이 접혀 값이 작다.
        # 카탈로그 밴드를 그대로 걸면 정상 자세가 FAIL 이 되므로 참고값으로만 남긴다.
        chk("어깨 굴곡(참고)", meas["Left"]["shoulder_flexion"], True, "참고", unit="°")
        chk("손바닥 접지(±3mm)", ev["contacts"]["gaps_mm"]["left_hand"],
            abs(ev["contacts"]["gaps_mm"]["left_hand"]) <= 3.0, "±3", group="접지", unit="mm")
        chk("발끝 접지(±3mm)", ev["contacts"]["gaps_mm"]["left_toe"],
            abs(ev["contacts"]["gaps_mm"]["left_toe"]) <= 3.0, "±3", group="접지", unit="mm")
        chk("4점 접지", ev["contacts"]["n_in_contact"], ev["contacts"]["n_in_contact"] >= 3, ">=3", group="접지")
        chk("CoM 지지면 여유(>0)", ev["margin_mm"], ev["margin_mm"] > 0.0, ">0", group="CoM", unit="mm")

        fails = [c["name"] for c in checks if not c["ok"]]
        verdict = "PASS" if not fails else "FAIL"
        out[vid] = dict(spec=spec, measured=dict(
            body_line_deg=line, hip_height_mm=ev["hip_height_mm"],
            elbow_flexion=meas["Left"]["elbow_flexion"], shoulder_flexion=meas["Left"]["shoulder_flexion"],
            hip_flexion=meas["Left"]["hip_flexion"], torso=meas["torso_incline"],
            margin_mm=round(ev["margin_mm"], 1), contacts=ev["contacts"]["gaps_mm"],
            root_pitch=spec["root_pitch"]), qc=dict(verdict=verdict, fails=fails, checks=checks))
        qc_all[vid] = out[vid]["qc"]
        print("%s %s line=%.1f elbow=%.1f shoulder=%.1f root=%.1f hip=%.0f margin=%.0f %s"
              % (vid, verdict, line, meas["Left"]["elbow_flexion"], meas["Left"]["shoulder_flexion"],
                 spec["root_pitch"], ev["hip_height_mm"], ev["margin_mm"], fails))

    json.dump(out, open(f"{HERE}/specs_11.json", "w"), ensure_ascii=False, indent=1)
    json.dump({"qc": qc_all}, open(f"{HERE}/_qc11.json", "w"), ensure_ascii=False, indent=1)
    print("SAVED", f"{HERE}/specs_11.json")


if __name__ == "__main__":
    main()
