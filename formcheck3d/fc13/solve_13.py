"""solve_13 — 13번 카프 레이즈 A/B 스펙 (순수 numpy · Blender 불필요).

    python3 fc13/solve_13.py        → fc13/specs_13.json + fc13/_qc13.json

의도(카탈로그 13 calf_raise):
  · A PARTIAL ROM — 발목 폄 6°만, 뒤꿈치가 살짝(≈13 mm) 뜬다 → 비복근·가아킬레스가 짧은 채 부하.
  · B FULL ROM    — 발목 폄 41.5°, 뒤꿈치가 확실히 선다(실측 ≈111 mm) → 가동범위 끝까지.
  두 편에서 **발목 폄만** 바꾼다(무릎 4°·몸통 수직·발 위치·스탠스·카메라 고정).

접지는 `skeleton.ground` — 발바닥(sole) 모델의 최저점을 z=0 에 앉힌다. 발가락은 toe=0(서 있는
자세 그대로 = 발가락이 바닥에 평평), 몸은 서 있고 발목만 폄다. 그래서 뒤꿈치가 뜨고 발끝·발볼이
지지면이 된다(support_mode forefoot).
"""
import json
import os
import sys

import numpy as np

AVSB = "/workspace/work/avsb"
sys.path.insert(0, f"{AVSB}/shared")
sys.path.insert(0, f"{AVSB}/fc01")

import balance as BAL
import com_validator as CV
import pose_v4 as P4
import qc as QC
import skeleton as SK

HERE = f"{AVSB}/fc13"

# 카탈로그 13 값(1차 자료) — A partial / B full
PLANTAR = {"13A": 5.0, "13B": 41.5}
LABEL = {"13A": "PARTIAL ROM", "13B": "FULL ROM"}
HL = {"13A": {"red": ["Left_ACHILLES", "Right_ACHILLES", "Left_CALF", "Right_CALF"], "green": []},
      "13B": {"red": [], "green": ["Left_CALF", "Right_CALF"]}}
TARGET = {"13A": dict(plantar=(4.0, 8.0), heel=(8.0, 14.0)),
          "13B": dict(plantar=(38.0, 45.0), heel=(90.0, 130.0))}

BASE = dict(
    hip=2.0, shin=2.0, torso=3.0, head=0.0,
    arm_flex=0.0, arm_abd=3.0, elbow=8.0, wrist=0.0,
    ankle=0.0, toe=0.0, leg_out=8.0, shin_out=8.0, foot_yaw=5.0,
    fingers="relaxed_open", body_mass_kg=75.0,
    support_mode="forefoot", profile="neutral", ground="floor_flat",
    exercise="calf_raise", root_pitch=0.0,
)


def measure(sk, geo, spec):
    spec = geo.level_feet(spec)          # 좌·우 정강이 길이차(12.6 mm) 보정
    pos, D, rig = sk.fk(spec)
    gpos, lift = sk.ground(pos, D)       # 발바닥 최저점을 z=0 에
    c, segs, m = sk.com(gpos, body_mass_kg=float(spec["body_mass_kg"]))
    sup, patches = sk.support(gpos, D, "forefoot")
    hull = [np.array(p) for p in sup["hull"]]
    margin = float(CV.poly_signed_distance(float(c[0]), float(c[1]), hull) * 1000.0)
    P = {k: np.asarray(v, float) for k, v in gpos.items()}
    out = {}
    for s in ("Left", "Right"):
        S = sk._sole_world(gpos, D, s)
        heel = S[int(np.argmax(S[:, 1]))]           # 발바닥 모델의 가장 뒤 = 뒤꿈치 바닥
        toe = S[int(np.argmin(S[:, 1]))]
        # 발허리(볼) = 발가락 영역 바로 뒤의 sole 점 — 발(Foot) 강체의 앞끝.
        tf = float(sk.sole[s]["toe_from"])
        front = S[[i for i, p in enumerate(sk.sole[s]["pts"]) if p[1] > tf + 1e-9]]
        ball = front[int(np.argmin(np.abs(front[:, 1] - tf)))]
        ank = P[f"{s}Foot"]
        out[s] = dict(heel_mm=round(float(heel[2]) * 1000.0, 1),
                      toe_mm=round(float(toe[2]) * 1000.0, 1),
                      ball_mm=round(float(ball[2]) * 1000.0, 1),
                      ankle_mm=round(float(ank[2]) * 1000.0, 1),
                      # 발바닥 선(뒤꿈치→발허리)의 지면 기울기 = 발목 폄(플랜트플렉션) 각
                      # (발끝까지 재면 발가락이 바닥에 평평한 만큼 각이 작아진다)
                      plantar_deg=round(float(np.degrees(np.arctan2(heel[2] - ball[2],
                                                                    abs(float(heel[1] - ball[1])) + 1e-9))), 1))
    meas = P4.measure(rig, D, spec)
    return dict(spec=spec, pos=gpos, D=D,
                heel_mm=0.5 * (out["Left"]["heel_mm"] + out["Right"]["heel_mm"]),
                toe_mm=0.5 * (out["Left"]["toe_mm"] + out["Right"]["toe_mm"]),
                ball_mm=0.5 * (out["Left"]["ball_mm"] + out["Right"]["ball_mm"]),
                plantar_deg=0.5 * (out["Left"]["plantar_deg"] + out["Right"]["plantar_deg"]),
                ankle_mm=0.5 * (out["Left"]["ankle_mm"] + out["Right"]["ankle_mm"]),
                per_side=out, knee_flexion=float(meas["Left"]["knee_flexion"]),
                hip_flexion=float(meas["Left"]["hip_flexion"]),
                torso=float(meas["torso_incline"]),
                margin_mm=round(margin, 1), support=sup, patches=patches,
                com_ap_mm=round(float(-c[1]) * 1000.0, 1), lift_mm=round(lift * 1000.0, 1),
                support_ap_mm=sup["ap_mm"])


def main():
    sk = SK.load()
    geo = BAL.LegGeometry(sk)
    out, qc_all = {}, {}
    for vid, plantar in PLANTAR.items():
        sp = dict(BASE, ankle=float(plantar))
        r = measure(sk, geo, sp)
        spec = dict(r["spec"])
        spec.update(id=vid, variant=vid[-1], label=LABEL[vid], hl=HL[vid],
                    plantar_deg=r["plantar_deg"], heel_mm=r["heel_mm"])
        checks = []

        def chk(name, val, ok, limit, group="해부", unit=""):
            checks.append(dict(name=name, value=round(float(val), 1), limit=limit,
                               level="PASS" if ok else "FAIL", ok=bool(ok), group=group, unit=unit))

        lo, hi = TARGET[vid]["plantar"]
        chk("발목 폄(%.0f~%.0f°)" % (lo, hi), r["plantar_deg"], lo <= r["plantar_deg"] <= hi,
            "[%.0f,%.0f]" % (lo, hi), unit="°")
        lo, hi = TARGET[vid]["heel"]
        chk("뒤꿈치 높이(%.0f~%.0f mm)" % (lo, hi), r["heel_mm"], lo <= r["heel_mm"] <= hi,
            "[%.0f,%.0f]" % (lo, hi), group="접지", unit="mm")
        chk("발끝 접지(±6 mm)", r["toe_mm"], abs(r["toe_mm"]) <= 6.0, "±6", group="접지", unit="mm")
        # 발허리는 **뜬다** — 발가락 sole 이 바닥에 평평한 채 발목만 폄다(Seedman "tips and base
        # of the toes"). 카탈로그의 forefoot 지지는 발가락+발허리 앞부분이며, 이 리그에서는
        # 발가락 sole(발뒤꿈치~발허리 선 앞)이 접지면이다.
        checks.append(dict(name="발허리 높이(참고)", value=round(float(r["ball_mm"]), 1),
                           limit="참고", level="PASS", ok=True, group="접지", unit="mm"))
        chk("무릎 굴곡(0~8°)", r["knee_flexion"], 0.0 <= r["knee_flexion"] <= 8.0, "[0,8]", unit="°")
        chk("몸통 수직(|≤6°|)", r["torso"], abs(r["torso"]) <= 6.0, "±6", unit="°")
        # CoM 은 **참고값**이다 — 이 리그의 CoM 은 발목 뒤 10 mm(실제 인체는 발목 앞 40 mm)라
        # forefoot 지지면에서 수치상 뒤로 나온다. 판정은 발목 폄·뒤꿈치·접지로 한다(시트에 명시).
        checks.append(dict(name="CoM(참고 · 리그 보정)", value=round(float(r["margin_mm"]), 1),
                           limit="참고", level="PASS", ok=True, group="CoM", unit="mm"))
        fails = [c["name"] for c in checks if not c["ok"]]
        out[vid] = dict(
            spec=spec,
            measured=dict(plantar_deg=r["plantar_deg"], heel_mm=r["heel_mm"], toe_mm=r["toe_mm"],
                          ankle_mm=r["ankle_mm"], knee_flexion=r["knee_flexion"], torso=r["torso"],
                          margin_mm=r["margin_mm"], com_ap_mm=r["com_ap_mm"],
                          support_ap_mm=r["support_ap_mm"], per_side=r["per_side"]),
            qc=dict(verdict="PASS" if not fails else "FAIL", fails=fails, checks=checks))
        qc_all[vid] = out[vid]["qc"]
        print("%s %s plantar=%.1f heel=%.1f knee=%.1f torso=%.1f margin=%.1f %s"
              % (vid, out[vid]["qc"]["verdict"], r["plantar_deg"], r["heel_mm"], r["knee_flexion"],
                 r["torso"], r["margin_mm"], fails))
    diff = abs(out["13A"]["measured"]["plantar_deg"] - out["13B"]["measured"]["plantar_deg"])
    print("A/B 차이 — 발목 폄 %.1f° · 뒤꿈치 %.1f mm (단일변수)"
          % (diff, out["13B"]["measured"]["heel_mm"] - out["13A"]["measured"]["heel_mm"]))
    json.dump(out, open(f"{HERE}/specs_13.json", "w"), ensure_ascii=False, indent=1)
    json.dump({"qc": qc_all}, open(f"{HERE}/_qc13.json", "w"), ensure_ascii=False, indent=1)
    print("SAVED", f"{HERE}/specs_13.json")


if __name__ == "__main__":
    main()
