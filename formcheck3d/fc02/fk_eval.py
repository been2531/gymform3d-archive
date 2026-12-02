"""fk_eval — 공용 `balance.LegGeometry.evaluate` 의 **전두면 확장 복제** (02번 전용).

왜 복제하나
  `shared/balance.LegGeometry.evaluate` 는 스펙을 hip/shin/torso/arm/elbow/ankle/leg_out/shin_out/
  foot_yaw 로만 조립한다 — 01번(시상면 동작)에는 전두면 자유도가 필요 없었기 때문이다.
  02번의 변수는 `valgus`(무릎 안쪽 모임) · `femur_rot`(대퇴 내회전) · `foot_roll`(발 회전/아치) 이므로
  같은 FK(`pose_v4.solve`)에 그 세 값을 **그대로 넘겨야** 솔버가 보는 몸과 렌더의 몸이 같아진다.

  공용 파일은 손대지 않는다(01번 게이트·테스트가 그대로 돌아야 한다). 여기서는 `sk.fk(spec)` →
  `sk.ground` → `sk.com` → `sk.support` → `ref_ap_of` 라는 **같은 순서**를 그대로 밟고,
  `balance.evaluate` 가 돌려주는 dict 키를 그대로 채운다(qc.evaluate 가 읽는 키 전부).
"""
from __future__ import annotations

# --- 경로 해석: 저장소를 어디에 두어도 동작한다 (FC_OUT · FC_BLEND · BLENDER · FC_XLIBS 로 덮어쓰기)
import os
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)              # formcheck3d/
_OUT = os.environ.get("FC_OUT", "/workspace/downloads")   # 카드·시트 출력 위치
_BLENDER = os.environ.get("BLENDER", "/workspace/tools/blender-4.5.17-linux-x64/blender")
_XLIBS = os.environ.get("FC_XLIBS", "/workspace/tools/lib/usr/lib/x86_64-linux-gnu") + ":"
import math
import sys

import numpy as np

SHARED = os.path.join(_ROOT, "shared")
if SHARED not in sys.path:
    sys.path.insert(0, SHARED)

import balance as BAL          # noqa: E402
import skeleton as SK          # noqa: E402
import frontal_pose as FP      # noqa: E402

_measure = BAL._measure


def full_spec(prob, hip, shin, torso, arm_flex, elbow, ankle, head=None, **extra):
    """솔버 해 + 전두면 자유도 → pose_v4 스펙(렌더와 같은 키)."""
    stance = prob["stance"]
    spec = dict(hip=float(hip), shin=float(shin), torso=float(torso),
                head=float(head if head is not None else -0.90 * float(torso)),
                arm_flex=float(arm_flex), arm_abd=1.0, elbow=float(elbow), wrist=0.0,
                ankle=float(ankle), toe=0.0, pelvis=0.0,
                leg_out=stance["leg_out_deg"], shin_out=stance["shin_out_deg"],
                foot_yaw=stance["foot_yaw_deg"], fingers="relaxed_open")
    for k in ("valgus", "femur_rot", "foot_roll", "shin_L", "shin_R", "ankle_L", "ankle_R"):
        if k in extra and extra[k] is not None:
            spec[k] = float(extra[k])
    return spec


def evaluate(prob, hip, shin, torso, arm_flex, elbow, ankle, head=None, geo=None, **extra):
    """balance.LegGeometry.evaluate 와 같은 반환. 전두면 자유도(valgus·femur_rot·foot_roll) 포함."""
    geo = geo or BAL.LegGeometry(SK.load(), float(prob["subject"].get("mass_kg", 75.0)))
    spec = full_spec(prob, hip, shin, torso, arm_flex, elbow, ankle, head, **extra)
    spec = geo.level_feet(spec)
    # sk.fk 와 같은 몸이되 전두면은 frontal_pose 로 푼다(공용 sk.fk 는 pose_v4.solve 고정).
    rig = SK._RigStub(geo.sk.head)
    D = FP.solve(rig, spec)
    pos = rig.apply(D)
    ms = _measure(rig, D, spec) if _measure else None
    gpos, lift = geo.sk.ground(pos, D)
    c, segs, m = geo.sk.com(gpos, body_mass_kg=geo.body_mass_kg)
    sup, patches = geo.sk.support(gpos, D, prob["contact_mode"])
    hull = [np.array(p) for p in sup["hull"]]
    margin = float(SK.CV.poly_signed_distance(float(c[0]), float(c[1]), hull) * 1000.0)
    if ms is None:
        ms = {"Left": dict(knee_flexion=float(hip) + float(shin), hip_flexion=float(hip) + float(torso),
                           shin_incline=float(shin)), "torso_incline": float(torso)}
    hipj, knee, ank = gpos["LeftUpLeg"], gpos["LeftLeg"], gpos["LeftFoot"]
    out = dict(spec=spec, pos=gpos, D=D, rig=rig, com=c, segs=segs, mass=m,
               support=sup, patches=patches, lift_mm=lift * 1000.0,
               com_ap_mm=-float(c[1]) * 1000.0, margin_mm=margin,
               hip_back_mm=(hipj[1] - ank[1]) * 1000.0,
               hip_height_mm=(hipj[2] - ank[2]) * 1000.0,
               hip_minus_knee_mm=(hipj[2] - knee[2]) * 1000.0,
               knee_flexion=float(ms["Left"]["knee_flexion"]),
               hip_flexion=float(ms["Left"]["hip_flexion"]),
               torso=float(ms["torso_incline"]), shin=float(ms["Left"]["shin_incline"]),
               hip=float(hip), spec_torso=float(torso), spec_shin=float(shin),
               shin_torso_parallel=abs(float(ms["torso_incline"]) - float(ms["Left"]["shin_incline"])),
               support_ap=sup["ap_mm"], support_center=sup["ap_center_mm"],
               ref_ap=BAL.ref_ap_of(sup, prob["contact_mode"]), ankle_deg=float(ankle))
    return out


def frontal_metrics(g):
    """전두면 지표 — frontal_pose.measure_frontal 과 같은 식(솔버 모델 · 렌더 메시 공통).

    · knee_medial_mm = 무릎중심 x − 발목중심 x  (B = 0, A 는 음수 = 무릎이 안쪽)
    · femur_abduct_deg = 힙→무릎이 바깥으로 벌어진 각 (B = leg_out 12°, A 는 그만큼 줄어든다)
    · shank_frontal_deg = 무릎→발목이 바깥으로 벌어진 각 (발목 고정한 채 무릎이 들어오면 +)
    · knee_over_ball_mm = 무릎중심 x − 발볼(ToeBase)중심 x  ← 02 표준의 '2번째 발가락 선' 오프셋
    """
    P = g["pos"]
    out = {}
    for s, sg in (("Left", 1.0), ("Right", -1.0)):
        hip, knee, ank, ball = P[f"{s}UpLeg"], P[f"{s}Leg"], P[f"{s}Foot"], P[f"{s}ToeBase"]
        out[f"{s}_knee_x_mm"] = round(float(knee[0]) * 1000, 1)
        out[f"{s}_knee_medial_mm"] = round(sg * (float(knee[0]) - float(ank[0])) * 1000, 1)
        out[f"{s}_knee_over_ball_mm"] = round(sg * (float(knee[0]) - float(ball[0])) * 1000, 1)
        th, sh = knee - hip, ank - knee
        out[f"{s}_femur_frontal_deg"] = round(sg * math.degrees(
            math.atan2(float(th[0]), math.hypot(float(th[1]), float(th[2])))), 2)
        out[f"{s}_shank_frontal_deg"] = round(sg * math.degrees(
            math.atan2(float(sh[0]), math.hypot(float(sh[1]), float(sh[2])))), 2)
    out["knee_gap_mm"] = round(float(P["LeftLeg"][0] - P["RightLeg"][0]) * 1000, 1)
    out["ankle_gap_mm"] = round(float(P["LeftFoot"][0] - P["RightFoot"][0]) * 1000, 1)
    out["hip_gap_mm"] = round(float(P["LeftUpLeg"][0] - P["RightUpLeg"][0]) * 1000, 1)
    return out
