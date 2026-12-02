"""frontal_pose — 02번 전두면(무릎 안쪽 모임) 포즈. **발·골반을 움직이지 않는다.**

왜 공용 `pose_v4.solve` 의 valgus 를 그대로 쓰지 않는가
  pose_v4 의 valgus 는 넙다리를 수평축 둘레로 돌린 뒤 **정강이를 정강이 자신의 축 둘레로** 되돌려
  발목의 '안쪽(x) 좌표'만 맞춘다. 전두면 각이 커지면(02 A = 8~12°) 발목이 앞뒤·위아래로 함께 밀려
  실측 hip_back 148→223 mm, 무릎 굴곡 130→120° 로 시상면 자세 자체가 흐트러졌다
  (02번 스펙의 held_constant '깊이·몸통·발 간격·발목 x 고정' 위반).

  전두면 변수만 움직이는 정확한 방법:
    hip · ankle 을 고정한 채 **무릎을 hip→ankle 축 둘레로 회전**한다.
    회전축 위의 두 점(hip·ankle)까지의 거리는 회전이 보존하므로 |femur|·|shin| 이 그대로다
    → 발목·골반·발 접지가 한 밀리미터도 움직이지 않고 무릎만 안쪽으로 들어온다(동적 valgus).
    대퇴 내회전은 새 넙다리 축 둘레 트위스트(무릎 위치 불변)로 준다.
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

HERE = _HERE
FC01 = os.path.join(_ROOT, "fc01")
SHARED = os.path.join(_ROOT, "shared")
for _p in (FC01, SHARED, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pose_bl as PB        # noqa: E402
import pose_v4 as P4        # noqa: E402


def _n(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def _rot(v, axis, deg):
    """로드리게스 회전."""
    a = _n(axis)
    t = math.radians(deg)
    return (v * math.cos(t) + np.cross(a, v) * math.sin(t)
            + a * float(np.dot(a, v)) * (1.0 - math.cos(t)))


def _pos(rig, D, bone):
    """pose_bl.Rig.apply 와 같은 체인 계산(머리 좌표만)."""
    H = rig.head
    out = {}
    for b in ("Hips", "LeftUpLeg", "LeftLeg", "LeftFoot", "RightUpLeg", "RightLeg", "RightFoot"):
        par = PB.PARENT[b]
        if par is None:
            out[b] = np.asarray(H[b], float).copy()
        else:
            out[b] = out[par] + PB.q_apply(np.asarray(D[par], float), np.asarray(H[b], float) - np.asarray(H[par], float))
    return out


def solve(rig, spec):
    """pose_v4.solve + 전두면 보정(valgus·femur_rot·foot_roll). 반환 D."""
    s0 = {k: v for k, v in spec.items() if k not in ("valgus", "femur_rot", "foot_roll")}
    D = P4.solve(rig, s0)
    valgus = float(spec.get("valgus", 0.0) or 0.0)
    femur_rot = float(spec.get("femur_rot", 0.0) or 0.0)
    foot_roll = float(spec.get("foot_roll", 0.0) or 0.0)
    H = rig.head

    for s, sg in (("Left", 1), ("Right", -1)):
        th_rest = _n(np.asarray(H[f"{s}Leg"]) - np.asarray(H[f"{s}UpLeg"]))
        sh_rest = _n(np.asarray(H[f"{s}Foot"]) - np.asarray(H[f"{s}Leg"]))
        if abs(valgus) > 1e-9:
            P = _pos(rig, D, s)
            hip, knee, ank = P[f"{s}UpLeg"], P[f"{s}Leg"], P[f"{s}Foot"]
            axis = _n(ank - hip)
            # 부호: 무릎 x 를 몸통 쪽(안쪽)으로 옮기는 방향
            k1 = _rot(knee - hip, axis, +valgus) + hip
            k2 = _rot(knee - hip, axis, -valgus) + hip
            knee_new = k1 if (sg * (k1[0] - k2[0])) < 0 else k2
            D[f"{s}UpLeg"] = PB.q_from_two(th_rest, _n(knee_new - hip))
            D[f"{s}Leg"] = PB.q_from_two(sh_rest, _n(ank - knee_new))
            th_world = _n(knee_new - hip)
        else:
            th_world = PB.q_apply(np.asarray(D[f"{s}UpLeg"], float), th_rest)
        if abs(femur_rot) > 1e-9:
            # 대퇴 내회전: 넙다리 축 둘레 트위스트(무릎 위치 불변) — 슬개골이 안쪽을 본다
            D[f"{s}UpLeg"] = PB.q_mul(PB.rq(-sg * femur_rot, _n(th_world)), D[f"{s}UpLeg"])
        if abs(foot_roll) > 1e-9:
            D[f"{s}Foot"] = PB.q_mul(PB.rq(sg * foot_roll, "y"), D[f"{s}Foot"])
    return D


def measure_frontal(rig, D):
    """전두면 실측 — 무릎·발목·골반 위치(mm)와 전두 기울기(도)."""
    P = _pos(rig, D, "")
    out = {}
    for s, sg in (("Left", 1), ("Right", -1)):
        hip, knee, ank = P[f"{s}UpLeg"], P[f"{s}Leg"], P[f"{s}Foot"]
        th = knee - hip
        sh = ank - knee
        out[s] = dict(
            knee_x_mm=round(float(knee[0]) * 1000, 1),
            ankle_x_mm=round(float(ank[0]) * 1000, 1),
            hip_x_mm=round(float(hip[0]) * 1000, 1),
            knee_medial_mm=round(sg * (float(knee[0]) - float(ank[0])) * 1000, 1),
            femur_abduct_deg=round(sg * math.degrees(math.atan2(float(th[0]), math.hypot(float(th[1]), float(th[2])))), 2),
            shank_frontal_deg=round(sg * math.degrees(math.atan2(float(sh[0]),
                                                                math.hypot(float(sh[1]), float(sh[2])))), 2),
        )
    out["knee_gap_mm"] = round(float(P["LeftLeg"][0] - P["RightLeg"][0]) * 1000, 1)
    out["ankle_gap_mm"] = round(float(P["LeftFoot"][0] - P["RightFoot"][0]) * 1000, 1)
    out["hip_gap_mm"] = round(float(P["LeftUpLeg"][0] - P["RightUpLeg"][0]) * 1000, 1)
    return out
