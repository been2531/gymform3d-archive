"""skeleton — 해석적 골격(관절 위치·CoM·자코비안). **Blender 불필요**.

`shared/HUMAN_POSE_ARCHITECTURE.md` §3.2 의 `skeleton.py` 구현체.

설계 결정(중요) — 왜 pose_v4.solve 를 그대로 부르는가
  기존 파이프라인은 각도를 `pose_v4.solve()` 로 뼈에 넣고, 그 결과를 `com_validator` 로 검사한다.
  솔버가 **다른 몸**을 모델링하면 "솔버는 맞다는데 렌더는 다르다"가 되고, 그 차이는 결국 사람이
  눈으로 고치는 땜질로 돌아온다. 그래서 여기서는 새 기하를 만들지 않고
  `pose_bl.Rig` 의 체인 계산(부모 회전 → 자식 머리)을 순수 numpy 로 재현하고
  `pose_v4.solve()` 가 만든 회전 D 를 **그대로** 적용한다.
  → 솔버의 관절 좌표 = 렌더의 관절 좌표(같은 D, 같은 rest 머리). 차이는 손가락(질량 0.6%)뿐이다.

치수: `skeleton.json` — formcheck_rig_v5.blend 에서 1회 실측(extract_skeleton.py).
질량: `com_validator.py` 의 Winter 분절 모델을 그대로 import(검증기와 솔버가 같은 몸을 본다).

좌표/각도 규약은 pose_v4 와 동일:
  hip   넙다리가 수직 아래에서 앞으로 기운 각 (0=선 자세, 90=수평, >90=골반이 무릎보다 낮다)
  shin  정강이 앞기울기 = 무릎이 발목보다 앞 = 체중부하 발목 배굴곡 요구량
  torso 골반→목 선의 앞숙임
  knee_flexion = a + b,  hip_flexion = a + torso  (실측 rig 에서 성립)
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FC01 = os.path.join(os.path.dirname(HERE), "fc01")
for p in (HERE, FC01):
    if p not in sys.path:
        sys.path.insert(0, p)

import com_validator as CV          # noqa: E402
import pose_bl as PB               # noqa: E402
import pose_v4 as P4               # noqa: E402

SKELETON_PATH = os.environ.get("FC_SKELETON", os.path.join(HERE, "skeleton.json"))

CHAIN = ["Hips", "Spine02", "Spine01", "Spine", "neck", "Head",
         "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
         "RightShoulder", "RightArm", "RightForeArm", "RightHand",
         "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
         "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase"]


class _RigStub:
    """pose_v4.solve/measure 가 요구하는 최소 인터페이스(head dict, arm 없음)."""

    def __init__(self, head):
        self.head = head
        self.arm = None          # → 손가락 데이터 없음(질량 0.6% — 솔버에서 무시)

    def apply(self, D):
        pos = {}
        for b in CHAIN:
            par = PB.PARENT[b]
            if par is None:
                pos[b] = self.head[b].copy()
            else:
                pos[b] = pos[par] + PB.q_apply(np.asarray(D[par], float), self.head[b] - self.head[par])
        self.pos = pos
        return pos


class Skeleton:
    """리그 실측 치수 기반 해석 골격(불변)."""

    def __init__(self, path=SKELETON_PATH):
        with open(path) as f:
            self.data = json.load(f)
        self.meta = self.data
        self.head = {b: np.array(v["head"], float) for b, v in self.data["bones"].items() if b in CHAIN}
        self.L = dict(self.data["segments_rep"])
        self.feet = self.data["feet"]
        self.ankle_h = {s: float(self.feet[s]["ankle"][2]) for s in ("Left", "Right")}
        # 솔(바닥 접지) 점들 — 발목 머리 기준 상대좌표(m). x 는 발 중심, y 는 뒤(+)/앞(-)
        # ★ rig 의 발가락(ToeBase) 본은 회전하지 않는다(D[ToeBase]=rq(toe)=0). 그래서 앞부분 솔은
        #   **Foot 회전 + ToeBase 머리 이동**만 받는다. 이 구분을 넣어야 뒷꿈치 띄움·지지면이
        #   렌더 메시와 맞는다(v6 실측: A 뒤꿈치 45.9 mm — 전체를 강체 회전하면 110 mm 로 틀린다).
        self.sole = {}
        for s in ("Left", "Right"):
            f = self.feet[s]
            ys = np.linspace(f["heel_y"], f["toe_y"], 13)
            xs = np.full_like(ys, f["x_mid"])
            zs = np.full_like(ys, f["sole_z"])
            zs[-2:] += 0.003          # 발끝은 살짝 들려 있다
            rel = np.stack([xs - f["ankle"][0], ys - f["ankle"][1], zs - f["ankle"][2]], axis=1)
            toe_rel_y = self.data["bones"][f"{s}ToeBase"]["head"][1] - f["ankle"][1]
            # 접지 평면은 ToeBase 머리(=중족골 두께 관절)에서 시작하지만, 체중은 그 **뒤쪽 발볼(중족골두)**
            # 까지 실린다. 리그 메시도 뒤꿈치를 들면 발볼~발끝이 바닥에 남는다(A 실측 접지 100mm).
            # 경계를 정확히 ToeBase 머리에 두면 접지가 발끝 35mm 로 과소평가되어 지지면·여유가 틀린다.
            self.sole[s] = dict(pts=rel, toe_from=toe_rel_y + 0.020)

    # ---------------------------------------------------------------- FK
    def fk(self, spec):
        """pose_v4 스펙(hip/shin/torso/arm_flex/…) → (관절좌표 dict, D, measure)."""
        rig = _RigStub(self.head)
        D = P4.solve(rig, spec)
        pos = rig.apply(D)
        return pos, D, rig

    def ground(self, pos, D):
        """솔 최저점이 z=0 이 되도록 전체를 평행이동한 좌표를 돌려준다."""
        zmin = min(float(self.foot_points(pos, D, s)[:, 2].min()) for s in ("Left", "Right"))
        return {k: v - np.array([0.0, 0.0, zmin]) for k, v in pos.items()}, -zmin

    def foot_points(self, pos, D, side):
        """포즈된 발바닥 접지 후보 점들(월드, m)."""
        return self._sole_world(pos, D, side)

    def _sole_world(self, pos, D, side):
        d = self.sole[side]
        pts = d["pts"].copy()                     # 이미 발목 머리 기준(rest 좌표계) — ankle 높이를 다시 더하면
        #                                           발이 123mm 짧아져 모델의 절대 높이가 렌더와 어긋난다
        ank0 = self.head[f"{side}Foot"]
        toe0 = self.head[f"{side}ToeBase"]
        q = np.asarray(D[f"{side}Foot"], float)
        qt = np.asarray(D[f"{side}ToeBase"], float)
        out = []
        for p in pts:
            if p[1] <= d["toe_from"] + 1e-9:      # 발가락 영역: ToeBase 강체
                out.append(pos[f"{side}ToeBase"] + PB.q_apply(qt, p + ank0 - toe0))
            else:                                  # 발 몸통: Foot 강체
                out.append(pos[f"{side}Foot"] + PB.q_apply(q, p))
        return np.array(out)

    def patches(self, pos, D, mode="dual_foot", forefoot_from_mm=-95.0):
        """support mode → {패치이름: Nx3 접지점}.

        실제 접지는 '지면에 닿은 정점'이므로 모델에서도 z 최소 + 6 mm 이내 점만 접지로 본다
        (render6.py 의 `co[:,2] < 0.006` 과 같은 규칙).
        """
        out = {}
        zmin = min(float(self._sole_world(pos, D, s)[:, 2].min()) for s in ("Left", "Right"))
        for s, key in (("Left", "left"), ("Right", "right")):
            P = self._sole_world(pos, D, s)
            rel_y = P[:, 1] - pos[f"{s}Foot"][1]
            on = P[(P[:, 2] - zmin) < 0.006]
            if mode == "forefoot":
                # 뒤꿈치가 들린 포즈에서는 접지(z<6mm) 자체가 발볼~발끝이다 — 별도 절단을 두지 않는다.
                # (절단을 두면 발 회전으로 발허리뼈가 뒤로 당겨진 상태에서 접지 일부가 잘려 지지면이 과소평가된다)
                out[f"{key}_forefoot"] = on if len(on) else P[-3:]
            else:
                out[f"{key}_foot"] = on if len(on) else P[:3]
        return out

    # ---------------------------------------------------------------- CoM
    def com(self, pos, load=None, body_mass_kg=75.0, head_top=None):
        hands = {s: pos[f"{s}Hand"] for s in ("Left", "Right")}
        feet = {}
        for s in ("Left", "Right"):
            # 발 분절 CoM: 발목~발끝 중앙 (com_validator 기본값과 동일 규칙)
            feet[s] = 0.5 * (pos[f"{s}Foot"] + pos[f"{s}ToeBase"])
        if head_top is None:
            hv = pos["Head"] - pos["neck"]
            head_top = pos["Head"] + 0.55 * hv
        c, segs, m = CV.total_com(pos, hands=hands, feet=feet, head_top=head_top,
                                  load=load, body_mass_kg=body_mass_kg)
        return c, segs, m

    # ---------------------------------------------------------------- 감도
    def sensitivity(self, spec, var, h=1.0, body_mass_kg=75.0):
        s2 = dict(spec); s2[var] = float(spec.get(var, 0.0)) + h
        s0 = dict(spec); s0[var] = float(spec.get(var, 0.0)) - h
        c2 = self.com(self.fk(s2)[0], body_mass_kg=body_mass_kg)[0]
        c0 = self.com(self.fk(s0)[0], body_mass_kg=body_mass_kg)[0]
        return float(((-c2[1]) - (-c0[1])) * 1000 / (2 * h))

    # ---------------------------------------------------------------- 지지면
    def support(self, pos, D, mode="dual_foot", forefoot_from_mm=-95.0):
        g = self.patches(pos, D, mode=mode, forefoot_from_mm=forefoot_from_mm)
        return CV.support_polygon(g), g

    def margin(self, c, sup, D_pts=None):
        hull = [np.array(p) for p in sup["hull"]]
        return float(CV.poly_signed_distance(float(c[0]), float(-(-c[1])), hull) * 1000.0)


def load(path=SKELETON_PATH):
    return Skeleton(path)


if __name__ == "__main__":
    sk = load()
    spec = dict(hip=88, shin=33, torso=40, head=-28, arm_flex=80, arm_abd=1, elbow=8,
                ankle=0, toe=0, leg_out=12, shin_out=0.0, foot_yaw=8, pelvis=0)
    pos, D, rig = sk.fk(spec)
    gpos, lift = sk.ground(pos, D)
    c, segs, m = sk.com(gpos)
    sup, g = sk.support(gpos, D, "dual_foot")
    hull = [np.array(p) for p in sup["hull"]]
    mg = CV.poly_signed_distance(float(c[0]), -float(c[1]), hull) * 1000
    meas = P4.measure(rig, D, spec)
    print("lift %.4f  CoM ap %+.1f  margin %+.1f" % (lift, -c[1] * 1000, mg))
    print("meas", json.dumps({k: meas[k] for k in ("torso_incline",)}, ensure_ascii=False),
          meas["Left"])
    print("support ap", sup["ap_mm"], "area", sup["area_cm2"])
    for v in ("torso", "hip", "shin", "arm_flex"):
        print("dCoM/d%-9s %+6.2f mm/deg" % (v, sk.sensitivity(spec, v)))
