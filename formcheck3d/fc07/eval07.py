"""eval07 — 07번 bent_over_row(벤트오버 로우) 포즈 평가기. Blender 불필요.

`solve_07` 이 스펙을 만들고, `render07`(Blender)이 **같은 함수**로 포즈를 적용한다.

한 번 평가에 일어나는 일
  ① 다리 각(hip·shin)·몸통(torso)·스탠스 → pose_v4 + spine
  ② 두 발을 바닥에 접지(`skeleton.ground`) → 중족부 y=0 정렬, 좌·우 다리 길이차 보정(level_feet)
  ③ 손목 너클 정렬(`prop_ik.twist_hand`) → **손 그립 앵커**가 바 축이 될 자리를 낸다
  ④ 바는 **환경**이 아니라 **손에 들린다** — 두 손 앵커의 중점에 축을 놓고(`Barbell.hold`) 그립 접촉을 잰다
  ⑤ 합성 CoM(몸 + 바) · 지지면 · 척추 · 그립을 재고, QC 는 `qc.evaluate(task="hold")`

A/B 는 **같은 하단**에서 시작해 상단만 다르다 —
  A(TORSO SWING): 몸통이 16° 일어난다(힙 신전) · 팔은 그대로 폄
  B(LOCKED HINGE): 몸통 각 고정 · 팔꿈치가 굽어 바를 옆구리로 당긴다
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
import math
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.join(_ROOT, "shared")
FC01 = os.path.join(_ROOT, "fc01")
FC03 = os.path.join(_ROOT, "fc03")
for _p in (SHARED, FC01, FC03, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import balance as BAL          # noqa: E402
import com_validator as CV     # noqa: E402
import equipment as EQ         # noqa: E402
import grip as GR              # noqa: E402
import pose_bl as PB           # noqa: E402
import pose_v4 as P4           # noqa: E402
import prop_ik as IK           # noqa: E402
import spine as SP             # noqa: E402
import skeleton as SK          # noqa: E402
import eval03 as E3            # noqa: E402

BODY_MASS = 75.0
BODY_HEIGHT = 1.72
PLATES = [10.0]                # 좌우 10 kg → 바 40 kg (로우 무게)
R_BAR = 0.0142                 # 올림픽 바 반지름

_GR = None


def hand_rig():
    global _GR
    if _GR is None:
        _GR = GR.HandRig()
    return _GR


STANCE = dict(leg_out_deg=8.0, shin_out_deg=2.0, foot_yaw_deg=6.0, width_mm=300.0)


def make_spec(hip, shin, torso, elbow=5.0, arm_flex=2.0, profile="neutral", palm=None,
              fingers="bar_grip", head=None):
    return dict(hip=float(hip), shin=float(shin), torso=float(torso),
                head=float(head if head is not None else -0.55 * float(torso)),
                arm_flex=float(arm_flex), arm_abd=6.0, elbow=float(elbow), wrist=0.0,
                ankle=0.0, toe=0.0, pelvis=0.0, leg_out=STANCE["leg_out_deg"],
                shin_out=STANCE["shin_out_deg"], foot_yaw=STANCE["foot_yaw_deg"],
                fingers=fingers, palm=list(palm or GR.mode_preset("pull")["palm"]),
                profile=profile)


def fk(sk, spec):
    rig = SK._RigStub(sk.head)
    D = P4.solve(rig, spec)
    D = SP.apply(D, spec["torso"], profile=spec.get("profile", "neutral"))
    pos = rig.apply(D)
    rig.D = D
    return pos, D, rig


def grounded(sk, spec):
    """FK → 두 발 접지 → 중족부 y=0. 너클 정렬까지 반영한 (pos, D)."""
    pos, D, rig = fk(sk, spec)
    pos = E3._align_midfoot(sk.ground(pos, D)[0])
    D2 = E3._apply_twist(D, sk, spec)
    if not np.allclose(D2.get("LeftHand", np.zeros(4)), D.get("LeftHand", np.zeros(4))):
        pos = E3._align_midfoot(sk.ground(E3._apply_fk_positions(sk, spec, D2), D2)[0])
    return pos, D2, rig


def evaluate(sk, spec, bar=None, body_mass_kg=BODY_MASS):
    """한 자세를 끝까지 평가 — `balance.LegGeometry.evaluate` 호환 키 + 기구/그립."""
    g = hand_rig()
    sp = BAL.LegGeometry(sk, body_mass_kg=body_mass_kg).level_feet(dict(spec))
    bar = bar or EQ.Barbell(kind="olympic", plates=list(PLATES))
    pos, D, rig = grounded(sk, sp)
    rig.pos = pos
    # ---- 바는 손에 들린다: 두 손 그립 앵커의 중점
    anc = {s: GR.anchor_world(g, s, np.asarray(pos[f"{s}Hand"], float),
                              np.asarray(D[f"{s}Hand"], float), R_BAR) for s in ("Left", "Right")}
    p = 0.5 * (anc["Left"]["point"] + anc["Right"]["point"])
    bar.hold(axis_z_m=float(p[2]), y_m=float(p[1]))
    grips = {s: (float(anc[s]["point"][0]), float(p[1]), float(p[2])) for s in ("Left", "Right")}
    sp["bar_y_m"] = round(float(p[1]), 5)
    sp["bar_z_m"] = round(float(p[2]), 5)
    sp["grip_points"] = {s: [round(float(x), 5) for x in v] for s, v in grips.items()}
    # ---- 그립 접촉
    gm, gdiag = {}, {}
    for side in ("Left", "Right"):
        wrist = np.asarray(pos[f"{side}Hand"], float)
        hand_D = np.asarray(D[f"{side}Hand"], float)
        j = GR.finger_joints(g, side, wrist, hand_D, preset=sp.get("fingers", "bar_grip"),
                             scale=GR.scale_for(R_BAR * 2000.0))
        palm_n = PB.q_apply(hand_D, -g.frame(side)["N"])
        pp = GR.palm_point_world(g, side, wrist, hand_D)
        gm[side] = GR.metrics(g, side, j, np.asarray(grips[side], float), np.array([1.0, 0.0, 0.0]),
                              R_BAR, palm_point=pp, palm_normal=palm_n)
        a = GR.anchor_world(g, side, wrist, hand_D, R_BAR)
        along = np.asarray(grips[side], float) - a["point"]
        along = along - np.array([1.0, 0.0, 0.0]) * float(along @ np.array([1.0, 0.0, 0.0]))
        gdiag[side] = dict(residual_mm=round(float(np.linalg.norm(along)) * 1000.0, 2),
                           wrist=[round(float(x), 4) for x in wrist])
    # ---- CoM(합성) · 지지면
    load = bar.load_at()
    c, segs, m_tot = sk.com(pos, load=load, body_mass_kg=body_mass_kg)
    c_body, _s, _m = sk.com(pos, body_mass_kg=body_mass_kg)
    sup, patches = sk.support(pos, D, "dual_foot")
    hull = [np.array(q) for q in sup["hull"]]
    margin = float(CV.poly_signed_distance(float(c[0]), float(c[1]), hull) * 1000.0)
    meas = P4.measure(rig, D, sp)
    spm = SP.measure(pos, sp["torso"])
    align = CV.bar_alignment(pos, c, bar)
    hip = pos["LeftUpLeg"]; knee = pos["LeftLeg"]; ank = pos["LeftFoot"]
    soles = {s: float(min(pos[f"{s}Foot"][2], pos[f"{s}ToeBase"][2])) for s in ("Left", "Right")}
    return dict(spec=sp, pos=pos, D=D, rig=rig, com=c, com_body=c_body, segs=segs, mass=m_tot,
                load=load, support=sup, patches=patches, lift_mm=0.0,
                com_ap_mm=-float(c[1]) * 1000.0, com_body_ap_mm=-float(c_body[1]) * 1000.0,
                margin_mm=margin,
                hip_back_mm=(float(hip[1]) - float(ank[1])) * 1000.0,
                hip_height_mm=(float(hip[2]) - float(ank[2])) * 1000.0,
                hip_minus_knee_mm=(float(hip[2]) - float(knee[2])) * 1000.0,
                knee_flexion=float(meas["Left"]["knee_flexion"]),
                hip_flexion=float(meas["Left"]["hip_flexion"]),
                torso=float(meas["torso_incline"]), shin=float(meas["Left"]["shin_incline"]),
                hip=float(sp["hip"]), spec_torso=float(sp["torso"]), spec_shin=float(sp["shin"]),
                shin_torso_parallel=abs(float(meas["torso_incline"]) - float(meas["Left"]["shin_incline"])),
                support_ap=sup["ap_mm"], support_center=sup["ap_center_mm"],
                ref_ap=float(sup["patches"]["left_foot"]["ap_center_mm"]),
                ankle_deg=float(sp.get("ankle", 0.0)), soles_mm=soles,
                bar=bar, bar_grips=grips, bar_align=align, grip=gm, grip_diag=gdiag,
                spine=spm, arm={}, meas=meas)
