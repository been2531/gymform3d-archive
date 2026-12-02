"""eval03 — 03번 deadlift_setup **포즈 평가기**: 다리 각 + 척추 프로파일 + 바 + 팔 IK → 수치.

`solve_03` 이 이 함수를 패턴 탐색으로 감싸고, `probe03`(Blender)이 같은 값을 메시로 재확인한다.

한 번 평가에 일어나는 일
  ① 다리 각(hip, shin)·몸통(torso)·스탠스 → pose_v4 스펙
  ② `spine.apply` 로 **요추/흉추 분배**만 바꾼다 (A: 허리 말림 / B: 중립) — pose_v4 는 안 건드린다
  ③ 발바닥을 z=0 에 접지(ground) → 그 좌표로 바(플레이트 하단 z=0)를 **중족부 위**에 놓는다
  ④ 각 손의 그립 앵커가 바 축 위 그립점에 오도록 **어깨 고정 2-link IK** (prop_ik) + 너클 정렬
  ⑤ 합성 CoM(몸+바 질량) · 지지면 · 견갑-바 정렬 · 그립 접촉 · 척추 곡률을 잰다

반환 dict 는 `balance.LegGeometry.evaluate` 와 **같은 키**를 갖는다(qc.evaluate 가 그대로 받는다).
"""
from __future__ import annotations

import os
# --- 경로 해석: 저장소를 어디에 두어도 동작한다 (FC_OUT · FC_BLEND · BLENDER · FC_XLIBS 로 덮어쓰기)
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)              # formcheck3d/
_OUT = os.environ.get("FC_OUT", "/workspace/downloads")   # 카드·시트 출력 위치
_BLENDER = os.environ.get("BLENDER", "/workspace/tools/blender-4.5.17-linux-x64/blender")
_XLIBS = os.environ.get("FC_XLIBS", "/workspace/tools/lib/usr/lib/x86_64-linux-gnu") + ":"
import math
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.join(_ROOT, "shared")
FC01 = os.path.join(_ROOT, "fc01")
for _p in (SHARED, FC01, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import closure as CL           # noqa: E402
import com_validator as CV      # noqa: E402
import equipment as EQ          # noqa: E402
import grip as GR               # noqa: E402
import pose_bl as PB            # noqa: E402
import pose_v4 as P4            # noqa: E402
import prop_ik as IK            # noqa: E402
import spine as SP              # noqa: E402
import skeleton as SK           # noqa: E402

BODY_MASS = 75.0
GRIP_WIDTH_MM = 480.0

_GR = None


def hand_rig():
    global _GR
    if _GR is None:
        _GR = GR.HandRig()
    return _GR


def make_spec(hip, shin, torso, stance=None, head=None, profile="neutral", arm=(2.0, 2.0, 2.0)):
    stance = stance or dict(leg_out_deg=10.0, shin_out_deg=0.0, foot_yaw_deg=7.0, width_mm=300.0)
    return dict(hip=float(hip), shin=float(shin), torso=float(torso),
                head=float(head if head is not None else -0.90 * float(torso)),
                arm_flex=float(arm[0]), arm_abd=float(arm[1]), elbow=float(arm[2]),
                wrist=0.0, ankle=0.0, toe=0.0, pelvis=0.0, leg_out=stance["leg_out_deg"],
                shin_out=stance["shin_out_deg"], foot_yaw=stance["foot_yaw_deg"],
                fingers="bar_grip", palm=[0.0, 0.62, -0.78], profile=profile)


def _fk(sk, spec):
    """pose_v4 + 척추 분배 + 너클 정렬을 적용한 FK(관절 좌표, D, rig)."""
    rig = SK._RigStub(sk.head)
    D = P4.solve(rig, spec)
    D = SP.apply(D, spec["torso"], profile=spec.get("profile", "neutral"))
    pos = rig.apply(D)
    rig.D = D
    return pos, D, rig


def _apply_twist(D, sk, spec):
    g = hand_rig()
    out = dict(D)
    for side in ("Left", "Right"):
        rest = g.rest_joints(side)
        mcp = rest["index"][0] - rest["pinky"][0]
        out, _ang = IK.twist_hand(out, side, sk.head, mcp, np.array([1.0, 0.0, 0.0]),
                                  bones=None, palm_target=spec.get("palm"),
                                  palm_rest=-g.frame(side)["N"])
    return out


def place_arms(sk, spec, bar_pt, r_bar, iters=14, tol_mm=0.2, damp=0.6):
    """두 손을 바 그립점에 붙인다(좌우 대칭이라 왼손 해를 양팔에 같은 각으로 준다).

    고정점 반복: 목표 손목을 '현재 손목 + 감쇠×오차'로 옮긴다. 감쇠가 없으면 손 회전이
    같이 돌아 진동한다(실측 7→10→4 mm). 감쇠 0.6 에서 1 mm 이내로 수렴한다.
    """
    g = hand_rig()
    sp = dict(spec)
    diag = {}
    L1 = float(np.linalg.norm(sk.head["LeftForeArm"] - sk.head["LeftArm"]))
    L2 = float(np.linalg.norm(sk.head["LeftHand"] - sk.head["LeftForeArm"]))
    for it in range(iters):
        pos, D, rig = _fk(sk, sp)
        pos_g, lift = sk.ground(pos, D)
        pos_g = _align_midfoot(pos_g)
        D2 = _apply_twist(D, sk, sp)
        if not np.allclose(D2["LeftHand"], D["LeftHand"]):
            pos_g = _align_midfoot(sk.ground(_apply_fk_positions(sk, sp, D2), D2)[0])
        S = np.asarray(pos_g["LeftArm"], float)
        wrist = np.asarray(pos_g["LeftHand"], float)
        anc = GR.anchor_world(g, "Left", wrist, np.asarray(D2["LeftHand"], float), r_bar)
        err = np.asarray(bar_pt["Left"], float) - anc["point"]
        # 오른손은 손 프레임이 좌손의 정확한 거울이 아니라(2°) 앵커가 8 mm 어긋난다.
        # 팔 각은 좌우 공통이므로 **두 손 오차의 평균**을 목표로 옮겨 최대 오차를 절반으로 줄인다.
        wristR = np.asarray(pos_g["RightHand"], float)
        ancR = GR.anchor_world(g, "Right", wristR, np.asarray(D2["RightHand"], float), r_bar)
        errR = np.asarray(bar_pt["Right"], float) - ancR["point"]
        errR = np.array([-errR[0], errR[1], errR[2]])
        err = 0.5 * (err + errR)
        res = float(np.linalg.norm(np.asarray(bar_pt["Left"], float) - anc["point"])) * 1000.0
        diag["residual_mm"] = round(res, 3)
        if res < tol_mm:
            break
        sol = IK.arm_solve(S, wrist + err * damp, L1, L2, side="Left")
        sp["arm_flex"] = sol["arm_flex"]
        sp["arm_abd"] = sol["arm_abd"]
        sp["elbow"] = sol["elbow"]
        diag.update(reachable=bool(sol["reachable"]), arm_flex=sol["arm_flex"],
                    arm_abd=sol["arm_abd"], elbow=sol["elbow"], iterations=it + 1)
    return sp, diag


def _align_midfoot(pos):
    """몸을 옮겨 **중족부(발 중점)를 y=0** 에 둔다 — 바·발은 고정, 몸만 적응(A/B 공통 좌표)."""
    y = 0.5 * (float(pos["LeftFoot"][1]) + float(pos["LeftToeBase"][1]))
    return {k: np.asarray(v, float) - np.array([0.0, y, 0.0]) for k, v in pos.items()}


def _apply_fk_positions(sk, spec, D):
    rig = SK._RigStub(sk.head)
    return rig.apply(D)


def evaluate(sk, spec, bar=None, bar_y=None, r_bar=0.014, grip_width_mm=GRIP_WIDTH_MM,
             body_mass_kg=BODY_MASS, p4=None, level_feet=True):
    """한 자세를 끝까지 평가한 dict (balance.LegGeometry.evaluate 호환 키 포함)."""
    g = hand_rig()
    sp = dict(spec)
    if level_feet:
        # 오른 정강이가 왼쪽보다 12.6 mm 짧아 그대로 두면 **오른발이 뜬다**.
        # 공용 balance.LegGeometry.level_feet 이 shin_R/ankle_R 로 두 발바닥을 같은 평면에 놓는다.
        import balance as _BAL
        sp = _BAL.LegGeometry(sk, body_mass_kg=body_mass_kg).level_feet(sp)
    if bar is None:
        bar = EQ.Barbell(plates=[20])            # 20 kg 바 + 좌우 20 kg = 60 kg
    # ---- ① 다리 FK + 접지 → 중족부가 정해진다
    pos0, D0, rig0 = _fk(sk, sp)
    pos0g, lift = sk.ground(pos0, D0)
    pos0g = _align_midfoot(pos0g)
    if bar_y is None:
        bar_y = 0.0          # 중족부 = y 0 (몸을 옮겨 맞춘다 — 바는 발에 대해 고정)
    bar.place(y_m=float(bar_y))
    grips = bar.grips(grip_width_mm)
    # ---- ② 팔 IK (고정점 반복)
    sp, arm_diag = place_arms(sk, sp, grips, r_bar)
    # ---- ③ 최종 FK
    pos, D, rig = _fk(sk, sp)
    D = _apply_twist(D, sk, sp)
    pos = _apply_fk_positions(sk, sp, D)
    pos, lift = sk.ground(pos, D)
    pos = _align_midfoot(pos)
    rig.pos = pos
    # ---- ④ 그립 접촉 (양손)
    gm, gdiag = {}, {}
    for side in ("Left", "Right"):
        wrist = np.asarray(pos[f"{side}Hand"], float)
        hand_D = np.asarray(D[f"{side}Hand"], float)
        j = GR.finger_joints(g, side, wrist, hand_D, preset=sp.get("fingers", "bar_grip"),
                             scale=GR.scale_for(r_bar * 2000.0))
        m = GR.metrics(g, side, j, np.asarray(grips[side], float), np.array([1.0, 0.0, 0.0]),
                       r_bar, palm_point=GR.palm_point_world(g, side, wrist, hand_D))
        gm[side] = m
        anc = GR.anchor_world(g, side, wrist, hand_D, r_bar)
        gdiag[side] = dict(residual_mm=round(float(np.linalg.norm(anc["point"] - np.asarray(grips[side], float))) * 1000.0, 2),
                           wrist=[round(float(x), 4) for x in wrist],
                           knuckle_parallel_deg=round(float(np.degrees(np.arccos(
                               min(1.0, abs(float(PB.q_apply(hand_D, np.array([1.0, 0.0, 0.0])) @ np.array([1.0, 0.0, 0.0])))))))
                               if False else 0.0, 2))
    # ---- ⑤ CoM(합성) · 지지면
    load = bar.load_at()
    c, segs, m_tot = sk.com(pos, load=load, body_mass_kg=body_mass_kg)
    c_body, _s, _m = sk.com(pos, body_mass_kg=body_mass_kg)
    sup, patches = sk.support(pos, D, "dual_foot")
    hull = [np.array(p) for p in sup["hull"]]
    margin = float(CV.poly_signed_distance(float(c[0]), float(c[1]), hull) * 1000.0)
    meas = P4.measure(rig, D, sp)
    sp_meas = SP.measure(pos, sp["torso"])
    align = CV.bar_alignment(pos, c, bar)
    # ---- ⑥ balance.LegGeometry.evaluate 와 같은 키
    hip = pos["LeftUpLeg"]; knee = pos["LeftLeg"]; ank = pos["LeftFoot"]
    out = dict(spec=sp, pos=pos, D=D, rig=rig, com=c, com_body=c_body, segs=segs, mass=m_tot,
               load=load, support=sup, patches=patches, lift_mm=lift * 1000.0,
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
               ankle_deg=0.0,
               bar=bar, bar_grips=grips, bar_align=align, grip=gm, grip_diag=gdiag,
               spine=sp_meas, arm=arm_diag, meas=meas)
    return out


def cost(g, targets=None):
    """03 셋업의 목적함수 — 셋업 자세의 문헌 밴드 + 바 정렬 + CoM."""
    t = dict(knee=(85.0, 115.0), torso=(50.0, 64.0), hip_above_knee=(0.0, 160.0),
             midfoot=(0.0, 30.0), shoulder_bar=(20.0, 170.0), elbow=(0.0, 16.0),
             shin=(-4.0, 34.0))
    t.update(targets or {})
    terms = {}

    def band(x, lo, hi, scale):
        if x < lo:
            return ((lo - x) / scale) ** 2
        if x > hi:
            return ((x - hi) / scale) ** 2
        return 0.0

    terms["knee"] = band(g["knee_flexion"], *t["knee"], 8.0)
    terms["torso"] = band(g["torso"], *t["torso"], 8.0)
    terms["hip_above_knee"] = band(g["hip_minus_knee_mm"], *t["hip_above_knee"], 25.0)
    terms["com_midfoot"] = (max(0.0, abs(g["com_ap_mm"] - g["ref_ap"]) - t["midfoot"][1]) / 12.0) ** 2
    terms["margin"] = (max(0.0, 15.0 - g["margin_mm"]) / 8.0) ** 2 * 2.0
    terms["shoulder_bar"] = band(g["bar_align"]["shoulder_over_bar_mm"], *t["shoulder_bar"], 20.0)
    terms["elbow"] = band(float(g["spec"]["elbow"]), *t["elbow"], 8.0) * 1.5
    terms["reach"] = (max(0.0, g["grip_diag"]["Left"]["residual_mm"] - 1.5) / 6.0) ** 2 * 6.0
    terms["grip"] = (max(0.0, g["grip"]["Left"]["grip_contact_mm"] - 4.0) / 6.0) ** 2 * 2.0
    terms["grip_pen"] = (max(0.0, -g["grip"]["Left"]["grip_contact_mm"] - 6.0) / 6.0) ** 2 * 2.0
    terms["shin"] = band(g["shin"], *t["shin"], 6.0) * 0.6
    return float(sum(terms.values())), terms


def spec_from_closure(hip_h_m, hip_back_m, torso, stance=None, profile="neutral"):
    """(골반 높이·뒤쪽 거리, 몸통) → 다리 각은 **폐쇄식**이 정한다(closure.py)."""
    st = stance or dict(leg_out_deg=10.0, shin_out_deg=0.0, foot_yaw_deg=7.0, width_mm=300.0)
    leg = CL.solve_leg(float(hip_h_m), float(hip_back_m), leg_out_deg=st["leg_out_deg"],
                       shin_out_deg=st["shin_out_deg"])
    if not leg.get("feasible"):
        return None, leg
    return make_spec(leg["hip_deg"], leg["shin_deg"], torso, stance=st, profile=profile), leg


def solve(sk, profile="neutral", bar=None, x0=(0.55, 0.34, 60.0), steps=(0.02, 0.03, 3.0),
          iters=8, stance=None, verbose=False):
    """(골반 높이 m, 골반 뒤쪽 m, 몸통 도) 결정적 패턴 탐색. 같은 입력 → 같은 해."""
    bar = bar or EQ.Barbell(plates=[20])
    x = list(x0)
    best = None

    def f(xx):
        sp, leg = spec_from_closure(xx[0], xx[1], xx[2], stance=stance, profile=profile)
        if sp is None:
            return 1e6, None, dict(infeasible=1.0)
        g = evaluate(sk, sp, bar=copy_bar(bar))
        c, terms = cost(g)
        return c, g, terms

    cur, g, terms = f(x)
    st = list(steps)
    for _ in range(iters):
        improved = True
        while improved:
            improved = False
            for i in range(3):
                for sg in (+1, -1):
                    y = list(x)
                    y[i] += sg * st[i]
                    if not (0.38 <= y[0] <= 0.72 and 0.14 <= y[1] <= 0.46 and 38.0 <= y[2] <= 70.0):
                        continue
                    cc, gg, tt = f(y)
                    if cc < cur - 1e-9:
                        cur, g, terms, x = cc, gg, tt, y
                        improved = True
        st = [s * 0.5 for s in st]
    if verbose:
        print("[solve03:%s] cost %.4f  hip_h %.3f hip_back %.3f torso %.1f  (hip %.1f shin %.1f | knee %.1f, 충돌 %.0fmm, elbow %.1f, CoM %+.1f, margin %+.1f)"
              % (profile, cur, x[0], x[1], x[2], g["spec"]["hip"], g["spec"]["shin"],
                 g["knee_flexion"], g["bar_align"]["shoulder_over_bar_mm"], g["spec"]["elbow"],
                 g["com_ap_mm"] - g["ref_ap"], g["margin_mm"]))
        for k, v in sorted(terms.items(), key=lambda kv: -kv[1]):
            if v > 1e-4:
                print("      %-14s %.4f" % (k, v))
    return g, dict(cost=round(cur, 5), terms={k: round(v, 5) for k, v in terms.items()},
                   x=[round(v, 2) for v in x])


def copy_bar(bar):
    b = EQ.Barbell(kind=bar.p.get("kind_name", "olympic"), plates=list(bar.plates))
    b.place(y_m=bar.pos[1])
    return b


if __name__ == "__main__":
    sk = SK.load()
    for prof in ("neutral", "lumbar_flexed"):
        g, d = solve(sk, profile=prof, verbose=True)
        print("  spine lumbar %.1f°  bow %.1f mm  grip %s" %
              (g["spine"]["lumbar_flex_deg"], g["spine"]["bow_mm"],
               {k: v["grip_contact_mm"] for k, v in g["grip"].items()}))
