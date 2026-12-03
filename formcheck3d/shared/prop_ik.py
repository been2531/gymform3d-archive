"""prop_ik — 손-기구 IK (팔 2-link + 손목 정렬 + 그립 고정점). Blender 불필요.

`HUMAN_POSE_ARCHITECTURE.md` §3.7 단계 3~4 구현체.

문제: `pose_v4` 는 팔 각도(arm_flex·arm_abd·elbow)를 **입력**으로 받는다. 그래서 바를 먼저
놓으면 손이 바에 붙지 않는다(허공 그립·관통). 여기서는 반대로 **바가 먼저 있고 손이 거기 붙는다**:

    ① 바 축 위의 그립점 1개(점 + 축 방향)를 목표로 준다
    ② 손 로컬 그립 앵커(`grip.anchor_local`)가 그 점에 오도록 **손목 목표**를 계산
    ③ 어깨 고정 2-link 해석 IK 로 (arm_flex, arm_abd, elbow) 를 푼다   ← 닫힌 식, 반복 없음
    ④ 손 회전(hand_D)이 ③에 따라 바뀌므로 2~3회 고정점 반복       ← §3.8 자세↔소품 순환
    ⑤ 너클 선이 바 축과 평행하도록 손목 축 둘레 트위스트만 보정 (`twist_hand`)

pose_v4 의 팔 규약(월드 방향 목표)을 그대로 따른다:
    u(위팔) = normalize([lat, -sin f, -cos f]),  f(아래팔) = normalize([lat, -sin(f+e), -cos(f+e)])
    lat = sign_side · sin(arm_abd)
    손목(= {side}Hand 머리) = 어깨 + L1·u + L2·f
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FC01 = os.path.join(os.path.dirname(HERE), "fc01")
for _p in (HERE, FC01):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pose_bl as PB          # noqa: E402

SIGN = {"Left": 1.0, "Right": -1.0}


def _n(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def dir_at(deg, lat):
    """pose_v4.dir_at 과 **같은** 방향(월드)."""
    r = math.radians(float(deg))
    return _n(np.array([float(lat), -math.sin(r), -math.cos(r)]))


def arm_forward(shoulder, flex, abd, elbow, L1, L2, side="Left"):
    """(각도) → 손목 위치. pose_v4 의 팔 체인과 같은 식."""
    lat = SIGN[side] * math.sin(math.radians(abd))
    u = dir_at(flex, lat)
    f = dir_at(flex + elbow, lat)
    return np.asarray(shoulder, float) + L1 * u + L2 * f, u, f


def arm_solve(shoulder, target, L1, L2, side="Left", branch=-1, lat_max=0.75):
    """어깨 고정 2-link 해석 IK → (arm_flex, arm_abd, elbow) [deg].

    branch=−1(기본): 팔꿈치가 어깨-손목 선보다 **뒤** = 아래팔이 앞으로 접히는 자연 굽힘.
      (pose_v4 규약은 f2 = f1 + elbow 이므로, 굽힐수록 아래팔이 앞으로 간다 → 팔꿈치는 선 뒤쪽)
    branch=+1: 반대 해(팔꿈치가 앞 — 뒤로 젖힌 팔).
    반환 dict 에 residual_mm·reachable 을 넣는다(닿지 않으면 자세를 억지로 늘리지 않고 보고한다).
    """
    S = np.asarray(shoulder, float)
    d = np.asarray(target, float) - S
    D = float(np.linalg.norm(d))
    reach = L1 + L2
    if D > reach - 1e-4:
        # 닿지 않는다 — 방향만 맞춘 최대 뻗기
        u = _n(d)
        lat = SIGN[side] * max(-lat_max, min(lat_max, float(u[0])))
        flex = math.degrees(math.atan2(-float(u[1]), -float(u[2])))
        return dict(arm_flex=flex, arm_abd=math.degrees(math.asin(abs(lat))), elbow=0.0,
                    reachable=False, residual_mm=round((D - reach) * 1000.0, 2),
                    dist_m=round(D, 4), reach_m=round(reach, 4))
    if D < abs(L1 - L2) + 1e-4:
        return dict(arm_flex=0.0, arm_abd=0.0, elbow=0.0, reachable=False,
                    residual_mm=-round((abs(L1 - L2) - D) * 1000.0, 2), dist_m=round(D, 4))
    # x 성분이 lat 에서만 나오므로 lat 이 곧 결정된다: dx = (L1+L2) * lat/sqrt(1+lat²)
    c = float(d[0]) / (L1 + L2)
    c = max(-lat_max, min(lat_max, c))
    lat_abs = c / math.sqrt(max(1e-9, 1.0 - c * c))
    lat = SIGN[side] * lat_abs
    s = math.sqrt(1.0 + lat * lat)
    a1, a2 = L1 / s, L2 / s
    p = np.array([d[1], d[2]])
    Dp = float(np.linalg.norm(p))
    cos_i = (a1 * a1 + a2 * a2 - Dp * Dp) / (2 * a1 * a2)
    cos_i = max(-1.0, min(1.0, cos_i))
    elbow = 180.0 - math.degrees(math.acos(cos_i))
    phi = math.degrees(math.atan2(-p[0], -p[1]))            # 어깨→손목 방향의 앞기울기
    cos_a = (a1 * a1 + Dp * Dp - a2 * a2) / (2 * a1 * max(Dp, 1e-9))
    alpha = math.degrees(math.acos(max(-1.0, min(1.0, cos_a))))
    flex = phi + branch * alpha
    abd = math.degrees(math.asin(min(1.0, abs(lat))))
    # 검산
    w, _, _ = arm_forward(S, flex, abd, elbow, L1, L2, side)
    return dict(arm_flex=flex, arm_abd=abd, elbow=elbow, reachable=True,
                residual_mm=round(float(np.linalg.norm(w - np.asarray(target, float))) * 1000.0, 3),
                dist_m=round(D, 4), reach_m=round(reach, 4))


def arm_solve_world(shoulder_world, target_world, L1, L2, side="Left", root_pitch=0.0, **kw):
    """**월드** 목표 → 몸통 좌표로 되돌려 2-link IK. 누운 자세(root_pitch=−90)에서 쓴다.

    pose_v4 의 팔 각도는 몸에 대한 값이므로, 월드 목표(바 그립점)를 몸통 좌표로 되돌린 뒤
    `arm_solve` 를 부르면 root 회전이 자동으로 맞는다(회전은 거리·각을 보존).
    """
    import math as _m
    a = _m.radians(float(root_pitch))
    c, s = _m.cos(a), _m.sin(a)
    R = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    d = np.asarray(target_world, float) - np.asarray(shoulder_world, float)
    t_body = np.asarray(shoulder_world, float) + R.T @ d
    out = arm_solve(shoulder_world, t_body, L1, L2, side=side, **kw)
    out["target_body"] = [round(float(x), 4) for x in t_body]
    return out


# ---------------------------------------------------------------- 손 회전
def hand_frame(D, rig_head, side, mcp_line_rest, palm_rest=None):
    """포즈된 손의 (손끝 방향 h, 너클 선 k, 손바닥 법선). 모두 월드 단위벡터.

    palm_rest: rest 손 프레임의 **손바닥 방향**(-N) — 주면 회전으로 그대로 돌려 준다.
    (너클선×손끝 으로 만들면 좌우 손 중 한쪽이 180° 뒤집힌다)
    """
    q = np.asarray(D[f"{side}Hand"], float)
    h = _n(PB.q_apply(q, _n(rig_head[f"{side}Hand"] - rig_head[f"{side}ForeArm"])))
    k = _n(PB.q_apply(q, _n(mcp_line_rest)))
    if palm_rest is not None:
        palm = _n(PB.q_apply(q, _n(np.asarray(palm_rest, float))))
    else:
        palm = _n(np.cross(k, h))
    return dict(h=h, k=k, palm=palm)


def twist_hand(D, side, rig_head, mcp_line_rest, axis_target, share=0.35, bones=None,
               palm_target=None, palm_rest=None):
    """너클 선을 `axis_target` 과 평행하게 — 손목 축 둘레 트위스트만 준다.

    너클 선은 **선**(±)이라 해가 180° 둘 있다. `palm_target` 을 주면 그중 **손바닥이 그 방향에
    가까운 쪽**을 고른다(안 고르면 좌우 손 중 하나가 180° 뒤집혀 손바닥이 반대로 간다).
    손가락 본 D 도 같이 돌려야 한다(모두 hand_D 의 자식이다).
    """
    out = dict(D)
    fr = hand_frame(D, rig_head, side, mcp_line_rest, palm_rest=palm_rest)
    h = fr["h"]
    k = fr["k"] - h * float(fr["k"] @ h)
    n = fr["palm"] - h * float(fr["palm"] @ h)
    a = np.asarray(axis_target, float)
    a = a - h * float(a @ h)
    if np.linalg.norm(k) < 1e-6 or np.linalg.norm(a) < 1e-6:
        return out, 0.0
    k, a = _n(k), _n(a)
    ang = math.degrees(math.atan2(float(np.cross(k, a) @ h), float(k @ a)))
    if palm_target is not None and np.linalg.norm(n) > 1e-6:
        n = _n(n)
        p = np.asarray(palm_target, float)
        p = p - h * float(p @ h)
        if np.linalg.norm(p) > 1e-6:
            p = _n(p)
            ang_r = math.radians(ang)
            n1 = n * math.cos(ang_r) + np.cross(h, n) * math.sin(ang_r)
            if float(n1 @ p) < 0:
                ang += 180.0          # 반대 해(너클 선은 그대로 평행)
                ang = (ang + 180.0) % 360.0 - 180.0
    if abs(ang) < 1e-6:
        return out, 0.0
    R = PB.rq(ang, h)
    out[f"{side}Hand"] = PB.q_mul(R, np.asarray(D[f"{side}Hand"], float))
    if share > 0:
        # 전완은 **전완 축**(elbow→wrist) 둘레로 돌려야 손목이 움직이지 않는다.
        # (손 뼈 축 h 로 돌리면 손목이 5 mm 밀린다 — 뼈 축과 손끝 방향 F 가 다르기 때문)
        f_rest = _n(rig_head[f"{side}Hand"] - rig_head[f"{side}ForeArm"])
        f_now = _n(PB.q_apply(np.asarray(D[f"{side}ForeArm"], float), f_rest))
        out[f"{side}ForeArm"] = PB.q_mul(PB.rq(ang * share, f_now),
                                        np.asarray(D[f"{side}ForeArm"], float))
    for b in (bones or ()):
        if b in D:
            out[b] = PB.q_mul(PB.rq(ang * (1.0 - share) if False else ang, h),
                              np.asarray(D[b], float))
    return out, ang


# ---------------------------------------------------------------- 그립 고정점 반복
def place_hand(sk, spec, side, bar_point, bar_dir, r_bar, grip_rig,
               preset="bar_grip", scale=1.0, iters=4, wrist=0.0,
               axis_target=None, tol_mm=0.5, bones=()):
    """손이 바 그립점에 오도록 팔 각도를 푼다(§3.8 고정점 반복).

    sk       : skeleton.Skeleton (FK)
    spec     : pose_v4 스펙(팔 각도는 여기서 덮어쓴다)
    returns  : (spec_new, diag)
    """
    import grip as GR
    sp = dict(spec)
    head = sk.head
    L1 = float(np.linalg.norm(head[f"{side}ForeArm"] - head[f"{side}Arm"]))
    L2 = float(np.linalg.norm(head[f"{side}Hand"] - head[f"{side}ForeArm"]))
    rest = grip_rig.rest_joints(side)
    mcp_rest = rest["index"][0] - rest["pinky"][0]

    # 초기: 어깨에서 바 그립점으로 곧게 뻗은 팔
    pos, D, _ = sk.fk(sp)
    S = np.asarray(pos[f"{side}Arm"], float)
    sol = arm_solve(S, bar_point, L1, L2, side=side)
    sp[f"arm_flex_{'L' if side == 'Left' else 'R'}"] = sol["arm_flex"]
    sp["arm_flex"] = sol["arm_flex"]
    sp["arm_abd"] = sol["arm_abd"]
    sp["elbow"] = sol["elbow"]
    sp["wrist"] = float(wrist)

    resid = None
    for _ in range(iters):
        pos, D, _ = sk.fk(sp)
        if axis_target is not None:
            D, _tw = twist_hand(D, side, head, mcp_rest, axis_target, bones=bones)
        hand_D = np.asarray(D[f"{side}Hand"], float)
        wrist_pos = np.asarray(pos[f"{side}Hand"], float)
        anc = GR.anchor_world(grip_rig, side, wrist_pos, hand_D, r_bar)
        err = np.asarray(bar_point, float) - anc["point"]
        resid = float(np.linalg.norm(err)) * 1000.0
        if resid < tol_mm:
            break
        target = wrist_pos + err
        S = np.asarray(pos[f"{side}Arm"], float)
        sol = arm_solve(S, target, L1, L2, side=side)
        sp["arm_flex"] = sol["arm_flex"]
        sp["arm_abd"] = sol["arm_abd"]
        sp["elbow"] = sol["elbow"]

    pos, D, _ = sk.fk(sp)
    if axis_target is not None:
        D, _tw = twist_hand(D, side, head, mcp_rest, axis_target, bones=bones)
    hand_D = np.asarray(D[f"{side}Hand"], float)
    anc = GR.anchor_world(grip_rig, side, np.asarray(pos[f"{side}Hand"], float), hand_D, r_bar)
    knuckle = _n(PB.q_apply(hand_D, _n(mcp_rest)))
    ax = _n(np.asarray(bar_dir, float))
    diag = dict(side=side, residual_mm=round(float(np.linalg.norm(anc["point"] - np.asarray(bar_point, float))) * 1000.0, 2),
                reachable=bool(sol.get("reachable", True)),
                arm_flex=round(sp["arm_flex"], 2), arm_abd=round(sp["arm_abd"], 2),
                elbow=round(sp["elbow"], 2),
                knuckle_parallel_deg=round(math.degrees(math.acos(max(-1.0, min(1.0, abs(float(knuckle @ ax)))))), 2),
                anchor_point=[round(float(x), 4) for x in anc["point"]])
    return sp, diag


if __name__ == "__main__":
    import skeleton as SK
    sk = SK.load()
    S = np.array([0.18, 0.02, 0.86])
    for tgt in ([0.24, 0.0, 0.32], [0.24, -0.20, 0.60], [0.34, 0.25, 0.40], [0.24, 0.0, 0.05]):
        sol = arm_solve(S, tgt, 0.28422, 0.25555, side="Left")
        print("target %-24s → flex %6.1f abd %5.1f elbow %6.1f  residual %.2f mm reach %s"
              % (tgt, sol["arm_flex"], sol["arm_abd"], sol["elbow"], sol["residual_mm"], sol["reachable"]))
