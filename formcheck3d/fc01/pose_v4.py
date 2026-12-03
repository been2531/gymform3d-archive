"""pose_v4 — 해부학 각도 기반 포즈 솔버 (rev.4).

rev.3(pose_bl)의 문제
  1) 팔이 'rest A포즈(외전 25°)' 방향을 유지한 채 월드 X 회전만 받아, 정면에서 V자로 벌어졌다.
  2) 무릎 각도가 '대퇴-정강이 방향 사이 각'이라 해부학적 굴곡과 180-θ 관계였다.
     hip 85 / knee 112 = 무릎 굴곡 68°인데 넙다리는 수평 → 정강이가 뒤로 27° 젖는 '의자 앉기' 자세.
rev.4
  · 팔: 위팔·아래팔·손의 **월드 방향 목표**를 정하고 최소 회전으로 맞춘다 → 정면에서 어깨너비 유지.
    손바닥 법선은 손 축 둘레 트위스트로 정확히 '아래'를 향하게 하고, 일부를 전완 회내로 나눈다.
  · 다리: rest 세그먼트(실측) → 목표 세그먼트 최소 회전. hip/knee 값은 해부와 같은 의미.

각도 규약 (모두 도)
  hip      넙다리가 수직에서 앞으로 기운 각 θ1 (= 고관절 굴곡 - 몸통 기울기)
  knee     = 180 - 무릎 굴곡.  넙다리·정강이 '방향 사이 각'
  shin     (편의 키) 정강이 앞기울기 = 무릎이 발목보다 앞으로 나간 각. 주면 knee 를
           knee = 180 - shin - hip 로 계산한다(해부학 표기 그대로 저작).
           ★ rev.6 수정: rev.5 까지 정강이 방향 부호가 뒤집혀 있어(ankle 이 knee 앞) 맨몸
           스쿼트가 '의자 앉기/벽짚기'가 됐다. 이제 knee→ankle 벡터의 앞기울기 =
           hip + knee - 180 (음수 = 무릎이 앞) 로 푼다.
  ankle    발의 월드 피치. 0 = 발바닥 평평, + = 뒤꿈치 들림(플랜터플렉스)
  toe      0 = 발가락이 rest(지면 평평) 방향 유지
  torso    몸통 앞숙임
  arm_flex 어깨 굴곡(0 = 팔 수직, 90 = 수평 앞)
  arm_abd  어깨 외전(전두면)
  elbow    팔꿈치 굴곡
  wrist    손목 폄(+)
  palm     'down' | [x,y,z]  — 손바닥이 향할 월드 방향
"""
from __future__ import annotations

import math

import numpy as np

import pose_bl as PB
from hand_deform import F as HAND_F, N as HAND_N
import finger_rig5 as F5

FRONT = np.array([0.0, -1.0, 0.0])


def make_rig(arm):
    """손가락 본까지 포함한 포즈 리그(공용). render 쪽은 이것만 쓰면 된다."""
    return PB.Rig(arm, extra=F5.extra_bones(arm))


def _finger_data(rig):
    arm = getattr(rig, "arm", None)
    if arm is None:
        return {}
    if not hasattr(rig, "_fdata"):
        try:
            rig._fdata = F5.load(arm)
        except Exception:
            rig._fdata = {}
    return rig._fdata


def _n(v):
    return v / (np.linalg.norm(v) + 1e-12)


def _seg(a, b):
    return _n(np.asarray(b, float) - np.asarray(a, float))


def solve(rig, spec):
    g = lambda k, d=0.0: float(spec.get(k, d))
    torso, head, pelvis = g("torso"), g("head"), g("pelvis")
    hip, knee, ankle, toe = g("hip"), g("knee"), g("ankle"), g("toe")
    if "shin" in spec:
        knee = 180.0 - float(spec["shin"]) - hip
    leg_out = g("leg_out", 2.0)
    # shin_out: 정강이의 전두면 기울기(기본 = leg_out, 곧은 다리). leg_out 보다 작으면 무릎이
    # 발 위로 트래킹된다(대퇴 외전 > 정강이 외전). foot_yaw: 발끝 바깥 회전(+ = toes out).
    shin_out = g("shin_out", leg_out)
    foot_yaw = g("foot_yaw", 0.0)
    valgus, femur_rot, foot_roll = g("valgus"), g("femur_rot"), g("foot_roll")

    D = {}
    # 척추는 중립(거의 곧은 몸통) — rev.5 까지 0.30/0.55/0.80/1.0 분배라 척추가 크게 휘어
    # 어깨선 기울기가 요청값의 2/3 로 줄었다(브리프의 35~45° 미달 원인).
    D["Hips"] = PB.rq(torso * 0.85 + pelvis)
    D["Spine02"] = PB.rq(torso * 0.90)
    D["Spine01"] = PB.rq(torso * 0.95)
    D["Spine"] = PB.rq(torso)
    D["neck"] = PB.rq(torso * 0.97 + head * 0.5)
    D["Head"] = PB.rq(torso * 0.90 + head)

    H = rig.head
    flex, abd, el, wr = g("arm_flex"), g("arm_abd"), g("elbow"), g("wrist")
    palm_spec = spec.get("palm", "down")

    for s, sg in (("Left", 1), ("Right", -1)):
        D[f"{s}Shoulder"] = PB.rq(torso)

        # ---------------------------------------------------------- 팔 (방향 목표)
        # 변마다 다른 팔 각도(arm_flex_L/R · arm_abd_L/R · elbow_L/R) — 좌·우 위팔/아래팔 길이가
        # 몇 mm 달아서, 한 값으로는 두 손을 동시에 같은 바·그립점에 올릴 수 없다(04 실측 오차 11.4 mm).
        # suffix 가 없으면 공통값 → 01~03 스펙은 종전과 완전히 같다.
        sfx = "L" if s == "Left" else "R"
        flex = float(spec.get(f"arm_flex_{sfx}", spec.get("arm_flex", 0.0)))
        abd = float(spec.get(f"arm_abd_{sfx}", spec.get("arm_abd", 0.0)))
        el = float(spec.get(f"elbow_{sfx}", spec.get("elbow", 0.0)))
        wr = float(spec.get(f"wrist_{sfx}", spec.get("wrist", 0.0)))
        u_rest = _seg(H[f"{s}Arm"], H[f"{s}ForeArm"])
        f_rest = _seg(H[f"{s}ForeArm"], H[f"{s}Hand"])
        h_rest = _n(np.array([HAND_F[0] * sg, HAND_F[1], HAND_F[2]]))
        lat = sg * math.sin(math.radians(abd))

        def dir_at(deg):
            r = math.radians(deg)
            return _n(np.array([lat, -math.sin(r), -math.cos(r)]))

        u_t, f_t, h_t = dir_at(flex), dir_at(flex + el), dir_at(flex + el + wr)
        # rev.5 — 3D 팔 사슬(푸시업 하단): 위팔·전완·손의 방향을 **몸통 좌표 단위벡터**로 직접
        # 받는다. 평면 사슬(dir_at)은 어깨 외전이 위팔·전완에 똑같이 걸려, 팔꿈치를 옆 45°로
        # 빼면서 손을 어깨 아래에 둘 수 없다(손이 어깨 밖으로 밀린다). 키가 없으면 종전 그대로라
        # 01~12 기존 스펙은 완전 불변. 변환(월드 목표 → 몸통 좌표)은 부르는 쪽이 한다.
        # x 성분은 **가쪽(+) 규약** — 변마다 부호를 뒤집어 좌·우가 대칭이 된다(손 축은 x=0 이라 불변).
        # ua_dir_L/R · fa_dir_L/R · hand_dir_L/R: 마네킹은 좌·우 팔 길이·어깨 위치가 몇 mm 달라,
        # 한 값으로는 두 손을 같은 그립점(바)에 동시에 올릴 수 없다(14 실측 오른손목 12 mm).
        # 변별 키가 없으면 종전과 완전히 같다(기존 스펙 불변).
        def _key3(base):
            v = spec.get(f"{base}_{sfx}", spec.get(base))
            return None if v is None else _n(np.array([float(v[0]) * sg] + list(v[1:]), float))
        _u = _key3("ua_dir")
        _f = _key3("fa_dir")
        _h = _key3("hand_dir")
        if _u is not None:
            u_t = _u
        if _f is not None:
            f_t = _f
        if _h is not None:
            h_t = _h
        D[f"{s}Arm"] = PB.q_from_two(u_rest, u_t)
        Df = PB.q_from_two(f_rest, f_t)
        Dh = PB.q_from_two(h_rest, h_t)

        # 손바닥 법선 정렬 (손 축 둘레 트위스트)
        if palm_spec == "down":
            n_t = np.array([0.0, 0.0, -1.0])
        elif palm_spec in ("in", "inward"):
            n_t = np.array([-sg * 1.0, 0.0, -0.2])
        else:
            n_t = _n(np.array(palm_spec, float))
        n0 = PB.q_apply(Dh, np.array([-HAND_N[0] * sg, -HAND_N[1], -HAND_N[2]]))
        ax = _n(h_t)
        p0 = n0 - ax * float(n0 @ ax)
        p1 = n_t - ax * float(n_t @ ax)
        if np.linalg.norm(p0) > 0.25 and np.linalg.norm(p1) > 0.25:
            p0, p1 = _n(p0), _n(p1)
            ang = math.atan2(float(np.cross(p0, p1) @ ax), float(p0 @ p1))
            share = min(max(g("roll_split", 0.45), 0.0), 0.9)
            Dh = PB.q_mul(PB.rq(math.degrees(ang), ax), Dh)
            if abs(ang) > 1e-4:
                Df = PB.q_mul(PB.rq(math.degrees(ang) * share, _n(f_t)), Df)
        # hand_roll — 손바닥 법선 정렬 뒤 **추가 트위스트**(도). 손허리(너클 선) 기울기를 맞출 때 쓴다:
        # 바닥에 놓인 손(플랭크)에서 손바닥은 평평한데 손가락 줄이 기울어 있으면 이 값으로 돌린다.
        # 회전축 h_t 가 변마다 좌우 반전(lat = sg·sin)이라 같은 +값은 두 손을 **반대로** 기울인다
        # (실측: 플랭크 오른손 너클 기울기 36.5°·새끼 −28.7 mm 관통). 그래서 변별 값 `hand_roll_L/R`
        # 을 받는다 — 없으면 종전처럼 공통값(기존 스펙 완전 불변).
        roll_extra = float(spec.get(f"hand_roll_{sfx}", spec.get("hand_roll", 0.0)))
        if abs(roll_extra) > 1e-9:
            Dh = PB.q_mul(PB.rq(roll_extra, ax), Dh)
        D[f"{s}ForeArm"] = Df
        D[f"{s}Hand"] = Dh

        # ---------------------------------------------------------- 손가락
        fd = _finger_data(rig)
        if s in fd:
            # finger_scale: 수(공통) · 손가락별 dict · {Left/Right: 손가락별 dict} 까지 받는다.
            # 손가락 길이·바 지름이 다르면 변마다·손가락마다 굽힘이 달라진다(grip.fit_fingers).
            fs = spec.get("finger_scale", 1.0)
            if isinstance(fs, dict) and ("Left" in fs or "Right" in fs):
                fs = fs.get(s, 1.0)
            D.update(F5.pose_D(Dh, fd[s], preset=spec.get("fingers", "relaxed_open"),
                               scale=fs, side=s))

        # ---------------------------------------------------------- 다리
        th_rest = _seg(H[f"{s}UpLeg"], H[f"{s}Leg"])
        sh_rest = _seg(H[f"{s}Leg"], H[f"{s}Foot"])
        lo = math.sin(math.radians(leg_out)) * sg
        lo_sh = math.sin(math.radians(shin_out)) * sg
        # hip_L / hip_R: 좌·우 다리 길이가 달라 한 값으로는 두 발목을 동시에 맞출 수 없다
        # (04 벤치: 발목을 바닥 목표에 고정하므로 변마다 폐쇄식 해가 다르다).
        _hip = float(spec.get(f"hip_{'L' if s == 'Left' else 'R'}", hip))
        th_t = _n(np.array([lo, -math.sin(math.radians(_hip)), -math.cos(math.radians(_hip))]))
        # knee→ankle: 무릎이 발목보다 앞(shin +)이면 이 벡터는 뒤·아래를 향한다.
        # shin_L / shin_R: 마네킹 좌·우 다리 길이 차(오른 정강이 -12.6mm)를 보정해 두 발바닥을 같은 평면에 놓는 용도.
        _sh = spec.get(f"shin_{'L' if s == 'Left' else 'R'}", spec.get("shin"))
        _knee = (180.0 - float(_sh) - _hip) if _sh is not None else knee
        sh_fwd = _hip + _knee - 180.0
        sh_t = _n(np.array([lo_sh, -math.sin(math.radians(sh_fwd)), -math.cos(math.radians(sh_fwd))]))
        Du = PB.q_from_two(th_rest, th_t)
        Ds = PB.q_from_two(sh_rest, sh_t)

        if abs(valgus) > 1e-6:
            medial = np.array([-sg, 0.0, 0.0])
            L1 = float(np.linalg.norm(H[f"{s}Leg"] - H[f"{s}UpLeg"]))
            L2 = float(np.linalg.norm(H[f"{s}Foot"] - H[f"{s}Leg"]))
            d_th = PB.q_apply(Du, th_rest)
            ax_t = _n(np.cross(d_th, medial))
            Du = PB.q_mul(PB.rq(valgus, ax_t), Du)
            if abs(femur_rot) > 1e-6:
                # 대퇴 내회전: 대퇴 축 둘레 트위스트
                Du = PB.q_mul(PB.rq(sg * femur_rot, th_rest), Du)
            d_th2 = PB.q_apply(Du, th_rest)
            knee_dx = L1 * float(d_th2 @ medial) - L1 * float(d_th @ medial)
            d_sh = PB.q_apply(Ds, sh_rest)
            ax_s = _n(np.cross(d_sh, medial))

            def ankle_dx(deg):
                return L2 * float(PB.q_apply(PB.rq(deg, ax_s), d_sh) @ medial)

            target = ankle_dx(0.0) - knee_dx
            lo_b, hi_b = -0.8, 0.8
            for _ in range(50):
                mid = 0.5 * (lo_b + hi_b)
                if ankle_dx(mid) > target:
                    hi_b = mid
                else:
                    lo_b = mid
            Ds = PB.q_mul(PB.rq(math.degrees(0.5 * (lo_b + hi_b)), ax_s), Ds)

        D[f"{s}UpLeg"] = Du
        D[f"{s}Leg"] = Ds
        _ak = spec.get(f"ankle_{'L' if s == 'Left' else 'R'}", ankle)
        D[f"{s}Foot"] = PB.rq(float(_ak))
        if abs(foot_yaw) > 1e-6:
            D[f"{s}Foot"] = PB.q_mul(PB.rq(sg * foot_yaw, "z"), D[f"{s}Foot"])
        if abs(foot_roll) > 1e-6:
            D[f"{s}Foot"] = PB.q_mul(PB.rq(sg * foot_roll, "y"), D[f"{s}Foot"])
        D[f"{s}ToeBase"] = PB.rq(toe)
    return D


# ---------------------------------------------------------------- 누운 자세(벤치·바닥)
def root_rot(pitch_deg):
    """몸 전체 강체 회전 행렬 (world = R · body). pitch −90 = 앙와위(누워 등이 −Z).

    우리 좌표는 +X 왼쪽 · +Y 뒤 · +Z 위 이고 서 있는 자세가 기준이다.
    R_x(−90) 는 몸의 '위'(머리 방향)를 +Y 로, '뒤'(등)를 −Z 로 보낸다:
      · 머리는 +Y(벤치 헤드 쪽), 얼굴은 +Z(천장), 등은 −Z(패드) → 앙와위.
    """
    R = np.eye(3)
    a = math.radians(float(pitch_deg))
    c, s = math.cos(a), math.sin(a)
    R[1, 1], R[1, 2], R[2, 1], R[2, 2] = c, -s, s, c
    return R


def apply_root(D, pitch_deg, toe_follow=True):
    """`solve()` 결과 D 에 몸 전체 강체 회전을 **마지막에** 얹는다.

    D 의 각 값은 armature-space 절대 회전이라 왼쪽 곱만 하면 몸 전체가 강체로 돈다.
    `spine.apply`·`twist_hand` 처럼 나중에 D 를 덮어쓰는 단계가 있으므로 **그 뒤에** 부른다.

    toe_follow=True: 발가락(ToeBase) 본을 발(Foot)과 같은 방향으로 고정한다.
    서 있는 자세에서 `toe=0` 이 '발가락이 지면과 평평'이라는 뜻이므로, 누운 자세에서는
    지면이 아니라 **바닥에 평평한 발**이 같은 뜻이 된다(발 전체가 강체로 바닥에 붙는다).
    """
    rp = float(pitch_deg)
    if abs(rp) < 1e-12:
        return dict(D)
    Rq = PB.rq(rp, "x")
    out = {k: PB.q_mul(Rq, np.asarray(q, float)) for k, q in D.items()}
    if toe_follow:
        for s in ("Left", "Right"):
            if f"{s}ToeBase" in out and f"{s}Foot" in out:
                out[f"{s}ToeBase"] = np.array(out[f"{s}Foot"], float)
    return out


# ---------------------------------------------------------------- 실측(해부 각도)
def measure(rig, D, spec):
    """포즈가 끝난 관절 위치로 해부학 각도를 되읽는다(도).

    `root_pitch` 가 있으면(누운 자세) 좌표를 **몸통 좌표로 되돌린 뒤** 잰다 —
    각도는 몸에 대한 값이라 월드에서 재면 의미가 없다.
    """
    H = rig.pos
    if spec.get("root_pitch"):
        Rinv = root_rot(-float(spec["root_pitch"]))
        H = {k: np.asarray(v, float) @ Rinv.T for k, v in H.items()}
    out = {}
    for s in ("Left", "Right"):
        th = _seg(H[f"{s}UpLeg"], H[f"{s}Leg"])
        sh = _seg(H[f"{s}Leg"], H[f"{s}Foot"])
        ft = _seg(H[f"{s}Foot"], H[f"{s}ToeBase"])
        ua = _seg(H[f"{s}Arm"], H[f"{s}ForeArm"])
        fa = _seg(H[f"{s}ForeArm"], H[f"{s}Hand"])
        torso_d = _seg(H["Hips"], H["Spine"])
        torso_line = _seg(H["Hips"], H["neck"])     # 어깨선(몸통 축) — 브리프의 '상체 앞기울기'
        out[s] = {
            "thigh_from_vertical": round(math.degrees(math.atan2(-th[1], -th[2])), 1),
            # 정강이 앞기울기 = 무릎이 발목보다 앞으로 나간 각(양수 = knee ahead of ankle)
            "shin_incline": round(-math.degrees(math.atan2(-sh[1], -sh[2])), 1),
            # 굴곡 = 대퇴·정강이 '방향 사이 각'(0 = 완전 신전) — rev.5 까지 180-각 으로 뒤집혀 있었다
            "knee_flexion": round(math.degrees(math.acos(np.clip(th @ sh, -1, 1))), 1),
            "foot_pitch": round(math.degrees(math.atan2(-ft[1], -ft[2])), 1),
            "shoulder_flexion": round(math.degrees(math.atan2(-ua[1], -ua[2])), 1),
            "arm_abduction": round(math.degrees(math.atan2(ua[0], math.hypot(ua[1], ua[2]))), 1),
            "elbow_flexion": round(math.degrees(math.acos(np.clip(ua @ fa, -1, 1))), 1),
            "hand_spacing_mm": round(float(abs(H["LeftHand"][0] - H["RightHand"][0]) * 1000), 1),
            # 고관절 굴곡 = 몸통 축(엉덩이→목)과 넙다리 '폄선' 사이
            "hip_flexion": round(180 - math.degrees(math.acos(np.clip(torso_line @ th, -1, 1))), 1),
        }
    out["torso_incline"] = round(math.degrees(math.atan2(-_seg(H["Hips"], H["neck"])[1], _seg(H["Hips"], H["neck"])[2])), 1)
    out["shoulder_gap_mm"] = round(float(abs(rig.head["LeftArm"][0] - rig.head["RightArm"][0]) * 1000), 1)
    return out
