"""pose_bl — Blender 리그를 **해부학 각도(시상면)** 로 직접 저작한다.

사이트(Grab3D) 각도 규약을 거치지 않고, 캐릭터 좌표계에서 바로 푼다:
    +X = 캐릭터 왼쪽, +Y = 뒤, +Z = 위 (검증: Head 의 headfront 가 -Y).

각 본의 자세는 **armature-space 방향 목표**로 준다:
    d_thigh = (0, -sin θ1, -cos θ1)          θ1 = 고관절 굴곡(0=정강이처럼 수직 아래)
    d_shin  = (0, -sin(θ1-θ2), -cos(θ1-θ2))  θ2 = 무릎 굴곡
    d_foot  = R_x(φ) · d_foot_rest            φ = 발목(플랜터플렉스 +, 도르시 -)
    d_torso = (0, -sin λ, cos λ)              λ = 몸통 앞숙임
본 회전 D = rest 방향 → 목표 방향 **최소 회전**. 머리 위치는
    head[b] = head[parent] + D[parent] · (rest_head[b] - rest_head[parent])
"""
from __future__ import annotations

import math

import numpy as np

FRONT = np.array([0.0, -1.0, 0.0])
UP = np.array([0.0, 0.0, 1.0])
LEFT = np.array([1.0, 0.0, 0.0])

CHAIN = ["Hips", "Spine02", "Spine01", "Spine", "neck", "Head",
         "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
         "RightShoulder", "RightArm", "RightForeArm", "RightHand",
         "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
         "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase"]
PARENT = {"Hips": None, "Spine02": "Hips", "Spine01": "Spine02", "Spine": "Spine01",
          "neck": "Spine", "Head": "neck",
          "LeftShoulder": "Spine", "LeftArm": "LeftShoulder", "LeftForeArm": "LeftArm", "LeftHand": "LeftForeArm",
          "RightShoulder": "Spine", "RightArm": "RightShoulder", "RightForeArm": "RightArm", "RightHand": "RightForeArm",
          "LeftUpLeg": "Hips", "LeftLeg": "LeftUpLeg", "LeftFoot": "LeftLeg", "LeftToeBase": "LeftFoot",
          "RightUpLeg": "Hips", "RightLeg": "RightUpLeg", "RightFoot": "RightLeg", "RightToeBase": "RightFoot"}


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def q_from_two(a, b):
    """a → b 최소 회전 (x,y,z,w)."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    d = float(a @ b)
    if d > 1 - 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    if d < -1 + 1e-12:
        ax = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(ax) < 1e-6:
            ax = np.cross(a, [0.0, 1.0, 0.0])
        ax = ax / np.linalg.norm(ax)
        return np.array([ax[0], ax[1], ax[2], 0.0])
    ax = np.cross(a, b)
    q = np.array([ax[0], ax[1], ax[2], 1.0 + d])
    return q / np.linalg.norm(q)


def q_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])


def q_apply(q, v):
    x, y, z, w = q
    u = np.array([x, y, z])
    return v * (1 - 2 * (u @ u)) + 2 * u * (u @ v) + 2 * w * np.cross(u, v)


class Rig:
    """rest 캐시 + 자세 적용.  extra=[(bone, parent), ...] 로 손가락 본을 덧붙인다."""

    def __init__(self, arm, extra=None):
        self.arm = arm
        self.head = {}
        self.restq = {}
        self.dirs = {}
        self.chain = list(CHAIN)
        self.parent = dict(PARENT)
        for b, p_ in (extra or []):
            if b in self.parent:
                continue
            self.chain.append(b)
            self.parent[b] = p_
        # 단위 자동 감지 — 기존 리그는 cm(bone 100.2), MPFB/Mixamo 리그는 m(bone 1.068).
        # 두 단위가 섞이면 포즈가 1/100 로 붕괴한다(실측: 하이브리드 리그에서 hips 0.011 m).
        _mx = max(float(np.linalg.norm(np.array(arm.data.bones[c].head_local, float)))
                  for c in self.chain)
        self.unit = 100.0 if _mx > 20.0 else 1.0
        for b in self.chain:
            bon = arm.data.bones[b]
            self.head[b] = np.array(bon.head_local, float) / self.unit      # m
            self.restq[b] = np.array(bon.matrix_local.to_quaternion(), float)  # (w,x,y,z)
            self.dirs[b] = np.array(bon.vector, float) / np.linalg.norm(np.array(bon.vector, float))

    # ---------------------------------------------------------------- apply
    def apply(self, D, root_shift=(0.0, 0.0, 0.0)):
        """D: {bone: 4-쿼터 (x,y,z,w) — rest→posed 회전}. 머리 좌표는 연쇄로 계산."""
        from mathutils import Matrix, Quaternion, Vector
        pos = {}
        for b in self.chain:
            par = self.parent[b]
            if par is None:
                pos[b] = self.head[b] + np.array(root_shift, float)
            else:
                pos[b] = pos[par] + q_apply(D[par], self.head[b] - self.head[par])
        self.pos = pos
        for b in self.chain:
            pb = self.arm.pose.bones[b]
            pb.rotation_mode = "QUATERNION"
            dq = Quaternion((D[b][3], D[b][0], D[b][1], D[b][2]))
            rest = self.arm.data.bones[b].matrix_local.to_quaternion()
            M = (dq @ rest).to_matrix().to_4x4()
            M.translation = Vector(tuple(pos[b] * self.unit))
            par = self.parent[b]
            if par is None:
                rel = self.arm.data.bones[b].matrix_local
                parent_pose = Matrix.Identity(4)
            else:
                rel = self.arm.data.bones[par].matrix_local.inverted() @ self.arm.data.bones[b].matrix_local
                pj = Quaternion((D[par][3], D[par][0], D[par][1], D[par][2]))
                prest = self.arm.data.bones[par].matrix_local.to_quaternion()
                parent_pose = (pj @ prest).to_matrix().to_4x4()
                parent_pose.translation = Vector(tuple(pos[par] * self.unit))
            pb.matrix_basis = rel.inverted() @ parent_pose.inverted() @ M
        return pos


# ---------------------------------------------------------------- squat spec → D
AXES = {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}


def rq(deg, axis="x"):
    a = np.array(AXES[axis] if isinstance(axis, str) else axis, float)
    a = a / np.linalg.norm(a)
    h = math.radians(deg) / 2.0
    return np.array([a[0] * math.sin(h), a[1] * math.sin(h), a[2] * math.sin(h), math.cos(h)])


def angles_to_D(rig, spec):
    """시상면 각도(도) → 본별 rest→posed 회전.

    spec 키
      hip      고관절 굴곡 (앞으로)
      knee     무릎 굴곡
      ankle    발목 플랜터플렉스 (+ = 발끝 내림 / 뒤꿈치 들림)
      toe      발가락 절대각 (0 = 발등뼈가 바닥과 평행 유지)
      torso    몸통 앞숙임
      head     머리 보정 (0 = 몸통 따라감, + = 더 숙임)
      arm      어깨 굴곡(팔 앞으로)
      elbow    팔꿈치 추가 굽힘
      out      팔 벌림
      leg_out  다리 벌림
      fore_roll 전완 회내(+)·회외(-) — + = 손바닥이 바닥을 향한다. rest 는 해부학 위치(손바닥 앞)
      roll_split 회내 중 손목이 받는 비율(0~1). 나머지는 전완이 맡는다(피부 뒤틀림 분산)
      valgus   무릎 안쪽 모임(전두면) — + = 무릎이 안으로, 발목 위치는 유지
      valgus_ratio 정강이가 되돌리는 비율(발목을 제자리에 두는 값 ≈ 대퇴/정강이 길이비)
      femur_rot 대퇴 내회전(무릎뼈가 안쪽을 봄)
      foot_roll 발목 회내(+) — 안쪽 아치가 무너져 발이 안으로 기운다
    """
    g = lambda k, d=0.0: float(spec.get(k, d))
    hip, knee, ankle, toe = g("hip"), g("knee"), g("ankle"), g("toe")
    torso, head = g("torso"), g("head")
    arm, elbow, out = g("arm"), g("elbow"), g("out")
    leg_out = g("leg_out", 2.0)
    fore_roll = g("fore_roll", 0.0)
    roll_split = min(max(g("roll_split", 0.45), 0.0), 1.0)
    valgus = g("valgus", 0.0)
    v_ratio = g("valgus_ratio", 1.0)
    femur_rot = g("femur_rot", 0.0)
    foot_roll = g("foot_roll", 0.0)

    D = {}
    D["Hips"] = rq(torso * 0.30 + g("pelvis", 0.0))
    D["Spine02"] = rq(torso * 0.55)
    D["Spine01"] = rq(torso * 0.80)
    D["Spine"] = rq(torso)
    D["neck"] = rq(torso * 0.55 + head * 0.5)
    D["Head"] = rq(torso * 0.25 + head)
    def twist(q, axis, deg):
        """q 로 이미 돌아간 본을, 그 본의 현재 축(axis 는 rest 방향) 둘레로 deg 만큼 더 돌린다."""
        ax = q_apply(q, axis)
        ax = ax / np.linalg.norm(ax)
        return q_mul(rq(deg, ax), q)

    for s, sg in (("Left", 1), ("Right", -1)):
        mir = np.array([sg, 1.0, 1.0])
        D[f"{s}Shoulder"] = rq(torso)
        D[f"{s}Arm"] = q_mul(rq(-arm), rq(-sg * out, "y"))
        D[f"{s}ForeArm"] = rq(-(arm + elbow))
        D[f"{s}Hand"] = rq(-(arm + elbow + g("wrist", 0.0)))
        if abs(fore_roll) > 1e-6 and rig is not None:
            fa = rig.head[f"{s}Hand"] - rig.head[f"{s}ForeArm"]
            fa = fa / (np.linalg.norm(fa) + 1e-9)
            D[f"{s}ForeArm"] = twist(D[f"{s}ForeArm"], fa, sg * fore_roll * (1.0 - roll_split))
            D[f"{s}Hand"] = twist(D[f"{s}Hand"], fa, sg * fore_roll)
        D[f"{s}UpLeg"] = q_mul(rq(-hip), rq(sg * leg_out, "y"))
        D[f"{s}Leg"] = rq(-(hip - knee))
        if abs(valgus) > 1e-6 and rig is not None:
            # 대퇴를 "무릎이 모이는 방향" 축으로 돌린다 — 다리가 앞으로 나가 있으면 월드 Y 회전은
            # 무릎을 옆이 아니라 위/아래로 움직이므로, 대퇴 방향과 안쪽(-sg X)의 외적 축을 쓴다.
            th = rig.head[f"{s}Leg"] - rig.head[f"{s}UpLeg"]
            L1 = np.linalg.norm(th); th = th / L1
            sh = rig.head[f"{s}Foot"] - rig.head[f"{s}Leg"]
            L2 = np.linalg.norm(sh); sh = sh / L2
            medial = np.array([-sg, 0.0, 0.0])
            d_th = q_apply(D[f"{s}UpLeg"], th)
            ax_t = np.cross(d_th, medial); ax_t /= np.linalg.norm(ax_t)
            D[f"{s}UpLeg"] = q_mul(rq(valgus, ax_t), D[f"{s}UpLeg"])
            if abs(femur_rot) > 1e-6:
                D[f"{s}UpLeg"] = twist(D[f"{s}UpLeg"], th, sg * femur_rot)
            d_th2 = q_apply(D[f"{s}UpLeg"], th)
            knee_dx = L1 * float(d_th2 @ medial) - L1 * float(d_th @ medial)
            # 정강이를 반대로 돌려 발목 x 를 원래 자리에 둔다
            d_sh = q_apply(D[f"{s}Leg"], sh)
            ax_s = np.cross(d_sh, medial); ax_s /= np.linalg.norm(ax_s)
            def ankle_x(b):
                return L2 * float(q_apply(rq(np.degrees(b), ax_s), d_sh) @ medial)
            lo, hi = -0.6, 0.6
            target = ankle_x(0.0) - knee_dx
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if ankle_x(mid) > target:
                    hi = mid
                else:
                    lo = mid
            D[f"{s}Leg"] = q_mul(rq(np.degrees(0.5 * (lo + hi)), ax_s), D[f"{s}Leg"])
        D[f"{s}Foot"] = rq(ankle)
        if abs(foot_roll) > 1e-6:
            D[f"{s}Foot"] = q_mul(rq(sg * foot_roll, "y"), D[f"{s}Foot"])
        D[f"{s}ToeBase"] = rq(toe)
    return D
