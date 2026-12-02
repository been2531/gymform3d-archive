"""grip — 손 ↔ 기구(바) **그립 접촉 정합**. Blender 불필요.

`HUMAN_POSE_ARCHITECTURE.md` §3.7 (손-소품 IK) 의 그립 부분 구현체.
03(데드리프트) · 04(벤치) · 05(프레스) · 07(로우) · 08(컬) · 09(RDL) · 12 · 14 가 같은 규칙을 쓴다.

무엇을 푸는가
  손은 **바가 먼저 있고 거기에 붙는** 것이 맞다. 예전에는 팔 각도를 사람이 넣고 바를 따로
  좌표로 놓아서 손이 바를 뚫거나(관통) 허공에 떴다. 여기서는
    ① 손 로컬 프레임(u=손끝, w=엄지, n=손등)에 그립 앵커를 정의하고 — `anchor_local`
    ② 포즈된 손에서 그 앵커가 바 축 위에 오도록 **손 위치·회전 목표**를 내고 — `anchor_world`
    ③ 실제로 닿았는지 수치로 판정한다 — `metrics` / `gate`
  앵커 규칙(실측): u0 = 너클 선 + (−6 mm), n0 = 손바닥면 − 바 반지름.
  즉 바는 **손바닥에 닿고 손가락이 그 앞을 감싸는** 자리에 놓인다.

측정 항목(grip_contact_mm)
  grip_contact_mm = min(손가락 뼈 여유, 손바닥 여유)  [mm]
      음수 = 파묻힘, 0 근처 = 접촉, 양수 = 허공
  wrap_deg        손가락이 바 축 둘레를 감싼 각도(MCP→손끝)
  bone_clear_mm   손가락 뼈(축)에서 바 표면까지 최소 여유 — **뼈가 바를 뚫으면 FAIL**

    import grip as GR
    g = GR.load()
    joints = GR.finger_joints(g, "Left", wrist_world, hand_D, preset="bar_grip", scale=0.92)
    m = GR.metrics(g, "Left", joints, bar_point, bar_dir=(1,0,0), r_bar=0.014)
    GR.gate(m)      # QC 항목 목록
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FC01 = os.path.join(os.path.dirname(HERE), "fc01")
for _p in (HERE, FC01):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import finger_rig5 as F5          # noqa: E402  (pose_D 프리셋·굽힘축 계산을 그대로 쓴다)
import pose_bl as PB              # noqa: E402

HAND_RIG = os.environ.get("FC_HAND_RIG", os.path.join(HERE, "hand_rig.json"))
CALIB = os.environ.get("FC_GRIP_CALIB", os.path.join(HERE, "grip_calibration.json"))

# 바 지름별 감김 스케일 — `HUMAN_POSE_ARCHITECTURE.md` §3.7 표(bar_grip 총굽힘 110° 선형 배분)
DIAM_SCALE = {25.0: 0.85, 28.0: 0.92, 29.0: 0.95, 32.0: 1.05}

# 판정 기본값 — 매트릭스처럼 한 곳에 모은다
LIMITS = dict(flesh_soft_mm=6.0,      # 손바닥 연부 압착 허용(이보다 깊으면 관통)
              float_max_mm=4.0,       # 이보다 뜨면 허공 그립
              bone_min_mm=2.0,        # 손가락 뼈와 바 표면 사이 최소 여유
              wrap_min_deg=100.0,     # 28 mm 바 + bar_grip 프리셋 실측 107° (4지 평균)
              palm_up_min=0.55,       # 프레스: 손바닥 법선의 +up 성분 최소(손바닥이 바를 받친다)
              wrist_ext_max_deg=75.0)  # 프레스: 손목 폄 상한(과신전 금지)

# ---------------------------------------------------------------- 그립 모드
# 같은 바를 쥐어도 **받치는 그립(프레스)** 과 **당기는 그립(풀)** 은 손바닥이 향하는 곳이 다르다.
#   press : 바가 손바닥 **위**에 있다 → 손바닥 법선이 위(바 쪽)를 향하고, 손목이 펴져 손등이 아래로 간다.
#           (푸시업의 거울: 손바닥이 바닥을 누르는 각도 그대로, 위아래만 뒤집힌다)
#   pull  : 바가 손바닥 **아래**에 매달린다 → 손바닥이 아래·앞을 향한다(03 데드리프트 값).
# palm 은 **몸통 좌표**로 박지 않고 **월드 방향**으로 정의한 뒤 root_pitch 로 되돌린다 — 누운 자세에서
# "위"는 몸의 앞쪽이라, 몸통 좌표로 굳히면 자세가 돌 때 손바닥이 같이 돌아간다.
MODES = {
    "press": dict(palm_world=(0.0, 0.0, 1.0), wrist_ext_deg=58.0, fingers="bar_grip"),
    "pull": dict(palm_world=(0.0, 0.62, -0.78), wrist_ext_deg=0.0, fingers="bar_grip",
                 body_frame=True),
}

# ---------------------------------------------------------------- 바닥 접지(손 ↔ 매트)
# 플랭크·푸시업은 손이 기구가 아니라 **바닥**에 놓인다. 규칙은 바 그립과 같다 —
# 손이 먼저 정해져 있고 표면이 거기 닿는가를 수치로 잰다. 다만 상대가 평면이라
# "감싼 각" 대신 **손바닥면·손가락 캡슐과 바닥의 간격**을 잰다.
#   floor_flat : 손바닥을 펴서 바닥에. 손가락은 모아서 거의 펴고 끝이 바닥에 닿는다.
#   floor_fist : 주먹(손목 중립) — 이 리그는 주먹 조형이 뭉개져 기본은 flat 을 쓴다.
GROUND_MODES = {
    "floor_flat": dict(fingers="floor_flat", palm_world=(0.0, 0.0, -1.0), wrist_deg=0.0,
                        hand_roll=14.0,
                        finger_scale={"index": 1.7, "middle": 1.35, "ring": 1.2, "pinky": 1.15,
                                      "thumb": 1.0}),
    "floor_fist": dict(fingers="floor_fist", palm_world=(0.0, 0.0, -1.0), wrist_deg=-4.0,
                       hand_roll=0.0, finger_scale=1.0),
}
# 손바닥면 두께 — 모델의 손바닥 기준면에서 실제 **살 표면**까지. 이 리그는 어금니(엄지두덩)·
# 새끼두덩이 손바닥면보다 ~16 mm 볼록하다(06 메시 실측: 모델 평면 +4 mm 로 두면 살이 12 mm 파묻힌다).
PALM_FLESH_M = 0.016


def ground_preset(name="floor_flat", root_pitch=0.0):
    """바닥 접지 손 프리셋 → pose_v4 스펙 조각(palm · wrist · fingers · hand_roll · finger_scale).

    손바닥 법선은 **월드 방향**(바닥을 향해 아래)으로 정의하고 root_pitch 로 몸통 좌표로 되돌린다.
    hand_roll 은 손바닥 법선 정렬 뒤의 추가 트위스트 — 이 리그는 손허리(너클 선)가 손바닥 법선에
    대해 ~14° 기울어 있어, 그대로 두면 손이 새끼손가락 쪽으로 기울어(새끼가 15 mm 파묻힌다) 눕는다.
    """
    m = dict(GROUND_MODES[name])
    palm = _rot_x(-float(root_pitch)) @ np.asarray(m["palm_world"], float)
    return dict(mode=name, palm=[float(x) for x in palm], wrist=float(m["wrist_deg"]),
                fingers=m["fingers"], hand_roll=float(m.get("hand_roll", 0.0)),
                finger_scale=m.get("finger_scale", 1.0))


def ground_metrics(g, side, wrist_world, hand_D, palm_normal, preset="floor_flat", scale=1.0,
                   floor_z=0.0, finger_r=None):
    """손 ↔ 바닥 접지 수치(모델) — 손바닥면·손가락 캡슐의 바닥 간격.

    반환: palm_gap_mm(+뜸/−파묻힘) · finger_gap_mm(4지 최소) · finger_penetration_mm(>0 이면 뚫음)
          · palm_tilt_deg(손바닥 법선이 아래에서 기운 각) · per_finger
    """
    f_r = float(g.cal_of(side)["finger_r"] if finger_r is None else finger_r)
    joints = finger_joints(g, side, wrist_world, hand_D, preset=preset, scale=scale)
    per = {}
    for name, J in joints.items():
        per[name] = round((float(J[:, 2].min()) - floor_z - f_r) * 1000.0, 2)
    four = {k: v for k, v in per.items() if k != "thumb"} or per
    pp = palm_point_world(g, side, wrist_world, hand_D)
    n = np.asarray(palm_normal, float)
    n = n / (np.linalg.norm(n) + 1e-12)
    palm_gap = (float(pp[2]) - floor_z - PALM_FLESH_M) * 1000.0
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(-n[2])))))
    # 손허리(너클 선) 수평 — 검지·새끼 MCP 높이차. 손바닥 법선 N 은 이 리그에서 손허리에 대해
    # ~14° 기울어 있어(그래서 hand_roll 로 보정한다) 기울기 판정은 **손허리**로 한다.
    ktilt = None
    if "index" in joints and "pinky" in joints:
        a = joints["index"][0]
        b = joints["pinky"][0]
        w = float(np.linalg.norm(a - b)) + 1e-12
        ktilt = round(float(np.degrees(np.arcsin((float(a[2]) - float(b[2])) / w))), 1)
    return dict(palm_gap_mm=round(palm_gap, 2),
                finger_gap_mm=round(min(four.values()), 2),
                thumb_gap_mm=round(float(per.get("thumb", 0.0)), 2),
                finger_penetration_mm=round(max(0.0, -min(four.values())), 2),
                palm_tilt_deg=round(tilt, 1), knuckle_tilt_deg=ktilt, per_finger=per)


def _rot_x(deg):
    a = math.radians(float(deg))
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def mode_preset(name="press", root_pitch=0.0):
    """그립 모드 → 손바닥 목표(몸통 좌표) · 손목 폄 · 손가락 프리셋.

    pose_v4 는 손 각도를 **몸통 좌표**로 받으므로(월드 강체 회전은 마지막에 얹힌다),
    월드 방향 목표를 `root_pitch` 로 되돌려 준다. pull 은 원래부터 몸통 좌표 값이다.
    """
    m = dict(MODES[name])
    if m.get("body_frame"):
        palm = np.asarray(m["palm_world"], float)
    else:
        palm = _rot_x(-float(root_pitch)) @ np.asarray(m["palm_world"], float)
    return dict(mode=name, palm=[float(x) for x in palm],
                wrist_ext_deg=float(m["wrist_ext_deg"]), fingers=m["fingers"])


class HandRig:
    """손 리그 데이터 + 실측 캘리브레이션 묶음."""

    def __init__(self, hand_path=HAND_RIG, calib_path=CALIB):
        with open(hand_path) as f:
            self.hand = json.load(f)
        with open(calib_path) as f:
            self.cal = json.load(f)
        self.sides = tuple(self.hand["hands"].keys())

    # -------------------------------------------------------------- 기본값
    def frame(self, side):
        c = self.cal["hands"][side]
        return dict(wrist=np.array(c["wrist_rest"], float), F=np.array(c["F"], float),
                    N=np.array(c["N"], float), W=np.array(c["W"], float))

    def data(self, side):
        return self.hand["hands"][side]

    def cal_of(self, side):
        return self.cal["hands"][side]

    # -------------------------------------------------------------- 앵커
    def anchor_local(self, side, r_bar, pad_m=0.0):
        """손 로컬 그립 앵커(월드좌표 = rest 자세 기준 손 좌표계).

        pad_m: 바 중심을 손바닥면에서 `r_bar + pad_m` 만큼 띄운다. 모델의 손바닥은 평면이지만
        실제(메시) 손바닥은 연부가 불룩해서, pad 0 이면 바가 손바닥 살을 파고든다(04 실측 8 mm).
        """
        c = self.cal_of(side)
        off = self.cal["rule"]["anchor_u_offset_mm"] / 1000.0
        u = c["mcp_u"] + off
        n = c["palm_n"] - (float(r_bar) + float(pad_m))
        fr = self.frame(side)
        return fr["wrist"] + fr["F"] * u + fr["N"] * n

    def anchor_axes(self, side):
        """바 축이 되어야 하는 방향(너클 선) + 손바닥 법선(월드, rest)."""
        fr = self.frame(side)
        return dict(axis_dir=fr["W"], palm_normal=-fr["N"])

    def rest_joints(self, side):
        """rest(굽힘 0)에서의 손가락 관절들(월드, m)."""
        out = {}
        for f in self.data(side)["fingers"] + [self.data(side)["thumb"]]:
            out[f["name"]] = np.array(f["joints"], float) / 100.0
        return out


def scale_for(r_bar_mm):
    """바 지름 → bar_grip 스케일(표 사이는 선형 보간)."""
    xs = sorted(DIAM_SCALE)
    d = float(r_bar_mm)
    if d <= xs[0]:
        return DIAM_SCALE[xs[0]]
    if d >= xs[-1]:
        return DIAM_SCALE[xs[-1]]
    for a, b in zip(xs, xs[1:]):
        if a <= d <= b:
            t = (d - a) / (b - a)
            return DIAM_SCALE[a] * (1 - t) + DIAM_SCALE[b] * t
    return 1.0


# ---------------------------------------------------------------- 포즈된 손가락
def finger_D(g, side, hand_D, preset="bar_grip", scale=1.0):
    """손가락 본 D(armature-space) — pose_v4 가 실제로 적용하는 것과 같은 함수."""
    return F5.pose_D(np.asarray(hand_D, float), g.data(side), preset=preset, scale=scale, side=side)


def finger_joints(g, side, wrist_world, hand_D, preset="bar_grip", scale=1.0):
    """포즈된 손가락 관절(월드 m). 손뼈 회전 hand_D 를 손가락 체인에 그대로 적용한다."""
    rest = g.rest_joints(side)
    wrist0 = g.frame(side)["wrist"]
    D = finger_D(g, side, hand_D, preset=preset, scale=scale)
    hand_D = np.asarray(hand_D, float)
    out = {}
    for f in g.data(side)["fingers"] + [g.data(side)["thumb"]]:
        J = rest[f["name"]]
        names = f["bones"]
        pts = [np.asarray(wrist_world, float) + PB.q_apply(hand_D, J[0] - wrist0)]
        for k in range(3):
            dq = np.asarray(D[names[k]], float)
            pts.append(pts[-1] + PB.q_apply(dq, J[k + 1] - J[k]))
        out[f["name"]] = np.array(pts)
    return out


def fit_fingers(g, side, wrist_world, hand_D, bar_point, bar_dir, r_bar, preset="bar_grip",
                base_scale=1.0, target_mm=0.8, lo=0.30, hi=1.15, iters=16,
                palm_point=None, palm_normal=None, names=None):
    """손가락별 굽힘 스케일 — 각 손가락 **연부가 바 표면에 닿는** 값을 찾는다.

    왜 필요한가: 손가락 길이가 다르다(중지 83 · 소지 57 mm). 한 스케일로 굽히면 짧은 소지는
    끝이 바를 지나쳐 **바를 파고들고**, 엄지는 반대로 바에 못 닿는다. 바 지름이 정해지면
    각 손가락의 필요한 굽힘은 기하로 정해진다 — 그래서 손가락마다 따로 푼다.

    반환: {fingers+thumb: scale} (F5.pose_D 에 그대로 넣는다).
    """
    names = names or ([f["name"] for f in g.data(side)["fingers"]] + ["thumb"])
    out = {n: float(base_scale) for n in names}
    for name in names:
        a, b = lo * base_scale, hi * base_scale
        best = float(base_scale)
        for _ in range(iters):
            mid = 0.5 * (a + b)
            sc = dict(out)
            sc[name] = mid
            j = finger_joints(g, side, wrist_world, hand_D, preset=preset, scale=sc)
            m = metrics(g, side, j, bar_point, bar_dir, r_bar, palm_point=palm_point,
                        palm_normal=palm_normal)
            c = float(m["finger_clear_mm"].get(name, 0.0))
            best = mid
            if c > target_mm:        # 아직 뜼다 → 더 굽힌다
                a = mid
            else:
                b = mid
        out[name] = round(best, 4)
    return out


def palm_point_world(g, side, wrist_world, hand_D):
    """포즈된 손의 **손바닥면 기준점**(앵커 u, 손바닥 n). 접촉 판정의 기준면."""
    fr = g.frame(side)
    c = g.cal_of(side)
    off = g.cal["rule"]["anchor_u_offset_mm"] / 1000.0
    p0 = fr["wrist"] + fr["F"] * (c["mcp_u"] + off) + fr["N"] * c["palm_n"]
    hand_D = np.asarray(hand_D, float)
    return np.asarray(wrist_world, float) + PB.q_apply(hand_D, p0 - fr["wrist"])


def anchor_world(g, side, wrist_world, hand_D, r_bar, pad_m=0.0):
    """손이 놓였을 때 그 손의 그립 앵커(바 중심이 와야 하는 점) 와 축 방향(월드)."""
    fr = g.frame(side)
    a0 = g.anchor_local(side, r_bar, pad_m=pad_m)
    hand_D = np.asarray(hand_D, float)
    p = np.asarray(wrist_world, float) + PB.q_apply(hand_D, a0 - fr["wrist"])
    axis = PB.q_apply(hand_D, fr["W"])
    palm_n = PB.q_apply(hand_D, -fr["N"])
    return dict(point=p, axis_dir=axis / (np.linalg.norm(axis) + 1e-12),
                palm_normal=palm_n / (np.linalg.norm(palm_n) + 1e-12))


# ---------------------------------------------------------------- 접촉 측정
def _seg_dist(p, a, b):
    ab = b - a
    L2 = float(ab @ ab) + 1e-12
    t = min(1.0, max(0.0, float((p - a) @ ab) / L2))
    return float(np.linalg.norm(p - (a + t * ab))), t


def metrics(g, side, joints, bar_point, bar_dir, r_bar, palm_point=None, finger_r=None,
            palm_normal=None):
    """바(무한 원기둥)와 손가락·손바닥의 접촉 수치.

    palm_normal: **포즈된 손**의 손바닥 법선(월드). 주지 않으면 rest 프레임의 −N 을 쓴다 —
    손이 크게 돌아간 자세(누운 자세·벤치)에서는 rest 법선이 틀려서 감싼 각·손바닥 여유가
    엉뚱한 값이 된다(04 실측: 정확한 법선을 주면 wrap 10.9° → 101°, contact −1.7 → +0.3).
    """
    P = np.asarray(bar_point, float)
    d = np.asarray(bar_dir, float)
    d = d / (np.linalg.norm(d) + 1e-12)
    fr = g.frame(side)
    palm_n = (-fr["N"] if palm_normal is None
              else np.asarray(palm_normal, float) / (np.linalg.norm(palm_normal) + 1e-12))
    if palm_point is None:
        palm_point = g.anchor_local(side, 0.0) - fr["N"] * 0.0    # 손바닥면 위 점
    f_r = float(g.cal_of(side)["finger_r"] if finger_r is None else finger_r)

    per, bone_clear, wrap = {}, [], {}
    for name, J in joints.items():
        best = 1e9
        for k in range(3):
            dist, _ = _seg_dist(P, J[k], J[k + 1])
            best = min(best, dist)
        per[name] = (best - (r_bar + f_r)) * 1000.0        # + = 여유, − = 파묻힘
        bone_clear.append((best - r_bar) * 1000.0)          # 뼈(축)와 바 표면
        # 감싼 각도: 축에 수직인 평면에서 MCP → 손끝 회전량
        rel = J - P
        rel = rel - np.outer(rel @ d, d)
        e1 = palm_n - d * float(palm_n @ d)
        e1 = e1 / (np.linalg.norm(e1) + 1e-12)
        e2 = np.cross(d, e1)
        ang = np.degrees(np.arctan2(rel @ e2, rel @ e1))
        dd = (ang[-1] - ang[0] + 180.0) % 360.0 - 180.0
        wrap[name] = abs(float(dd))

    # 손바닥 여유: 축에서 손바닥면까지 거리 − r
    palm_gap = abs(float((P - palm_point) @ palm_n)) - r_bar
    contact = min(min(per.values()), palm_gap * 1000.0)
    # 감쌈은 네 손가락으로 판정한다 — 엄지는 축에 수직으로 감기지 않고 '맞은편에서 누르는' 역할이다
    four = {k: v for k, v in wrap.items() if k != "thumb"} or wrap
    return dict(grip_contact_mm=round(contact, 2),
                finger_clear_mm={k: round(v, 2) for k, v in per.items()},
                bone_clear_mm=round(min(bone_clear), 2),
                palm_gap_mm=round(palm_gap * 1000.0, 2),
                wrap_deg={k: round(v, 1) for k, v in wrap.items()},
                wrap_min_deg=round(min(four.values()), 1),
                wrap_mean_deg=round(float(np.mean(list(four.values()))), 1),
                thumb_clear_mm=round(float(per.get("thumb", 0.0)), 2),
                finger_r_mm=round(f_r * 1000, 2), bar_r_mm=round(r_bar * 1000, 2))


def gate(m, limits=None, name_prefix="그립"):
    """접촉 수치 → QC 항목(`qc.evaluate` 에 extra 로 넣는다)."""
    lim = dict(LIMITS)
    lim.update(limits or {})
    out = []

    def add(name, value, limit, ok, level_fail="FAIL", group="그립", unit="mm"):
        out.append(dict(name=name, value=round(float(value), 2), limit=limit,
                        level="PASS" if ok else level_fail, ok=bool(ok), group=group, unit=unit))

    c = m["grip_contact_mm"]
    ok = -lim["flesh_soft_mm"] <= c <= lim["float_max_mm"]
    add(f"{name_prefix} 접촉(grip_contact)", c,
        f"[{-lim['flesh_soft_mm']:g},{lim['float_max_mm']:g}]", ok,
        "FAIL" if (c < -lim["flesh_soft_mm"] or c > lim["float_max_mm"] * 2) else "WARN")
    add(f"{name_prefix} 손가락 뼈 여유", m["bone_clear_mm"], f">= {lim['bone_min_mm']:g}",
        m["bone_clear_mm"] >= lim["bone_min_mm"])
    add(f"{name_prefix} 감싼 각도(4지 평균)", m["wrap_mean_deg"], f">= {lim['wrap_min_deg']:g}",
        m["wrap_mean_deg"] >= lim["wrap_min_deg"], group="그립", unit="°")
    add(f"{name_prefix} 감싼 각도(최소 지)", m["wrap_min_deg"], f">= {lim['wrap_min_deg'] - 25:g}",
        m["wrap_min_deg"] >= lim["wrap_min_deg"] - 25, "WARN", group="그립", unit="°")
    return out


def press_checks(m, palm_normal, bar_point, palm_point, wrist_ext_deg, up=(0.0, 0.0, 1.0),
                 limits=None, name_prefix="그립"):
    """**프레스 그립**(손바닥이 바를 받친다)의 방향 검사 — 위치 수치(wrap·contact)로는 안 잡힌다.

    위치가 맞아도 손이 바를 **거꾸로 걸치면**(손바닥이 바를 받치지 않고 손가락에 걸리면) 화면에서
    "어떻게 들고 있는거냐"가 된다. 그래서 방향을 따로 잰다:
      ① 손바닥 법선의 +up 성분 — 손바닥이 위(바 쪽)를 향하는가
      ② 손목 폄 각 — 과신전(>75°)이 아닌가
      ③ 바가 손바닥 **쪽**에 있는가 — (바 − 손바닥점)·법선 > 0
      ④ 엄지가 바에 닿는가 — 엄지 여유가 손가락 연부 두께 안
    """
    lim = dict(LIMITS)
    lim.update(limits or {})
    out = []
    up = np.asarray(up, float)
    up = up / (np.linalg.norm(up) + 1e-12)
    pn = np.asarray(palm_normal, float)
    pn = pn / (np.linalg.norm(pn) + 1e-12)
    side = float((np.asarray(bar_point, float) - np.asarray(palm_point, float)) @ pn) * 1000.0

    def add(name, value, limit, ok, level_fail="FAIL", unit=""):
        out.append(dict(name=name, value=round(float(value), 2), limit=limit,
                        level="PASS" if ok else level_fail, ok=bool(ok), group="그립", unit=unit))

    dot = float(pn @ up)
    add(f"{name_prefix} 손바닥이 바를 받침(palm·up)", dot, f">= {lim['palm_up_min']:g}",
        dot >= lim["palm_up_min"], "FAIL")
    add(f"{name_prefix} 손목 폄", wrist_ext_deg, f"<= {lim['wrist_ext_max_deg']:g}°",
        wrist_ext_deg <= lim["wrist_ext_max_deg"], "FAIL", unit="°")
    add(f"{name_prefix} 바가 손바닥 쪽", side, "> 0 mm", side > 0.0, "FAIL", unit="mm")
    # 엄지는 손가락 모델이 실제 손보다 낙관적이다(04 메시: 모델 +15 mm 인데 메시는 바에 닿아 있다).
    # 그래서 여유 한계를 연부 두께 + 4 mm 로 두고 **WARN** 으로만 본다(메시 수치가 판정의 근거).
    thumb_lim = m.get("finger_r_mm", 11.0) + lim["float_max_mm"] + 4.0
    add(f"{name_prefix} 엄지 감쌈 여유", m.get("thumb_clear_mm", 0.0),
        f"<= {thumb_lim:g}",
        m.get("thumb_clear_mm", 99.0) <= thumb_lim, "WARN", unit="mm")
    return out


if __name__ == "__main__":
    g = HandRig()
    print("sides", g.sides, "anchor_u", g.cal_of("Left")["mcp_u"] + g.cal["rule"]["anchor_u_offset_mm"] / 1000)
    for d in (25, 28, 32):
        print("  dia %2d → scale %.3f  anchor_n %.1f mm" %
              (d, scale_for(d), (g.cal_of("Left")["palm_n"] - d / 2000.0) * 1000))
    # 정지 손(회전 없음)에서 그립 수치
    side = "Left"
    wrist = g.frame(side)["wrist"]
    j = finger_joints(g, side, wrist, np.array([0, 0, 0, 1.0]), "bar_grip", scale_for(28))
    m = metrics(g, side, j, g.anchor_local(side, 0.014), g.anchor_axes(side)["axis_dir"], 0.014)
    print("metrics", json.dumps(m, ensure_ascii=False))
    for c in gate(m):
        print("  %-4s %-28s %8s %s" % (c["level"], c["name"], c["value"], c["limit"]))
